# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Drive one code-arm episode with the pi agent (pi.dev) in RPC mode.

The fourth agent runtime of :mod:`pyrualean.play` (``--runtime pi``): one
minimal, provider-agnostic loop for every model pi can reach (Anthropic,
OpenAI, Gemini, OpenRouter, ...).  Everything around the loop is the Codex
and Claude runtimes': the same HTTP MCP server over
:class:`~pyrualean.arms.ArmToolkit`, the same prompt text and step-0 card
images.  pi gets no built-in tool, extension, skill, MCP server or context
file of its own; the extension shipped in ``pi_extension/`` registers the
arm's tools (``python`` or ``run_program``, and ``finish``) and forwards each
call to the MCP server.  pi's system prompt is replaced by one sentence
(:data:`SYSTEM_PROMPT`); our prompt is the first user message, the card
images ride along with it.

pi runs in a clean agent directory (``out_dir/pi_agent``: no user settings,
sessions or credentials leak in) whose ``settings.json`` turns automatic
compaction off, so no episode is summarised (any compaction would still be
counted).  This module owns the wall clock, the turn ceiling, the event dump
(``pi_events.jsonl``) and the usage audit that becomes ``result["generation"]``.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import meter
from .claude_runtime import _jsonable, image_block, sdk_max_turns

#: pi's whole system prompt: the task, the contract and the tools are in the user message.
SYSTEM_PROMPT = (
    "You control a robot by calling the tools you are given. "
    "Follow the instructions in the user's message."
)
#: Settings of the clean agent directory.  No automatic compaction (an episode keeps its whole
#: context, as the paper's Codex runs did), no cache-warming refreshes (they would be extra
#: requests the other runtimes do not make), no install telemetry, and plain HTTP streaming for
#: every provider (pi's ``auto`` picks a WebSocket transport for OpenAI's Responses API).
PI_SETTINGS: dict[str, Any] = {
    "compaction": {"enabled": False},
    "cacheWarming": "off",
    "transport": "sse",
    "enableInstallTelemetry": False,
    "quietStartup": True,
    "retry": {"enabled": True, "maxRetries": 3},
}
#: What ``--pi-config`` may hold: pi's credentials and custom model definitions.
CONFIG_FILES = ("auth.json", "models.json")
#: The extension that registers the arm's tools (``index.ts``, dependencies in ``node_modules``).
EXTENSION_DIR = Path(__file__).resolve().with_name("pi_extension")
#: ``--reasoning`` → pi's ``--thinking`` (pi's levels: off minimal low medium high xhigh max).
THINKING = {"none": "off"}
#: Records of the stream that are not dumped: streaming deltas (the final message is).
_SKIPPED = ("message_update", "tool_execution_update")
#: Seconds granted to pi to answer a command or to wind down after an abort.
_GRACE_S = 15.0


def thinking_level(reasoning_effort: str) -> str:
    return THINKING.get(reasoning_effort, reasoning_effort)


def extension_path() -> Path:
    """The extension pi loads (``$PYRUALEAN_PI_EXTENSION`` overrides the shipped one)."""

    override = os.environ.get("PYRUALEAN_PI_EXTENSION")
    path = Path(override).expanduser() if override else EXTENSION_DIR / "index.ts"
    if not path.is_file():
        raise FileNotFoundError(f"pi extension not found: {path}")
    if not override and not (EXTENSION_DIR / "node_modules" / "@modelcontextprotocol").is_dir():
        raise FileNotFoundError(
            f"the pi extension's dependencies are missing: run `npm ci --prefix {EXTENSION_DIR}`"
        )
    return path


def resolve_pi(pi_bin: str | None) -> str | None:
    """Absolute path of the ``pi`` executable, ``None`` when it cannot be found."""

    if not pi_bin:
        return None
    path = Path(pi_bin).expanduser()
    if path.is_file():
        return str(path.absolute())
    found = shutil.which(pi_bin)
    return str(Path(found).absolute()) if found else None


def pi_version(pi_path: str | None, env: dict[str, str] | None = None) -> str | None:
    if not pi_path:
        return None
    try:
        proc = subprocess.run(
            [pi_path, "--version"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() or None


def prepare_agent_dir(agent_dir: str | Path, config_dir: str | Path | None = None) -> Path:
    """A clean pi agent directory: :data:`PI_SETTINGS`, plus ``auth.json`` /
    ``models.json`` copied from ``config_dir`` when it has them."""

    agent_dir = Path(agent_dir)
    if agent_dir.exists():
        shutil.rmtree(agent_dir)
    agent_dir.mkdir(parents=True)
    (agent_dir / "settings.json").write_text(json.dumps(PI_SETTINGS, indent=2) + "\n")
    if config_dir:
        source = Path(config_dir).expanduser()
        for name in CONFIG_FILES:
            if (source / name).is_file():
                shutil.copy2(source / name, agent_dir / name)
                (agent_dir / name).chmod(0o600)
    return agent_dir


def build_argv(
    pi_path: str,
    *,
    arm: str,
    model: str,
    reasoning_effort: str,
    extension: str | Path,
    session_dir: str | Path,
) -> list[str]:
    """``pi --mode rpc`` with nothing of pi's own but the loop: no built-in tools, extensions,
    MCP, skills, prompt templates, themes or context files; only our extension's tools."""

    tools = ["python" if arm == "cells" else "run_program", "finish"]
    return [
        pi_path,
        "--mode",
        "rpc",
        "--model",
        model,
        "--thinking",
        thinking_level(reasoning_effort),
        "--system-prompt",
        SYSTEM_PROMPT,
        "--no-builtin-tools",
        "--tools",
        ",".join(tools),
        "--no-extensions",
        "--extension",
        str(extension),
        "--no-mcp",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--no-approve",
        "--offline",
        "--session-dir",
        str(session_dir),
    ]


def pi_environment(
    env: dict[str, str], *, agent_dir: Path, mcp_url: str, budget_s: float
) -> dict[str, str]:
    """The pi process's environment: ``env`` plus the clean agent dir and the extension's inputs."""

    out = dict(env)
    out.update(
        {
            "PI_CODING_AGENT_DIR": str(agent_dir),
            "PI_OFFLINE": "1",
            "PI_SKIP_VERSION_CHECK": "1",
            "PI_TELEMETRY": "0",
            "PYRUALEAN_MCP_URL": mcp_url,
            "PYRUALEAN_PI_TOOL_TIMEOUT_S": str(int(max(budget_s, 1.0)) + 60),
        }
    )
    return out


def prompt_command(prompt_text: str, image_paths: list[str | Path]) -> dict[str, Any]:
    """The RPC ``prompt`` command: the prompt text and one base64 image per card image."""

    images = []
    for path in image_paths:
        source = image_block(path)["source"]
        images.append({"type": "image", "data": source["data"], "mimeType": source["media_type"]})
    return {"id": "prompt", "type": "prompt", "message": prompt_text, "images": images}


# -- usage audit ----------------------------------------------------------------


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _prompt_tokens(usage: dict[str, Any]) -> int:
    """Prompt tokens of one request (uncached + cache read + cache write), as Codex counts them."""

    return _int(usage.get("input")) + _int(usage.get("cacheRead")) + _int(usage.get("cacheWrite"))


class _Audit:
    """Accumulate usage, tool calls and errors from pi's RPC event stream."""

    def __init__(self, metered: bool = False) -> None:
        #: report every response to :mod:`pyrualean.meter` (the live episode's audit)
        self.metered = metered
        self.requests: list[dict[str, Any]] = []
        self.request_latency: list[float] = []
        self._boundary = 0.0
        self.models: list[str] = []
        self.session_id: str | None = None
        self.tool_calls: dict[str, int] = {}
        self.tool_requests: list[int] = []
        self.tool_results = 0
        self.tool_errors = 0
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.compactions = 0
        self.compaction_records: list[dict[str, Any]] = []
        self.retries = 0
        self.stop_reasons: list[str | None] = []
        self.last_text: str | None = None
        self.settled: dict[str, Any] | None = None
        self.prompt_response: dict[str, Any] | None = None
        self.responses: dict[str, dict[str, Any]] = {}

    def start(self, at: float) -> None:
        self._boundary = at

    def observe(self, record: dict[str, Any], at: float) -> None:
        kind = record.get("type")
        if kind == "response":
            self._response(record)
        elif kind == "message_end":
            message = record.get("message")
            if isinstance(message, dict) and message.get("role") == "assistant":
                self._assistant(message, at)
        elif kind == "tool_execution_end":
            self._boundary = at
            self.tool_results += 1
            if record.get("isError"):
                self.tool_errors += 1
        elif kind == "compaction_start":
            self.compactions += 1
            self.compaction_records.append({"reason": record.get("reason"), "t": round(at, 3)})
        elif kind == "compaction_end":
            result = record.get("result") if isinstance(record.get("result"), dict) else {}
            if self.compaction_records:
                self.compaction_records[-1].update(
                    {
                        "tokens_before": result.get("tokensBefore"),
                        "aborted": record.get("aborted"),
                        "error": record.get("errorMessage"),
                    }
                )
        elif kind == "auto_retry_start":
            self.retries += 1
            self.warnings.append(
                f"retry {record.get('attempt')}/{record.get('maxAttempts')}: "
                f"{str(record.get('errorMessage'))[:300]}"
            )
        elif kind == "auto_retry_end" and not record.get("success"):
            self.errors.append(f"retries exhausted: {str(record.get('finalError'))[:300]}")
        elif kind == "extension_error":
            self.errors.append(
                f"extension error ({record.get('event')}): {str(record.get('error'))[:500]}"
            )
        elif kind == "agent_settled":
            self.settled = record

    def _response(self, record: dict[str, Any]) -> None:
        key = str(record.get("id") or record.get("command") or "")
        self.responses[key] = record
        if key == "prompt":
            self.prompt_response = record
        if not record.get("success"):
            self.errors.append(f"rpc {record.get('command')}: {str(record.get('error'))[:500]}")

    def _assistant(self, message: dict[str, Any], at: float) -> None:
        usage = message.get("usage") if isinstance(message.get("usage"), dict) else {}
        self.requests.append(usage)
        if self.metered:
            meter.record(_int(usage.get("output")))
        self.request_latency.append(round(at - self._boundary, 3))
        model = message.get("model")
        if model:
            name = f"{message.get('provider')}/{model}" if message.get("provider") else str(model)
            if name not in self.models:
                self.models.append(name)
        stop = message.get("stopReason")
        self.stop_reasons.append(stop)
        request_index = len(self.requests)
        for block in message.get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and str(block.get("text", "")).strip():
                self.last_text = str(block["text"]).strip()
            elif block.get("type") == "toolCall":
                name = str(block.get("name", "?"))
                self.tool_calls[name] = self.tool_calls.get(name, 0) + 1
                self.tool_requests.append(request_index)
        if stop == "error":
            self.errors.append(f"assistant error: {str(message.get('errorMessage'))[:500]}")

    # -- summary -----------------------------------------------------------------

    def usage(self) -> dict[str, Any]:
        """Token usage in the Codex audit's vocabulary, one entry per assistant message.

        pi reports per request ``input`` (uncached prompt tokens), ``cacheRead``,
        ``cacheWrite``, ``output`` and, where the provider says, ``reasoning`` (already
        part of ``output``).  ``input_tokens`` is the whole prompt (all three),
        ``cached_input_tokens`` the cache reads; ``cache_hit_ratio`` is their quotient.
        """

        per_request = [_prompt_tokens(u) for u in self.requests]
        profile: list[int] = []
        for tokens in per_request:
            profile.append(profile[-1] + tokens if profile else tokens)
        input_tokens = sum(per_request)
        cached = sum(_int(u.get("cacheRead")) for u in self.requests)
        output = sum(_int(u.get("output")) for u in self.requests)
        reported = [u["reasoning"] for u in self.requests if u.get("reasoning") is not None]
        costs = [
            u["cost"].get("total")
            for u in self.requests
            if isinstance(u.get("cost"), dict) and u["cost"].get("total") is not None
        ]
        return {
            "requests": len(self.requests),
            "request_profile": profile,
            "request_cache_read": [_int(u.get("cacheRead")) for u in self.requests],
            "input_tokens": input_tokens,
            "uncached_input_tokens": sum(_int(u.get("input")) for u in self.requests),
            "cached_input_tokens": cached,
            "cache_creation_input_tokens": sum(_int(u.get("cacheWrite")) for u in self.requests),
            "cache_creation_1h_input_tokens": sum(
                _int(u.get("cacheWrite1h")) for u in self.requests
            ),
            "cache_hit_ratio": round(cached / input_tokens, 4) if input_tokens else None,
            "output_tokens": output,
            "reasoning_output_tokens": sum(_int(r) for r in reported) if reported else None,
            "total_tokens": input_tokens + output,
            "total_cost_usd": round(sum(float(c) for c in costs), 6) if costs else None,
            "usage_source": "stream",
        }

    def generation(self) -> dict[str, Any]:
        usage = self.usage()
        stats = (self.responses.get("stats") or {}).get("data")
        state = (self.responses.get("state") or {}).get("data")
        state = state if isinstance(state, dict) else {}
        self.session_id = state.get("sessionId") or self.session_id
        warnings = list(self.warnings)
        if isinstance(stats, dict) and isinstance(stats.get("tokens"), dict):
            usage["usage_source"] = "stream+session_stats"
            tokens = stats["tokens"]
            if (
                _int(tokens.get("input"))
                + _int(tokens.get("cacheRead"))
                + _int(tokens.get("cacheWrite"))
                != usage["input_tokens"]
                or _int(tokens.get("output")) != usage["output_tokens"]
            ):
                warnings.append(
                    "pi's session totals differ from the per-request sum "
                    "(summarisation or tool usage); see session_stats"
                )
        model = state.get("model") if isinstance(state.get("model"), dict) else {}
        last_stop = self.stop_reasons[-1] if self.stop_reasons else None
        return {
            "runtime": "pi",
            "model": self.models[0] if self.models else None,
            "models": list(self.models),
            "session_id": self.session_id,
            **usage,
            "request_latency_s": list(self.request_latency),
            "turns": len(self.requests),
            "tool_calls": dict(self.tool_calls),
            "tool_requests": list(self.tool_requests),
            "tool_results": self.tool_results,
            "tool_errors": self.tool_errors,
            "errors": list(self.errors),
            "warnings": warnings,
            "compactions": self.compactions,
            "compaction_records": list(self.compaction_records),
            "retries": self.retries,
            "stop_reasons": list(self.stop_reasons),
            "stop_reason": last_stop,
            "is_error": last_stop == "error",
            "max_turns_hit": False,
            "settled": self.settled is not None,
            "session_stats": stats if isinstance(stats, dict) else None,
            "init": {
                "provider": model.get("provider"),
                "model_id": model.get("id"),
                "api": model.get("api"),
                "context_window": model.get("contextWindow"),
                "thinking_level": state.get("thinkingLevel"),
                "auto_compaction": state.get("autoCompactionEnabled"),
                "session_file": state.get("sessionFile"),
            }
            if state
            else None,
        }


# -- replay ---------------------------------------------------------------------


def replay_events(path: str | Path) -> dict[str, Any]:
    """Re-audit a ``pi_events.jsonl``: the ``generation`` record without the run's
    ``status`` / ``returncode`` / ``options`` (which only the live run knows)."""

    audit = _Audit()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            at = float(record.pop("t", 0.0) or 0.0)
            if record.get("type") == "prompt_sent":
                audit.start(at)
            audit.observe(record, at)
    return audit.generation()


#: The token-accounting keys of a ``generation`` record.
USAGE_KEYS = (
    "model",
    "models",
    "requests",
    "request_profile",
    "request_cache_read",
    "input_tokens",
    "uncached_input_tokens",
    "cached_input_tokens",
    "cache_creation_input_tokens",
    "cache_hit_ratio",
    "output_tokens",
    "reasoning_output_tokens",
    "total_tokens",
    "total_cost_usd",
    "usage_source",
    "tool_requests",
)


def usage_from_events(path: str | Path) -> dict[str, Any]:
    generation = replay_events(path)
    return {key: generation.get(key) for key in USAGE_KEYS}


# -- the episode ----------------------------------------------------------------


def _reader(stream: Any, out: queue.Queue[tuple[float, Any]], started: float) -> None:
    """Split pi's stdout on LF only (JSON strings may hold U+2028) and queue the records."""

    for raw in iter(stream.readline, b""):
        line = raw.rstrip(b"\r\n")
        if not line:
            continue
        try:
            record = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            record = {"type": "unparsed", "line": line[:2000].decode("utf-8", "replace")}
        out.put((time.perf_counter() - started, record))
    out.put((time.perf_counter() - started, None))


def _kill(proc: subprocess.Popen[bytes]) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if proc.poll() is not None:
            return
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, sig)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=10)


def run_pi_agent(
    prompt_text: str,
    image_paths: list[str | Path],
    mcp_url: str,
    *,
    model: str,
    reasoning_effort: str,
    max_turns: int | None,
    budget_s: float,
    workspace: str | Path,
    out_dir: str | Path,
    pi_path: str | None,
    env: dict[str, str],
    arm: str = "cells",
    config_dir: str | Path | None = None,
    on_timeout: Callable[[], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run one episode's agent loop; returns the ``generation`` record.

    pi's RPC records are appended to ``out_dir/pi_events.jsonl`` (``t`` = seconds since pi
    started; streaming deltas left out, images reduced to their size), its stderr to
    ``pi_stderr.txt``, its session to ``pi_sessions/`` and the final assistant text to
    ``last_message.md``.  The run ends when pi settles (the agent called ``finish`` or
    stopped calling tools), when ``should_stop()`` says the episode is over, when the
    model has made :func:`~pyrualean.claude_runtime.sdk_max_turns` requests
    (``max_turns_hit``) or when the wall clock ``budget_s`` expires (``on_timeout`` is
    called, the run aborted, pi stopped).  ``status`` is ``completed``, ``timeout`` or
    ``error`` (pi could not be started or died); ``returncode`` is 0 for a clean run, 1
    when the last model request failed, 2 when pi could not be driven, 3 when pi exited
    before it settled and ``None`` on timeout.
    """

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "pi_events.jsonl"
    stderr_path = out_dir / "pi_stderr.txt"
    audit = _Audit(metered=True)
    meter.start()
    started = time.perf_counter()
    status, returncode = "completed", None
    options: dict[str, Any] = {
        "model": model,
        "thinking": thinking_level(reasoning_effort),
        "max_turns": sdk_max_turns(max_turns),
        "system_prompt": SYSTEM_PROMPT,
        "settings": PI_SETTINGS,
        "pi_path": pi_path,
        "images": len(image_paths),
    }
    try:
        if not pi_path:
            raise FileNotFoundError("pi executable not found (--pi-bin)")
        extension = extension_path()
        agent_dir = prepare_agent_dir(out_dir / "pi_agent", config_dir)
        session_dir = out_dir / "pi_sessions"
        session_dir.mkdir(exist_ok=True)
        proc_env = pi_environment(env, agent_dir=agent_dir, mcp_url=mcp_url, budget_s=budget_s)
        options["pi_version"] = pi_version(pi_path, proc_env)
        options["extension"] = str(extension)
        options["config_files"] = sorted(
            name for name in CONFIG_FILES if (agent_dir / name).is_file()
        )
        argv = build_argv(
            pi_path,
            arm=arm,
            model=model,
            reasoning_effort=reasoning_effort,
            extension=extension,
            session_dir=session_dir,
        )
        options["argv"] = argv[1:]
    except Exception as exc:  # noqa: BLE001 - recorded, the episode result decides
        audit.errors.append(f"{type(exc).__name__}: {str(exc)[:500]}")
        generation = audit.generation()
        generation.update(
            {
                "status": "error",
                "returncode": 2,
                "elapsed_s": round(time.perf_counter() - started, 3),
                "options": options,
            }
        )
        (out_dir / "last_message.md").write_text("", encoding="utf-8")
        return generation

    turn_cap = sdk_max_turns(max_turns)
    max_turns_hit = False
    stopped_by_owner = False
    records: queue.Queue[tuple[float, Any]] = queue.Queue()
    with (
        open(events_path, "a", encoding="utf-8") as events_file,
        open(stderr_path, "ab") as stderr_file,
    ):

        def dump(record: dict[str, Any], at: float) -> None:
            if record.get("type") in _SKIPPED:
                return
            line = {"t": round(at, 3), **_jsonable(record)}
            events_file.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
            events_file.flush()

        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            env=proc_env,
            cwd=str(workspace),
            start_new_session=True,
        )
        assert proc.stdin is not None and proc.stdout is not None
        reader = threading.Thread(
            target=_reader, args=(proc.stdout, records, started), daemon=True, name="pi-rpc"
        )
        reader.start()

        def send(command: dict[str, Any]) -> bool:
            try:
                assert proc.stdin is not None
                proc.stdin.write(json.dumps(command).encode("utf-8") + b"\n")
                proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                return False
            return True

        eof = False

        def pump(until: Callable[[], bool], deadline: float) -> bool:
            """Consume records until ``until()`` or ``deadline``; False on a timeout."""

            nonlocal eof
            while not until():
                if eof:
                    return True
                left = deadline - time.perf_counter()
                if left <= 0:
                    return False
                try:
                    at, record = records.get(timeout=min(left, 0.5))
                except queue.Empty:
                    check()
                    continue
                if record is None:
                    eof = True
                    continue
                audit.observe(record, at)
                dump(record, at)
                check()
            return True

        aborted = False

        def abort() -> None:
            nonlocal aborted
            if not aborted:
                aborted = True
                send({"id": "abort", "type": "abort"})

        def check() -> None:
            nonlocal max_turns_hit, stopped_by_owner
            if aborted or audit.settled is not None:
                return
            if len(audit.requests) >= turn_cap and audit.tool_results >= len(audit.tool_requests):
                max_turns_hit = True
                abort()
            elif should_stop is not None and should_stop():
                stopped_by_owner = True
                abort()

        command = prompt_command(prompt_text, image_paths)
        deadline = started + budget_s
        try:
            prompt_at = time.perf_counter() - started
            audit.start(prompt_at)
            dump({"type": "prompt_sent", "images": len(command["images"])}, prompt_at)
            if not send(command):
                raise BrokenPipeError("pi closed its input before the prompt")
            finished = pump(lambda: audit.settled is not None, deadline)
            if not finished:
                status = "timeout"
                if on_timeout is not None:
                    with contextlib.suppress(Exception):
                        on_timeout()
                abort()
                pump(lambda: audit.settled is not None, time.perf_counter() + _GRACE_S)
            if audit.settled is not None:
                send({"id": "stats", "type": "get_session_stats"})
                send({"id": "state", "type": "get_state"})
                pump(
                    lambda: "stats" in audit.responses and "state" in audit.responses,
                    time.perf_counter() + _GRACE_S,
                )
        except Exception as exc:  # noqa: BLE001 - recorded, the episode result decides
            status = "error"
            returncode = 2
            audit.errors.append(f"{type(exc).__name__}: {str(exc)[:500]}")
        finally:
            with contextlib.suppress(OSError, ValueError):
                proc.stdin.close()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=_GRACE_S)
            _kill(proc)
            reader.join(timeout=5)
            # whatever pi wrote before it exited
            while True:
                try:
                    at, record = records.get_nowait()
                except queue.Empty:
                    break
                if record is not None:
                    audit.observe(record, at)
                    dump(record, at)
    if status == "completed":
        if audit.settled is None:
            returncode = 3
            tail = stderr_path.read_text(encoding="utf-8", errors="replace").strip()[-500:]
            audit.errors.append(
                f"pi exited ({proc.returncode}) before the run settled"
                + (f": {tail}" if tail else "")
            )
        else:
            returncode = 1 if audit.stop_reasons and audit.stop_reasons[-1] == "error" else 0
    final_text = audit.last_text or ""
    (out_dir / "last_message.md").write_text(final_text, encoding="utf-8")
    generation = audit.generation()
    generation.update(
        {
            "status": status,
            "returncode": returncode,
            "exit_code": proc.returncode,
            "max_turns_hit": max_turns_hit,
            "stopped_by_owner": stopped_by_owner,
            "elapsed_s": round(time.perf_counter() - started, 3),
            "options": options,
        }
    )
    return generation


__all__ = [
    "CONFIG_FILES",
    "PI_SETTINGS",
    "SYSTEM_PROMPT",
    "build_argv",
    "extension_path",
    "pi_environment",
    "pi_version",
    "prepare_agent_dir",
    "prompt_command",
    "replay_events",
    "resolve_pi",
    "run_pi_agent",
    "thinking_level",
    "usage_from_events",
]
