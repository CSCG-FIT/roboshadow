"""The policy server's side of the PyRUA_Lean adapter.

There are no weights to load.  The "model" is an episode of PyRUA-Lean: a language model
writes Python against the ``robo`` API, one cell at a time, and each motion call becomes native
joint actions.  XPolicyLab's two calls reach it through a bridge
(``pyrualean.hosts.xpolicylab_bridge``): ``update_obs`` hands the program its next observation,
``get_action`` answers with the next action it has asked for, or with "wait" while it is
thinking, or with nothing once it has finished.

One episode at a time: ``reset`` ends whatever is running and the first observation after it
starts the next (the observation names the task and the layout, see ``deploy.py``).

``bench_name`` is ``sim-exam``, RoboShadow's bench (two AgileX Pipers, absolute end-effector
actions, the robot ``sim_exam``), and the default.  Upstream PyRUA-Lean also serves RoboDojo;
RoboShadow's copy keeps its own bench only.
Once an episode is over, ``trial_end`` is answered with its record: what ran (this
library's commit, the runtime, the model) and what it cost (token counts and, where the
runtime reports it, a price).
"""

from __future__ import annotations

import importlib
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from XPolicyLab.model_template import ModelTemplate

from pyrualean import meter
from pyrualean.hosts.xpolicylab_bridge import STATUS_KEY, Bridge

#: What the tools behind ``robo`` drive: two six-joint arms, one gripper joint each.
ARM_DIM, EE_DIM = [6, 6], [1, 1]
#: Per benchmark: the host module, the default robot, the action type it sends and the
#: env_cfg_type it is evaluated on.
BENCHES: dict[str, dict[str, str]] = {
    "sim-exam": {
        "host": "pyrualean.hosts.xpolicylab_sim_exam",
        "robot": "sim_exam",
        "action_type": "ee",
        "suite": "piper",
    },
}
#: Numbers of a runtime's ``generation`` record that ``trial_end`` reports as usage.
USAGE_KEYS = (
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "reasoning_output_tokens",
    "total_tokens",
    "total_cost_usd",
    "cost_usd",
)


def _bench(name: Any) -> dict[str, str]:
    """The benchmark of ``bench_name`` (sim-exam when it is not set)."""

    key = str(name or "sim-exam").strip().lower()
    if key not in BENCHES:
        raise ValueError(f"PyRUA_Lean serves bench_name {sorted(BENCHES)}, got {name!r}")
    return BENCHES[key]


def _commit() -> str | None:
    """The git commit of the checkout this library is imported from (with ``-dirty`` for
    uncommitted changes), if it is in one: RoboShadow's commit for its vendored copy."""

    import pyrualean

    root = Path(pyrualean.__file__).resolve().parents[2]
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "describe", "--always", "--dirty", "--abbrev=40"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _image() -> str:
    """The Apptainer image this server runs in, symlinks resolved; "none" outside one."""

    image = os.environ.get("SIM_EXAM_SIF") or os.environ.get("APPTAINER_CONTAINER")
    return str(Path(image).expanduser().resolve()) if image else "none"


def _hold(obs: dict[str, Any]) -> dict[str, list[float]]:
    """The native action that keeps every joint and gripper where the observation has it."""

    state = obs.get("state") or {}
    return {
        key: [float(v) for v in getattr(value, "tolist", lambda value=value: value)()]
        for key, value in state.items()
        if key.endswith(("arm_joint_state", "ee_joint_state"))
    }


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = dict(model_cfg or {})
        self.poll_s = float(self.cfg.get("poll_s") or 20.0)
        self.wrap_up_s = float(self.cfg.get("wrap_up_s") or 30.0)
        self.bridge = Bridge(poll_s=self.poll_s)
        # fixed now: an episode makes its workspace the working directory
        self.result_dir = Path(
            os.environ.get("PYRUALEAN_RESULT_DIR") or self.cfg.get("result_dir") or "results"
        ).resolve()
        self._episode: threading.Thread | None = None
        self.results: list[dict[str, Any]] = []
        #: XPolicyLab's wiring check (EVAL_ENV_TYPE=debug) has no simulator behind it and no
        #: task to do: the policy then holds the robot where the observation has it, which
        #: runs the closed loop without a model writing programs
        self.debug = str(os.environ.get("EVAL_ENV_TYPE") or "").lower() == "debug"
        self._seen: dict[str, Any] = {}
        self.bench = _bench(self.cfg.get("bench_name"))
        self.host = importlib.import_module(self.bench["host"])
        self.commit = _commit()
        self._record: dict[str, Any] | None = None
        self._check_embodiment()

    def _check_embodiment(self) -> None:
        """The action type this benchmark's tools send, for two six-joint arms."""

        action_type = self.cfg.get("action_type")
        wanted = self.bench["action_type"]
        if action_type not in (None, wanted):
            raise ValueError(
                f"PyRUA_Lean sends {wanted} actions on this benchmark: action_type must be "
                f"{wanted!r}, got {action_type!r}"
            )
        env_cfg_type = self.cfg.get("env_cfg_type")
        if not env_cfg_type:
            return
        from XPolicyLab.utils.process_data import get_robot_action_dim_info

        dims = get_robot_action_dim_info(env_cfg_type)
        if list(dims["arm_dim"]) != ARM_DIM or list(dims["ee_dim"]) != EE_DIM:
            raise ValueError(
                f"PyRUA_Lean drives two six-joint arms with one gripper joint each; "
                f"{env_cfg_type} has arm_dim {dims['arm_dim']} and ee_dim {dims['ee_dim']}"
            )

    # -- what XPolicyLab's policy server calls -------------------------------------------------

    def reset(self) -> None:
        if self.debug:
            self._seen = {}
            return
        # whatever was running belongs to an episode the client has left
        self.bridge.abandon()
        meter.stop()
        self.bridge = Bridge(poll_s=self.poll_s)
        self._episode = None
        self._record = None
        self.bridge.reset()

    def update_obs(self, obs: dict[str, Any]) -> None:
        if self.debug:
            self._seen = obs
            return
        first = self._episode is None
        robot = self._robot() if first else ""
        self.bridge.update_obs(obs)
        if first:
            info = (obs.get("additional_info") or {}).get(STATUS_KEY) or {}
            self._episode = threading.Thread(
                target=self._play,
                args=(self.bridge, dict(info), robot),
                name="pyrualean-episode",
                daemon=True,
            )
            self._episode.start()

    def get_action(self) -> list[dict[str, Any]]:
        if self.debug:
            return [_hold(self._seen)]
        return self.bridge.get_action()

    def get_usage(self) -> dict[str, int] | None:
        """Model calls and output tokens of this episode so far; ``None`` from the Codex runtime.

        sim-exam's token clock (``--latency tokens:RATE,OVERHEAD``) charges each action for
        what the model generated since the previous one (``deploy.py``'s session).
        """
        return meter.read()

    def on_trial_end(self, result: dict[str, Any] | None = None) -> Any:
        """The benchmark's verdict, reported by ``deploy.py`` when the episode is over.

        Answered once the episode's record is on disk, or after ``wrap_up_s``: after its
        last trial the client exits, and the script that started this server stops it at
        once.  The wait must stay below the client's request timeout (``request_timeout_s``
        of deploy.yml): a late answer there is an exception in the client, and the trial is
        not recorded.

        The answer is the episode's record (:meth:`_report`) once there is one, else True.
        A verdict reported more than once keeps the first; sim-exam's reports ``SR``, which
        the bridge reads as the success.
        """

        if self.debug:
            return True
        if self.bridge.over is None:
            self.bridge.episode_end(result)
        episode = self._episode
        if episode is not None and episode is not threading.current_thread():
            episode.join(self.wrap_up_s)
        return self._record if self._record is not None else True

    def update_obs_batch(self, obs_list: Any) -> None:
        raise NotImplementedError("one conversation drives one environment: eval_batch is false")

    def get_action_batch(self, env_idx_list: Any = None) -> Any:
        raise NotImplementedError("one conversation drives one environment: eval_batch is false")

    # -- the episode ---------------------------------------------------------------------------

    def _robot(self) -> str:
        """The robot the programs are written against (``robot`` of ``deploy.yml``)."""

        return str(self.cfg.get("robot") or self.bench["robot"])

    def _report(self, result: dict[str, Any], out: Path, model: str, runtime: str) -> dict:
        """What ``trial_end`` answers: what ran, what it used, where its record is."""

        generation = result.get("generation") or {}
        usage = {
            key: generation[key]
            for key in USAGE_KEYS
            if isinstance(generation.get(key), (int, float))
            and not isinstance(generation.get(key), bool)
        }
        agent = {
            "system": "pyrualean",
            "commit": self.commit or "unknown",
            "runtime": runtime,
            "model": model,
            "robot": str(result.get("robot") or self._robot()),
            "primitives": str(self.cfg.get("primitives") or "no-vla"),
            # The server's Apptainer image (sim-exam pins it per plan), resolved.
            "image": _image(),
        }
        return {
            "agent": agent,
            "usage": usage,
            "status": result.get("status"),
            "environment_success": result.get("environment_success"),
            "tool_turns": result.get("tool_turns"),
            "policy_wall_s": result.get("policy_wall_s"),
            "record": str(out),
        }

    def _play(self, bridge: Bridge, info: dict[str, Any], robot: str) -> None:
        from pyrualean.play import play_episode

        task = str(info.get("task_name") or self.cfg.get("task_name"))
        layout = int(info.get("layout", 0))
        gpu = self.cfg.get("gpu_id")
        cell = self.host.Cell(
            suite=str(self.cfg.get("env_cfg_type") or self.bench["suite"]),
            task=task,
            seed=layout,
            cuda_device=int(gpu) if gpu not in (None, "") else None,
        )
        # The pid keeps two servers that start an episode in the same second apart.
        run_id = f"{task}_l{layout}_s{info.get('eval_seed', 0)}-{os.getpid()}-{int(time.time())}"
        out = self.result_dir / run_id
        model = str(self.cfg.get("model") or os.environ["PYRUALEAN_MODEL"])
        runtime = str(self.cfg.get("runtime") or "openai")
        try:
            result = play_episode(
                cell,
                out,
                arm="cells",
                model=model,
                robot=robot,
                runtime=runtime,
                primitives=str(self.cfg.get("primitives") or "no-vla"),
                images=str(self.cfg.get("images") or "on-demand"),
                feedback=str(self.cfg.get("feedback") or "pure"),
                max_turns=int(self.cfg.get("max_turns") or 100),
                budget_s=float(self.cfg.get("budget_s") or 5400.0),
                base_url=os.environ.get("PYRUALEAN_BASE_URL"),
                api_key_env=os.environ.get("PYRUALEAN_API_KEY_ENV"),
                boot_options={"bridge": bridge},
                openai_options=dict(self.cfg.get("openai_options") or {}),
                **{
                    key: str(self.cfg[key])
                    for key in (
                        "reasoning_effort",
                        "codex_bin",
                        "codex_home",
                        "claude_cli",
                        "pi_bin",
                        "pi_config",
                    )
                    if self.cfg.get(key)
                },
            )
            self.results.append(
                {k: result.get(k) for k in ("status", "environment_success", "task", "robot")}
            )
            self._record = self._report(result, out, model, runtime)
            print(
                f"[Model] {task} layout {layout}: status {result.get('status')}, "
                f"success {result.get('environment_success')}  ({out})",
                flush=True,
            )
        finally:
            # whatever happened, the client must not wait for an action that will not come
            bridge.finish()
