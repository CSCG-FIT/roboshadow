"""The evaluation directory: its layout, its claims and what its files mean.

This is the only module that knows how a batch evaluation is laid out on disk.
The plan writes ``eval.json`` through it, workers claim episodes and record
results through it, and the report reads everything through ``eval_status``.
An external monitoring tool (none is part of this repository, which stays
command line and files only) imports this module from a checkout and calls
the same function instead of repeating the rules. It needs nothing but the
standard library and runs on the compute nodes' host Python 3.9, so it never
imports ``sim_exam``.

Layout (``<id>`` is ``<TASK>-L<level>-s<seed>-v<variant>``, ``<k>`` counts from 1)::

    <EVAL>/
      eval.json                    the plan, written once (create_eval)
      claims/<id>/a<k>/            one attempt; made with mkdir, which is the claim
          claim.json               who claimed it (claim_next)
          result.json              how the episode process ended (write_result)
      episodes/<id>/a<k>/          the episode's own output directory (--output)
      logs/<id>.a<k>.log           stdout and stderr of the episode process
      workers/<worker>/heartbeat.json, worker.log, server-<slot>.log
      slurm/                       sbatch outputs and jobs.jsonl

Entry points::

    plan      validate_spec, create_eval, episode_id
    worker    load_spec, worker_id, write_heartbeat, claim_next, retry_wait_s,
              wall_limit_s, slot_limit, write_result
    submit    append_job, slot_limit
    readers   find_evals, eval_status, episode_status, read_workers,
              alive_workers, read_jobs, reference_path
    report    aggregate, count_statuses (over any subset of episode rows),
              over_task_levels (a reference line over another grid)
    paths     claim_dir, episode_dir, log_path, worker_dir, heartbeat_path,
              worker_log_path, server_log_path, slurm_dir, jobs_path

Status rules
------------
A worker is *alive* while its ``heartbeat.json`` was modified less than
``ALIVE_S`` (120 s) ago.

Attempt status, decided in this order:

1. ``summary.json`` in the episode directory is readable: ``success`` when its
   ``error`` is null and ``report.SR == 1``, ``failed`` when ``error`` is null
   otherwise, ``error`` when ``error`` is set. A summary without a usable
   report (no numbers to average) is an ``error`` too. Every episode command
   (``xpolicylab``, ``run`` and ``hold``) sets ``error`` only for an exception
   or an interrupt, before the scorer ended the episode or while its session
   ended; neither is a result.
2. else ``result.json`` exists: ``error`` (``result.reason``, or "no summary.json").
3. else the claiming worker is alive, or the claim is younger than
   ``CLAIM_GRACE_S`` (60 s): ``running``; otherwise ``lost``. While no
   ``claim.json`` is visible the worker is unknown, and the attempt stays
   ``running`` until the claim is ``ALIVE_S`` old: an NFS client that looked
   into a new claim directory before the file was written keeps not seeing
   it while it caches that directory (measured between two nodes: 21 to 26 s).

Episode status: ``pending`` without attempts; ``running``, ``success`` and
``failed`` follow the latest attempt; a latest attempt that is ``error`` or
``lost`` makes the episode ``retry`` while it has fewer than ``max_attempts``
attempts, else ``error``. *Claimable* is ``pending`` or ``retry``. *Valid* is
``success`` or ``failed``: the episode ran to its own end under the scorer.
Only valid episodes enter a mean; every aggregate carries the counts of the
other statuses so the denominator is always visible.

Claims
------
``claim_next`` hands out attempts: never-claimed episodes first, then retries,
both in round-robin order over the task-levels (the first planned episode of
every task-level, then the second, ...), so partial results cover the whole
grid early. The claim itself is ``mkdir claims/<id>/a<k>``, which is atomic
on NFS: whoever loses a race gets ``FileExistsError`` and moves on to the next
episode. ``k`` is always the latest attempt plus one and at most
``max_attempts``. An attempt that ended without a visible ``summary.json`` is
retried only ``SETTLE_S`` (90 s) after its ``result.json``: another NFS client
can see the result before the summary, and retrying a finished episode would
replace a valid result. ``claim_next`` returns None when nothing can be
claimed now; ``retry_wait_s`` tells whether such a retry is about to open up.

What ``eval_status(directory)`` returns
---------------------------------------
A JSON-serialisable dict (schema ``sim_exam.eval-status.v1``)::

    schema          "sim_exam.eval-status.v1"
    path            absolute path of the evaluation directory
    generated_utc   ISO time of this reading; generated_unix: the same as seconds
    spec            eval.json without "episodes" (name, created_utc, description,
                    policy, split, seeds, max_attempts, wall_limit, runtime,
                    references, skipped); a plan written before policy.clock
                    existed has the clock it ran on, PAUSED_CLOCK (null for
                    the other kinds); one written before
                    policy.depth_calibration existed has false (null for the
                    other kinds), a clock written before
                    policy.clock.inference existed has inference "local", and
                    a server written before policy.server.gpu existed has gpu
                    "shared"
    counts          episodes by status: planned, pending, running, success,
                    failed, retry, error (these six add up to planned; here
                    "pending" does NOT include "retry"), plus valid
                    (success + failed) and attempts (attempt directories)
    complete        every planned episode is valid
    finished        nothing is pending, running or waiting for a retry
    episodes        one row per planned episode, in plan order (see below);
                    omitted with eval_status(..., episodes=False)
    cells           one aggregate per task-level, in plan order: task, level and
                    the aggregate keys below
    levels          one summary per level, ascending: level and the summary keys
    total           the summary over all task-levels
    workers         one row per workers/<worker>/, sorted by worker id: the
                    heartbeat's own keys (worker, job, host, pid, gpu, partition,
                    started_utc, updated_utc, state, left_s, slots) plus alive
                    (bool), age_s (seconds since the heartbeat was written, null
                    if never) and, when heartbeat.json cannot be read, error
                    (then only worker, alive, age_s and error are present)
    jobs            the rows of slurm/jobs.jsonl, oldest first: one
                    {job, partition, submitted_utc} per submitted worker job;
                    [] when nothing was submitted through Slurm

The dict belongs to the caller: nothing in it is shared with the files this
module keeps in memory, so it may be changed freely. (``load_spec`` is
different: it returns the remembered plan itself, to be read only.)

Episode row: the plan's keys (``id task level seed variant timeout_s bonus_s
time_mode goal_count``) joined with

    status           pending | running | success | failed | retry | error
    valid            status is success or failed
    attempt_count    attempts made so far (0 when pending)
    attempt          number of the latest attempt, null when pending
    attempt_status   success | failed | error | running | lost, null when pending
    error            why the latest attempt is error or lost, else null: the
                     summary's error, result.reason, "no summary.json", or what
                     could not be read
    summary          whether the latest attempt's summary.json was read
    P Q SR Score penalty            from the latest summary's report, else null
    counts           {contact, protective_stop, press, drop, retry} of that report,
                     else null
    termination_reason, finished, scene_hash, policy_id     of that report
    sim_time_s       summary.simulation_time_s
    wall_time_s      summary.wall_time_s, else result.wall_time_s
    action_count, action_hz         from the summary
    latency_median_s, latency_p90_s, latency_max_s
                     summary.clock.latency_s: the measured wall time of the
                     policy's requests, the first (free) one left out; null
                     for hold and policy
    wait_s           summary.clock.wait_s: simulated time the robot waited
                     for the policy
    usage            the numbers under ``usage`` of the attempt's
                     ``policy_report.json`` (what the policy server answered to
                     ``trial_end``: token counts, cost), else null
    agent            the texts under its ``agent`` (what the policy says it ran:
                     code commit, agent runtime, model), else null
    progress         the contents of progress.json while there is no readable
                     summary (running, lost, or error without summary), else
                     null; also null until the episode has written one
    worker job host slot gpu port claimed_utc      from claim.json
    exit_code finished_utc result_reason           from result.json
    dir              "episodes/<id>/a<k>" relative to the evaluation directory
    log              "logs/<id>.a<k>.log" relative to the evaluation directory
    history          earlier attempts, oldest first: the same keys as above from
                     "error" on, with attempt and status (the attempt's status)

``P`` ... ``wait_s`` come only from ``summary.json``: final for a
valid episode, partial for an ``error`` one. Live numbers of a running episode
are under ``progress`` and nowhere else, so nobody averages them by accident.
An episode whose claim directory cannot be read at all is an ``error`` row
with the reason in ``error`` and every attempt key null; it is never claimed.
``dir`` is where a reader finds the attempt's other files, which this module
does not open: ``progress.jsonl``, ``preview/index.jsonl`` and the images it
names, the camera videos in ``observed/``, ``provenance.json`` and the recorded
episode itself.

Aggregate keys (a cell; all means are over the cell's valid episodes and are
null when it has none)::

    planned valid success failed error running pending   counts; pending includes retry
    complete                                 valid == planned
    Score P Q SR penalty                     means; penalty: points lost to lateness
    Score_sem                                standard error of Score, null for n < 2
    incidents {contact, drop, retry}         mean counts per episode (not scored)
    protective_stop_rate                     share of episodes with a protective stop
    press_rate                               share of episodes with a hand press
    termination {reason: count}              "unfinished" for a null reason
    sim_time_s wall_time_s                   means; wall_time_total_s: sum (0 if none)
    latency_median_s latency_p90_s           median over episodes of the
                                             per-episode median / p90
    wait_s                                   mean
    usage usage_episodes                     key-by-key sums of the valid episodes'
                                             ``usage`` (null if none) and how many
                                             of them have one

Summary keys (a level, or the total): the same keys. Counts, ``termination``,
``wall_time_total_s``, ``usage`` and ``usage_episodes`` are summed; every other number is the macro mean
over the cells that have ``valid > 0`` (each task-level weighs the same,
however many episodes it has); ``Score_sem`` is the standard error of that
macro mean, null unless every contributing cell has one; ``complete`` means
every cell is complete. A level adds ``tasks_planned`` and
``tasks_with_results``; the total adds ``cells_planned`` and
``cells_with_results``. A summary whose ``*_with_results`` is below
``*_planned``, or whose ``complete`` is false, is NOT a result for the whole
grid and must be shown as incomplete.

Reading is safe at any time: a half-written or truncated file is treated as
not yet there, files are re-read only when their inode, size or times change
(a finished attempt costs a few ``stat`` calls per poll), and one unreadable
episode directory becomes an ``error`` row with the reason instead of an
exception. ``eval_status`` raises ``EvalError`` only when ``eval.json`` itself
is missing or breaks its contract. A file holding ``NaN`` or ``Infinity`` is
not JSON and counts as unreadable, so the result always serialises with
``json.dumps(..., allow_nan=False)``.

Cost, measured on a full grid (1080 episodes on NFS): the first reading parses
every file and takes 1.4 to 6 s; after that a poll takes 0.2 to 0.8 s, most of
it one directory listing per claimed episode. A tool that serves several
viewers should keep a status for a second or two instead of computing one per
request.
"""

import copy
import json
import math
import os
import re
import socket
import statistics
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "sim_exam.eval.v1"
STATUS_SCHEMA = "sim_exam.eval-status.v1"
POLICY_KINDS = ("xpolicylab", "policy", "hold")
ACTION_TYPES = ("joint", "ee")
# Every policy block carries all of these; a key that does not apply is null.
POLICY_KEYS = (
    "kind",
    "id",
    "name",
    "action_type",
    "frequency",
    "camera_size",
    "preview_period_s",
    "depth_calibration",
    "timeout_scale",
    "start_pose",
    "checkpoint",
    "server",
    "clock",
)
# policy.clock of a served policy: how its time is charged as simulated time
# (sim_exam/episodes/scheduler.py, which this module cannot import).
CLOCK_LATENCIES = ("wall", "zero", "fixed", "tokens")
CLOCK_ALIGNS = ("start", "time")
# Where the policy computes: next to the simulation (its GPU or node) or
# elsewhere (an API), where the simulation cannot slow it down.
CLOCK_INFERENCES = ("local", "remote")
CLOCK_KEYS = (
    "latency",
    "fixed_latency_s",
    "replan_after",
    "align",
    "inference",
    "token_rate",
    "call_overhead_s",
)
# The clock of a served policy in a plan written before policy.clock existed:
# the simulation waited for every call, and a chunk ran when the last was done.
PAUSED_CLOCK = {
    "latency": "zero",
    "fixed_latency_s": None,
    "replan_after": None,
    "align": "start",
    "inference": "local",
    "token_rate": None,
    "call_overhead_s": None,
}
# policy.server.gpu: where a started policy server computes. "shared": on the
# worker's one GPU, next to the simulation and the renderer. "own": the worker
# job asks for two GPUs; the episodes see only the first and the servers only
# the second, for a model that does not fit next to a heavy scene.
SERVER_GPUS = ("shared", "own")
SPLITS = ("train", "test")
RESULT_REASONS = (None, "wall_limit", "server_died", "interrupted", "launch_failed")

ALIVE_S = 120.0
"""A worker is alive while its heartbeat file is younger than this."""
CLAIM_GRACE_S = 60.0
"""A claim younger than this is running even if its worker has no heartbeat yet.

A claim without a visible ``claim.json`` gets ``ALIVE_S`` instead."""
HEARTBEAT_PERIOD_S = 15.0
"""Workers rewrite their heartbeat at least this often."""
SETTLE_S = 90.0
"""An attempt that ended without a visible summary is retried only after this."""

EPISODE_STATUSES = ("pending", "running", "success", "failed", "retry", "error")
CLAIMABLE = ("pending", "retry")
VALID = ("success", "failed")

COUNT_KEYS = ("contact", "protective_stop", "press", "drop", "retry")
INCIDENT_KEYS = ("contact", "drop", "retry")
MEAN_KEYS = ("Score", "P", "Q", "SR", "penalty")
PLAN_KEYS = (
    "id",
    "task",
    "level",
    "seed",
    "variant",
    "timeout_s",
    "bonus_s",
    "time_mode",
    "goal_count",
)

_UMASK = os.umask(0)
os.umask(_UMASK)
_ATTEMPT_NAME = re.compile(r"a[1-9][0-9]*")
_TASK_NAME = re.compile(r"[A-Za-z0-9_]+")
_CAMERA_SIZE = re.compile(r"[1-9][0-9]*x[1-9][0-9]*")
_MISSING = "missing"


class EvalError(ValueError):
    """``eval.json`` is missing, unreadable or breaks its contract."""


# -- small tools -------------------------------------------------------------------


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _not_json(name):
    raise ValueError("{} is not JSON".format(name))


def read_json(path):
    """The parsed file, or None when it is missing, half-written or not JSON."""
    try:
        with open(str(path), encoding="utf-8") as stream:
            return json.load(stream, parse_constant=_not_json)
    except (OSError, ValueError):
        return None


def atomic_json(path, value):
    """Write JSON so that readers see the old file or the new one, never a part."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    handle, temporary = tempfile.mkstemp(
        dir=str(path.parent), prefix="." + path.name + "."
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.chmod(temporary, 0o666 & ~_UMASK)
        os.replace(temporary, str(path))
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _number(value):
    return value if _is_number(value) else None


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _signature(path):
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _load_json(stream):
    return json.load(stream, parse_constant=_not_json)


def _load_lines(stream):
    """The JSON objects of a line file; a line still being appended is left out."""
    rows = []
    for line in stream:
        try:
            row = json.loads(line, parse_constant=_not_json)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


class _Files:
    """JSON files reduced to the fields in use, re-read only when the file changes.

    The key is the path, the entry is valid for one (device, inode, size,
    mtime, ctime): a rewritten or replaced file is read again, an untouched one
    costs a single ``stat``. Failed reads are never remembered.
    """

    def __init__(self):
        self._entries = {}
        self._lock = threading.Lock()

    def read(self, path, reduce, load=_load_json):
        """``(value, problem)``; problem is None, ``"missing"`` or why it is unreadable."""
        key = str(path)
        signature = _signature(key)
        if signature is None:
            return None, _MISSING
        with self._lock:
            entry = self._entries.get(key)
        if entry is not None and entry[0] == signature:
            return entry[1], None
        try:
            with open(key, encoding="utf-8") as stream:
                value = reduce(load(stream))
        except (OSError, ValueError, TypeError, RecursionError) as error:
            return None, "{}: {}".format(type(error).__name__, error)
        # A file replaced while it was being read is read again next time.
        if _signature(key) == signature:
            with self._lock:
                self._entries[key] = (signature, value)
        return value, None


_FILES = _Files()


def _object(data):
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    return data


# -- eval.json -----------------------------------------------------------------------


def episode_id(task, level, seed, variant, *, single_setting=False):
    if not isinstance(single_setting, bool):
        raise ValueError("single_setting must be a boolean")
    if single_setting:
        if level != 1:
            raise ValueError("a single setting uses internal level 1")
        return "{}-s{}-v{}".format(task, seed, variant)
    return "{}-L{}-s{}-v{}".format(task, level, seed, variant)


def _even_size(size):
    if not isinstance(size, str) or not _CAMERA_SIZE.fullmatch(size):
        return False
    return all(int(side) % 2 == 0 for side in size.split("x"))


def _valid_clock(clock):
    if not isinstance(clock, dict) or set(clock) != set(CLOCK_KEYS):
        return False
    fixed = clock["fixed_latency_s"]
    after = clock["replan_after"]
    rate, overhead = clock["token_rate"], clock["call_overhead_s"]
    return (
        clock["latency"] in CLOCK_LATENCIES
        and (
            _is_number(fixed) and fixed >= 0
            if clock["latency"] == "fixed"
            else fixed is None
        )
        and (after is None or (_is_int(after) and after >= 1))
        and clock["align"] in CLOCK_ALIGNS
        and clock["inference"] in CLOCK_INFERENCES
        and (
            _is_number(rate) and rate > 0 and _is_number(overhead) and overhead >= 0
            if clock["latency"] == "tokens"
            else rate is None and overhead is None
        )
    )


def slot_limit(spec):
    """How many episodes may share a GPU, None for no limit.

    A served policy whose measured wall time is charged as simulated time
    (``policy.clock.latency`` ``wall``) and that computes next to the
    simulation (``policy.clock.inference`` ``local``) runs alone: a second
    episode on the GPU would slow its requests down and so change its
    result. One that computes elsewhere (``remote``) is not slowed down by
    the simulation.
    """
    clock = spec["policy"]["clock"]
    alone = (
        clock is not None
        and clock["latency"] == "wall"
        and clock["inference"] == "local"
    )
    return 1 if alone else None


def job_gpus(spec):
    """GPUs one worker job uses: 2 when the policy server has its own, else 1."""
    server = spec["policy"]["server"]
    return 2 if server is not None and server["gpu"] == "own" else 1


def validate_spec(spec):
    """``spec`` if it follows the ``eval.json`` contract, else ``EvalError`` naming what is wrong."""
    if not isinstance(spec, dict):
        raise EvalError("eval.json must hold a JSON object")
    if spec.get("schema") != SCHEMA:
        raise EvalError(
            "eval.json has schema {!r}, expected {!r}".format(
                spec.get("schema"), SCHEMA
            )
        )
    problems = []

    def need(condition, message):
        if not condition:
            problems.append(message)

    def optional_text(block, key, where):
        need(
            block.get(key) is None or _text(block.get(key)),
            "{}.{} must be null or a nonempty string".format(where, key),
        )

    need(_text(spec.get("name")), "name must be a nonempty string")
    need(_text(spec.get("created_utc")), "created_utc must be a string")
    need(isinstance(spec.get("description", ""), str), "description must be a string")

    policy = spec.get("policy")
    if not isinstance(policy, dict):
        problems.append("policy must be an object")
    else:
        kind = policy.get("kind")
        need(kind in POLICY_KINDS, "policy.kind must be one of {}".format(POLICY_KINDS))
        for key in POLICY_KEYS:
            # Readers index these keys; an absent one is not the same as null.
            need(key in policy, "policy.{} is missing (null if not used)".format(key))
        need(_text(policy.get("id")), "policy.id must be a nonempty string")
        optional_text(policy, "checkpoint", "policy")
        frequency = policy.get("frequency")
        if kind == "policy":
            need(
                frequency is None,
                "policy.frequency must be null for a policy module (its FREQUENCY "
                "decides)",
            )
        else:
            need(
                _is_int(frequency) and frequency > 0,
                "policy.frequency must be a positive integer",
            )
        if kind in ("xpolicylab", "policy"):
            need(_text(policy.get("name")), "policy.name must be a nonempty string")
            size = policy.get("camera_size")
            need(
                size is None or _even_size(size),
                "policy.camera_size must be null or WIDTHxHEIGHT, both even "
                "(the episode command refuses any other size)",
            )
        else:
            for key in ("name", "camera_size"):
                need(
                    policy.get(key) is None,
                    "policy.{} applies to xpolicylab and policy only and must be "
                    "null".format(key),
                )
        if kind == "xpolicylab":
            need(
                policy.get("action_type") in ACTION_TYPES,
                "policy.action_type must be one of {}".format(ACTION_TYPES),
            )
            period = policy.get("preview_period_s")
            need(
                _is_number(period) and period >= 0,
                "policy.preview_period_s must be a number >= 0",
            )
            need(
                isinstance(policy.get("depth_calibration"), bool),
                "policy.depth_calibration must be true or false",
            )
            scale = policy.get("timeout_scale")
            need(
                _is_number(scale) and scale > 0,
                "policy.timeout_scale must be a number > 0",
            )
            need(
                policy.get("start_pose") in ("scene", "ready"),
                "policy.start_pose must be scene or ready",
            )
            server = policy.get("server")
            if server is not None:
                need(
                    isinstance(server, dict)
                    and set(server) == {"command", "ready_timeout_s", "gpu"}
                    and _text(server.get("command"))
                    and _is_number(server.get("ready_timeout_s"))
                    and server["ready_timeout_s"] > 0
                    and server.get("gpu") in SERVER_GPUS,
                    "policy.server must be null or {command, ready_timeout_s > 0, "
                    "gpu: shared|own}",
                )
            need(
                _valid_clock(policy.get("clock")),
                "policy.clock must be {latency: wall|zero|fixed|tokens, "
                "fixed_latency_s: seconds >= 0 for fixed else null, replan_after: "
                "null or an integer >= 1, align: start|time, inference: "
                "local|remote, token_rate: > 0 and call_overhead_s: >= 0 for "
                "tokens else null}",
            )
        else:
            for key in (
                "action_type",
                "preview_period_s",
                "depth_calibration",
                "timeout_scale",
                "start_pose",
                "server",
                "clock",
            ):
                need(
                    policy.get(key) is None,
                    "policy.{} applies to xpolicylab only and must be null".format(key),
                )

    need(spec.get("split") in SPLITS, "split must be one of {}".format(SPLITS))
    seeds = spec.get("seeds")
    need(
        isinstance(seeds, dict)
        and _is_int(seeds.get("first"))
        and seeds["first"] >= 0
        and _is_int(seeds.get("count"))
        and seeds["count"] >= 1,
        "seeds must be {first >= 0, count >= 1}",
    )
    need(
        _is_int(spec.get("max_attempts")) and spec["max_attempts"] >= 1,
        "max_attempts must be an integer >= 1",
    )
    limit = spec.get("wall_limit")
    need(
        isinstance(limit, dict)
        and all(
            _is_number(limit.get(key)) and limit[key] >= 0
            for key in ("base_s", "per_sim_s")
        ),
        "wall_limit must be {base_s >= 0, per_sim_s >= 0}",
    )
    runtime = spec.get("runtime")
    if not isinstance(runtime, dict):
        problems.append("runtime must be an object")
    else:
        need(_text(runtime.get("python")), "runtime.python must be a path")
        need(_text(runtime.get("code")), "runtime.code must be a path")
        need(
            runtime.get("code_dirty") is None
            or isinstance(runtime.get("code_dirty"), bool),
            "runtime.code_dirty must be null or a boolean",
        )
        need(
            isinstance(runtime.get("frozen"), bool), "runtime.frozen must be a boolean"
        )
        need("sif" in runtime, "runtime.sif must be a path or null")
        for key in (
            "sif",
            "code_commit",
            "xpolicylab",
            "renderer",
            "client_pythonpath",
        ):
            optional_text(runtime, key, "runtime")
    references = spec.get("references", {})
    need(
        isinstance(references, dict)
        and all(_text(label) and _text(path) for label, path in references.items()),
        "references must map labels to evaluation directories",
    )
    need(
        isinstance(spec.get("skipped", []), list)
        and all(isinstance(row, dict) for row in spec.get("skipped", [])),
        "skipped must be a list of objects",
    )

    episodes = spec.get("episodes")
    if not isinstance(episodes, list):
        problems.append("episodes must be a list")
    else:
        seen = set()
        settings = {}
        task_modes = {}
        for index, row in enumerate(episodes):
            where = "episodes[{}]".format(index)
            if not isinstance(row, dict):
                problems.append(where + " must be an object")
                continue
            task, level = row.get("task"), row.get("level")
            seed, variant = row.get("seed"), row.get("variant")
            if not (
                isinstance(task, str)
                and _TASK_NAME.fullmatch(task)
                and _is_int(level)
                and level >= 1
                and _is_int(seed)
                and seed >= 0
                and _is_int(variant)
                and variant >= 0
            ):
                problems.append(
                    where + " needs task, level >= 1, seed >= 0 and variant >= 0"
                )
                continue
            single = row.get("single_setting", False)
            if not isinstance(single, bool):
                problems.append(where + ".single_setting must be a boolean")
                continue
            if single and level != 1:
                problems.append(where + ": a single setting uses internal level 1")
                continue
            if single:
                need(
                    _text(row.get("setting_name")),
                    where + ".setting_name must be a nonempty string",
                )
            else:
                need(
                    "setting_name" not in row,
                    where + ".setting_name requires single_setting",
                )
            mode = task_modes.setdefault(task, single)
            need(
                mode == single,
                where + ": one task cannot mix graded and single settings",
            )
            metadata = (single, row.get("setting_name"))
            existing = settings.setdefault((task, level), metadata)
            need(existing == metadata, where + ": inconsistent setting metadata")
            identity = episode_id(task, level, seed, variant, single_setting=single)
            need(
                row.get("id") == identity,
                "{}.id is {!r}, expected {!r}".format(where, row.get("id"), identity),
            )
            need(identity not in seen, "{} repeats {}".format(where, identity))
            seen.add(identity)
            need(
                _is_number(row.get("timeout_s")) and row["timeout_s"] > 0,
                where + ".timeout_s must be a positive number",
            )
            need(
                _is_number(row.get("bonus_s")) and row["bonus_s"] >= 0,
                where + ".bonus_s must be a number >= 0",
            )
            need(_text(row.get("time_mode")), where + ".time_mode must be a string")
            need(
                _is_int(row.get("goal_count")) and row["goal_count"] >= 1,
                where + ".goal_count must be an integer >= 1",
            )
            if len(problems) > 20:
                break
    if problems:
        shown = "; ".join(problems[:8])
        more = len(problems) - 8
        raise EvalError(
            "eval.json breaks the {} contract: {}{}".format(
                SCHEMA, shown, " (and {} more)".format(more) if more > 0 else ""
            )
        )
    return spec


def _spec_text(spec):
    """Readable JSON: one line per episode instead of eleven."""
    rows = {key: spec.get(key, []) for key in ("episodes", "skipped")}
    head = {key: value for key, value in spec.items() if key not in rows}
    text = json.dumps(head, ensure_ascii=False, allow_nan=False, indent=2)
    for key, items in rows.items():
        lines = ",\n".join(
            "    " + json.dumps(item, ensure_ascii=False, allow_nan=False)
            for item in items
        )
        block = "[\n{}\n  ]".format(lines) if items else "[]"
        text = '{},\n  "{}": {}\n}}'.format(
            text[: text.rindex("}")].rstrip(), key, block
        )
    return text + "\n"


def create_eval(directory, spec):
    """Create a new evaluation directory holding ``eval.json``.

    An existing directory is refused (``EvalError``): an evaluation is planned
    once and ``eval.json`` is never rewritten. The file appears complete or not
    at all, so a reader scanning the parent never sees half a plan; if writing
    fails, the new directory is removed again.
    """
    validate_spec(spec)
    text = _spec_text(spec)
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    try:
        directory.mkdir()
    except FileExistsError:
        raise EvalError(
            "{} already exists; an evaluation directory is created once".format(
                directory
            )
        ) from None
    temporary = directory / ".eval.json.partial"
    try:
        with open(str(temporary), "x", encoding="utf-8") as stream:
            stream.write(text)
        os.chmod(str(temporary), 0o666 & ~_UMASK)
        os.replace(str(temporary), str(directory / "eval.json"))
    except BaseException:
        for remove, path in ((os.unlink, temporary), (os.rmdir, directory)):
            try:
                remove(str(path))
            except OSError:
                pass
        raise
    return directory


def _read_spec(spec):
    """``validate_spec`` for a plan read from its ``eval.json``.

    A plan written before ``policy.clock`` existed ran a served policy on the
    paused clock, which is ``PAUSED_CLOCK``; it is read with that clock (null
    for the other kinds). A clock written before ``policy.clock.inference``
    existed ran the policy next to the simulation: it is read as ``local``.
    One written before ``policy.depth_calibration`` existed sent no depth: it
    is read as false (null for the other kinds), and one written before
    ``policy.start_pose`` existed started from the scene's joints: ``scene``.
    A server written before ``policy.server.gpu`` existed ran on the worker's
    one GPU: ``shared``. Each file stays as it is; a
    new plan always carries every key
    (``create_eval`` checks it).
    """
    policy = spec.get("policy") if isinstance(spec, dict) else None
    if isinstance(policy, dict):
        served = policy.get("kind") == "xpolicylab"
        if "clock" not in policy:
            policy["clock"] = dict(PAUSED_CLOCK) if served else None
        if "depth_calibration" not in policy:
            policy["depth_calibration"] = False if served else None
        if "timeout_scale" not in policy:
            policy["timeout_scale"] = 1 if served else None
        if "start_pose" not in policy:
            policy["start_pose"] = "scene" if served else None
        if isinstance(policy.get("server"), dict):
            policy["server"].setdefault("gpu", "shared")
    clock = policy.get("clock") if isinstance(policy, dict) else None
    if isinstance(clock, dict) and "inference" not in clock:
        clock["inference"] = "local"
    if isinstance(clock, dict):
        for key in ("token_rate", "call_overhead_s"):
            clock.setdefault(key, None)
    return validate_spec(spec)


def load_spec(directory):
    """The validated ``eval.json`` of an evaluation directory (``EvalError`` otherwise).

    The dict is kept in memory until the file changes: read it, do not modify it.
    """
    path = Path(directory) / "eval.json"
    spec, problem = _FILES.read(path, _read_spec)
    if problem == _MISSING:
        raise EvalError(
            "{} is not an evaluation directory: no eval.json".format(directory)
        )
    if problem is not None:
        raise EvalError("{}: {}".format(path, problem))
    return spec


def is_eval_dir(path):
    return (Path(path) / "eval.json").is_file()


def find_evals(root):
    """The evaluation directories directly under ``root``, sorted by name."""
    try:
        children = sorted(Path(root).iterdir())
    except OSError:
        return []
    return [child for child in children if is_eval_dir(child)]


def reference_path(directory, value):
    """Where a ``references`` value points: relative to the evaluation directory, or absolute."""
    return Path(os.path.normpath(os.path.join(str(directory), value)))


def wall_limit_s(spec, row):
    """Wall-clock budget of one episode process: ``base_s + per_sim_s * timeout_s``."""
    limit = spec["wall_limit"]
    return limit["base_s"] + limit["per_sim_s"] * row["timeout_s"]


def claim_order(spec):
    """The plan's rows in the order they are handed out.

    Round-robin over the task-levels: the first planned episode of each, then
    the second of each, ... so a partly finished evaluation covers every cell.
    """
    position, keyed = {}, []
    for index, row in enumerate(spec["episodes"]):
        cell = (row["task"], row["level"])
        keyed.append((position.get(cell, 0), index, row))
        position[cell] = position.get(cell, 0) + 1
    keyed.sort(key=lambda item: item[:2])
    return [row for _, _, row in keyed]


# -- paths ---------------------------------------------------------------------------


def claim_dir(directory, episode, attempt):
    return Path(directory) / "claims" / episode / "a{}".format(attempt)


def episode_dir(directory, episode, attempt):
    """The episode command's ``--output``; the episode process creates it."""
    return Path(directory) / "episodes" / episode / "a{}".format(attempt)


def log_path(directory, episode, attempt):
    return Path(directory) / "logs" / "{}.a{}.log".format(episode, attempt)


def worker_dir(directory, worker):
    return Path(directory) / "workers" / worker


def heartbeat_path(directory, worker):
    return worker_dir(directory, worker) / "heartbeat.json"


def worker_log_path(directory, worker):
    return worker_dir(directory, worker) / "worker.log"


def server_log_path(directory, worker, slot):
    return worker_dir(directory, worker) / "server-{}.log".format(slot)


def slurm_dir(directory):
    return Path(directory) / "slurm"


def jobs_path(directory):
    return slurm_dir(directory) / "jobs.jsonl"


def read_jobs(directory):
    """The rows of ``slurm/jobs.jsonl``, oldest first; ``[]`` without that file.

    One ``{job, partition, submitted_utc}`` per submitted worker job. A job
    listed here without a worker of the same ``job`` has not started (or never
    wrote a heartbeat).
    """
    rows, _ = _FILES.read(jobs_path(directory), list, _load_lines)
    return [dict(row) for row in rows or ()]


def append_job(directory, job, partition):
    """Add one submitted worker job to ``slurm/jobs.jsonl``; returns its row."""
    row = {"job": str(job), "partition": partition, "submitted_utc": utc_now()}
    path = jobs_path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return row


# -- workers -------------------------------------------------------------------------


def short_hostname():
    return socket.gethostname().split(".")[0]


def worker_id(job=None, host=None, pid=None):
    """``<SLURM_JOB_ID or "local">-<short hostname>-<pid>``."""
    return "{}-{}-{}".format(
        job or os.environ.get("SLURM_JOB_ID") or "local",
        host or short_hostname(),
        os.getpid() if pid is None else pid,
    )


def write_heartbeat(directory, heartbeat):
    """Atomically rewrite ``workers/<worker>/heartbeat.json``; stamps ``updated_utc``.

    ``heartbeat`` carries the keys of the contract (worker, job, host, pid, gpu,
    partition, started_utc, state, left_s, slots). Call it at least every
    ``HEARTBEAT_PERIOD_S``: liveness is the age of this file.
    """
    record = dict(heartbeat)
    if not _text(record.get("worker")):
        raise ValueError("A heartbeat needs its worker id")
    record["updated_utc"] = utc_now()
    atomic_json(heartbeat_path(directory, record["worker"]), record)
    return record


def read_workers(directory, now=None):
    """Every worker's last heartbeat with ``alive`` and ``age_s``, sorted by worker id."""
    now = time.time() if now is None else now
    try:
        names = sorted(
            entry.name
            for entry in os.scandir(str(Path(directory) / "workers"))
            if not entry.name.startswith(".")
        )
    except OSError:
        return []
    rows = []
    for name in names:
        path = heartbeat_path(directory, name)
        try:
            age = now - os.stat(str(path)).st_mtime
        except OSError:
            age = None
        heartbeat, problem = _FILES.read(path, _object)
        row = copy.deepcopy(heartbeat) if heartbeat else {}
        row["worker"] = name
        row["age_s"] = None if age is None else round(max(0.0, age), 3)
        row["alive"] = age is not None and age < ALIVE_S
        if problem is not None:
            row["error"] = "heartbeat.json is {}".format(
                "missing" if problem == _MISSING else "unreadable: " + problem
            )
        rows.append(row)
    return rows


def alive_workers(directory, now=None):
    """Ids of the workers whose heartbeat is younger than ``ALIVE_S``."""
    return {row["worker"] for row in read_workers(directory, now) if row["alive"]}


# -- attempts and episodes -----------------------------------------------------------

_CLAIM_BLANK = {
    "worker": None,
    "job": None,
    "host": None,
    "slot": None,
    "gpu": None,
    "port": None,
    "claimed_utc": None,
}
_RESULT_BLANK = {"exit_code": None, "finished_utc": None, "result_reason": None}
_SUMMARY_BLANK = {
    "P": None,
    "Q": None,
    "SR": None,
    "Score": None,
    "penalty": None,
    "counts": None,
    "termination_reason": None,
    "finished": None,
    "scene_hash": None,
    "policy_id": None,
    "sim_time_s": None,
    "wall_time_s": None,
    "action_count": None,
    "action_hz": None,
    "latency_median_s": None,
    "latency_p90_s": None,
    "latency_max_s": None,
    "wait_s": None,
    "usage": None,
    "agent": None,
}


def _claim_fields(data):
    data = _object(data)
    return {key: data.get(key) for key in _CLAIM_BLANK}


def _result_fields(data):
    data = _object(data)
    return {
        "exit_code": data.get("exit_code"),
        "finished_utc": data.get("finished_utc"),
        "result_reason": data.get("reason"),
        "wall_time_s": _number(data.get("wall_time_s")),
    }


def _summary_fields(data):
    data = _object(data)
    report = data.get("report") if isinstance(data.get("report"), dict) else {}
    counts = report.get("counts")
    if isinstance(counts, dict) and "press" not in counts:
        # Reports from before hand presses were told apart recorded none.
        counts = dict(counts, press=0)
    if isinstance(counts, dict) and all(
        _is_int(counts.get(key)) and counts[key] >= 0 for key in COUNT_KEYS
    ):
        counts = {key: counts[key] for key in COUNT_KEYS}
    else:
        counts = None
    clock = data.get("clock")
    clock = clock if isinstance(clock, dict) else {}
    latency = clock.get("latency_s")
    latency = latency if isinstance(latency, dict) else {}
    error = data.get("error")
    reason, solved = report.get("termination_reason"), report.get("SR")
    fields = {
        "P": _number(report.get("P")),
        "Q": _number(report.get("Q")),
        "SR": int(solved)
        if solved in (0, 1) and not isinstance(solved, bool)
        else None,
        "Score": _number(report.get("Score")),
        "penalty": _number(report.get("penalty")),
        "counts": counts,
        "termination_reason": None if reason is None else str(reason),
        "finished": report.get("finished")
        if isinstance(report.get("finished"), bool)
        else None,
        "scene_hash": report.get("scene_hash"),
        "policy_id": report.get("policy_id"),
        "sim_time_s": _number(data.get("simulation_time_s")),
        "wall_time_s": _number(data.get("wall_time_s")),
        "action_count": data.get("action_count"),
        "action_hz": data.get("action_hz"),
        "latency_median_s": _number(latency.get("median")),
        "latency_p90_s": _number(latency.get("p90")),
        "latency_max_s": _number(latency.get("max")),
        "wait_s": _number(clock.get("wait_s")),
    }
    scored = counts is not None and all(fields[key] is not None for key in MEAN_KEYS)
    return {
        "fields": fields,
        "error": None if error is None else str(error),
        "scored": scored,
    }


def _policy_report_fields(data):
    """The numbers under ``usage`` and the texts under ``agent`` of a policy report."""
    data = _object(data)
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    agent = data.get("agent") if isinstance(data.get("agent"), dict) else {}
    usage = {
        str(key): value
        for key, value in usage.items()
        if _is_number(value) and not isinstance(value, bool)
    }
    agent = {str(key): str(value) for key, value in agent.items() if _text(value)}
    return {"usage": usage or None, "agent": agent or None}


def attempt_numbers(directory, episode):
    """Attempt numbers that were claimed, ascending; ``[]`` when never claimed."""
    try:
        with os.scandir(str(Path(directory) / "claims" / episode)) as entries:
            numbers = [
                int(entry.name[1:])
                for entry in entries
                if _ATTEMPT_NAME.fullmatch(entry.name)
            ]
    except FileNotFoundError:
        return []
    return sorted(numbers)


def _unreadable(name, problem):
    return "{} is unreadable ({})".format(name, problem)


def _attempt(directory, episode, number, alive, now):
    """One attempt's record: its status and everything known about it."""
    claimed = claim_dir(directory, episode, number)
    output = episode_dir(directory, episode, number)
    record = {"attempt": number, "status": None, "error": None, "summary": False}
    record.update(_SUMMARY_BLANK)
    record["progress"] = None
    record.update(_CLAIM_BLANK)
    record.update(_RESULT_BLANK)
    record["dir"] = "episodes/{}/a{}".format(episode, number)
    record["log"] = "logs/{}.a{}.log".format(episode, number)

    claim, claim_problem = _FILES.read(claimed / "claim.json", _claim_fields)
    if claim is not None:
        record.update(claim)
    result, result_problem = _FILES.read(claimed / "result.json", _result_fields)
    if result is not None:
        record.update(result)
    summary, summary_problem = _FILES.read(output / "summary.json", _summary_fields)

    if summary is not None:
        wall_time_s = record["wall_time_s"]
        record["summary"] = True
        record.update(summary["fields"])
        if record["counts"] is not None:
            record["counts"] = dict(record["counts"])
        if record["wall_time_s"] is None:
            record["wall_time_s"] = wall_time_s
        report, _ = _FILES.read(output / "policy_report.json", _policy_report_fields)
        if report is not None:
            record.update(copy.deepcopy(report))
        if summary["error"] is not None:
            record["status"], record["error"] = "error", summary["error"]
        elif not summary["scored"]:
            record["status"] = "error"
            record["error"] = "summary.json has no usable report"
        else:
            record["status"] = "success" if record["SR"] == 1 else "failed"
        return record

    progress, _ = _FILES.read(output / "progress.json", _object)
    record["progress"] = copy.deepcopy(progress)
    summary_note = (
        None
        if summary_problem == _MISSING
        else _unreadable("summary.json", summary_problem)
    )
    if result_problem != _MISSING:
        record["status"] = "error"
        reason = record["result_reason"] or summary_note or "no summary.json"
        if result is None:
            reason += "; " + _unreadable("result.json", result_problem)
        record["error"] = str(reason)
        return record

    try:
        age = now - os.stat(str(claimed)).st_mtime
    except OSError:
        age = None
    worker = record["worker"]
    # Without a visible claim.json there is no worker to ask, so the claim gets
    # as long as a worker gets before it is declared dead (see the docstring).
    grace = ALIVE_S if claim is None else CLAIM_GRACE_S
    if (isinstance(worker, str) and worker in alive) or (
        age is not None and age < grace
    ):
        record["status"] = "running"
        return record
    record["status"] = "lost"
    if claim is None:
        record["error"] = "lost: claim.json is {}".format(
            "missing" if claim_problem == _MISSING else "unreadable"
        )
    else:
        record["error"] = "lost: worker {} stopped heartbeating".format(worker)
    if summary_note:
        record["error"] += "; " + summary_note
    return record


def _blank_row(row):
    out = {key: row.get(key) for key in PLAN_KEYS}
    if row.get("single_setting", False):
        out.update(single_setting=True, setting_name=row["setting_name"])
    out.update(status="pending", valid=False, attempt_count=0, attempt=None)
    out.update(attempt_status=None, error=None, summary=False)
    out.update(_SUMMARY_BLANK)
    out["progress"] = None
    out.update(_CLAIM_BLANK)
    out.update(_RESULT_BLANK)
    out.update(dir=None, log=None, history=[])
    return out


def _episode_row(directory, row, spec, alive, now):
    out = _blank_row(row)
    numbers = attempt_numbers(directory, row["id"])
    if not numbers:
        return out
    records = [_attempt(directory, row["id"], k, alive, now) for k in numbers]
    latest = records[-1]
    status = latest["status"]
    if status in ("error", "lost"):
        status = "retry" if numbers[-1] < spec["max_attempts"] else "error"
    out.update(latest)
    out.update(
        status=status,
        valid=status in VALID,
        attempt_count=numbers[-1],
        attempt_status=latest["status"],
        history=records[:-1],
    )
    return out


def episode_status(directory, episode, now=None):
    """The status row of one planned episode (``KeyError`` for an unknown id)."""
    spec = load_spec(directory)
    now = time.time() if now is None else now
    row = next((row for row in spec["episodes"] if row["id"] == episode), None)
    if row is None:
        raise KeyError(episode)
    return _guarded_row(directory, row, spec, alive_workers(directory, now), now)


def _guarded_row(directory, row, spec, alive, now):
    try:
        return _episode_row(directory, row, spec, alive, now)
    except Exception as error:  # one odd directory must not hide all the others
        out = _blank_row(row)
        out.update(
            status="error",
            error="unreadable episode state: {}: {}".format(
                type(error).__name__, error
            ),
        )
        return out


# -- claims --------------------------------------------------------------------------


def _take(directory, row, attempt, claim):
    """Make the claim directory; None when another worker already has it.

    No claim is left without an owner: the log's directory is made before the
    claim, and a claim whose ``claim.json`` cannot be written gets a
    ``launch_failed`` result before the error goes on to the caller.
    """
    path = claim_dir(directory, row["id"], attempt)
    log = log_path(directory, row["id"], attempt)
    path.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.mkdir()
    except FileExistsError:
        return None
    record = dict(claim, episode=row["id"], attempt=attempt, claimed_utc=utc_now())
    try:
        atomic_json(path / "claim.json", record)
    except OSError:
        try:
            write_result(
                directory,
                row["id"],
                attempt,
                exit_code=None,
                wall_time_s=0.0,
                reason="launch_failed",
            )
        except OSError:
            pass  # then the attempt is lost ALIVE_S after its claim
        raise
    return {
        "row": dict(row),
        "attempt": attempt,
        "claim": record,
        "output": str(episode_dir(directory, row["id"], attempt)),
        "log": str(log),
    }


def claim_next(
    directory,
    worker,
    *,
    slot=None,
    gpu=None,
    port=None,
    job=None,
    host=None,
    accept=None,
    now=None,
):
    """Claim the next claimable episode attempt for ``worker``, or return None.

    Safe when many workers on different nodes call it at once: the claim is an
    atomic ``mkdir``, and a worker that loses the race for one episode tries the
    next. Never-claimed episodes go first, then retries of ``error`` and ``lost``
    attempts (below ``max_attempts``), both in ``claim_order``.

    ``accept(row) -> bool`` restricts the choice, e.g. to episodes whose
    ``wall_limit_s`` still fits in the job's remaining time. None means that
    nothing acceptable is claimable right now.

    Returns ``{"row": a copy of the plan row, "attempt": k, "claim": the
    claim.json just written, "output": the episode directory to pass as
    --output (not created: the episode command wants a new one), "log": the
    log file to write (its directory exists)}``. Whoever gets an attempt owes
    it a ``write_result`` once the episode process has exited, whatever happened.
    An error raised after an attempt was claimed (its ``claim.json`` could not
    be written) comes after that attempt got a ``launch_failed`` result, as far
    as one could be written: no attempt is left running without an owner.
    """
    spec = load_spec(directory)
    order = [row for row in claim_order(spec) if accept is None or accept(row)]
    claim = {
        "episode": None,
        "attempt": None,
        "worker": worker,
        "job": job or os.environ.get("SLURM_JOB_ID") or "local",
        "host": host or short_hostname(),
        "slot": slot,
        "gpu": gpu,
        "port": port,
        "claimed_utc": None,
    }
    try:
        claimed = {entry.name for entry in os.scandir(str(Path(directory) / "claims"))}
    except FileNotFoundError:
        claimed = set()
    for row in order:
        if row["id"] not in claimed:
            taken = _take(directory, row, 1, claim)
            if taken is not None:
                return taken
    now = time.time() if now is None else now
    alive = alive_workers(directory, now)
    for row in order:
        status = _guarded_row(directory, row, spec, alive, now)
        if status["status"] not in CLAIMABLE or _settling_s(directory, status, now):
            continue
        taken = _take(directory, row, status["attempt_count"] + 1, claim)
        if taken is not None:
            return taken
    return None


def _settling_s(directory, status, now):
    """Seconds before a retry of this episode may be claimed (0: now).

    Another NFS client can see ``result.json`` before the ``summary.json`` that
    was written first: a client that looked for the summary too early keeps
    not seeing it while it caches the episode directory (up to a minute with
    the default mount options). A finished episode can therefore look like
    one that died without a summary. Retrying it then would run it twice and
    replace a valid result; waiting costs a real crash ``SETTLE_S`` at most.
    """
    if status["attempt_status"] != "error" or status["summary"]:
        return 0.0
    path = claim_dir(directory, status["id"], status["attempt"]) / "result.json"
    try:
        age = now - os.stat(str(path)).st_mtime
    except OSError:
        return 0.0
    return max(0.0, SETTLE_S - age)


def retry_wait_s(directory, *, accept=None, now=None):
    """Seconds until a retry that ``claim_next`` is holding back opens up, else None.

    ``claim_next`` returns None when nothing can be claimed *now*. Attempts that
    ended moments ago without a visible ``summary.json`` are retried only after
    ``SETTLE_S``; a slot about to stop for good can wait this long and ask again.
    """
    spec = load_spec(directory)
    now = time.time() if now is None else now
    alive = alive_workers(directory, now)
    waits = []
    for row in spec["episodes"]:
        if accept is not None and not accept(row):
            continue
        status = _guarded_row(directory, row, spec, alive, now)
        if status["status"] == "retry":
            waits.append(_settling_s(directory, status, now))
    waits = [wait for wait in waits if wait > 0]
    return min(waits) if waits else None


def write_result(directory, episode, attempt, *, exit_code, wall_time_s, reason=None):
    """Record how an attempt's episode process ended (``result.json``), once.

    ``reason`` is null when the process exited by itself, else one of
    ``RESULT_REASONS``: wall_limit, server_died, interrupted, launch_failed.
    """
    if reason not in RESULT_REASONS:
        raise ValueError("reason must be one of {}".format(RESULT_REASONS))
    path = claim_dir(directory, episode, attempt) / "result.json"
    if not path.parent.is_dir():
        raise FileNotFoundError("{} was never claimed".format(path.parent))
    if path.exists():
        raise FileExistsError("{} is already written".format(path))
    record = {
        "exit_code": exit_code,
        "wall_time_s": wall_time_s,
        "finished_utc": utc_now(),
        "reason": reason,
    }
    atomic_json(path, record)
    return record


# -- aggregates ----------------------------------------------------------------------


def _mean(values):
    values = [value for value in values if value is not None]
    return math.fsum(values) / len(values) if values else None


def _median(values):
    values = [value for value in values if value is not None]
    return statistics.median(values) if values else None


def _cell(rows):
    """The aggregate of one task-level's rows (see the module docstring)."""
    valid = [row for row in rows if row["status"] in VALID]
    count = {status: 0 for status in EPISODE_STATUSES}
    for row in rows:
        count[row["status"]] += 1
    cell = {
        "planned": len(rows),
        "valid": len(valid),
        "success": count["success"],
        "failed": count["failed"],
        "error": count["error"],
        "running": count["running"],
        "pending": count["pending"] + count["retry"],
        "complete": len(valid) == len(rows),
    }
    for key in MEAN_KEYS:
        cell[key] = _mean(row[key] for row in valid)
    scores = [row["Score"] for row in valid]
    cell["Score_sem"] = (
        statistics.stdev(scores) / math.sqrt(len(scores)) if len(scores) > 1 else None
    )
    cell["incidents"] = {
        key: _mean(row["counts"][key] for row in valid) for key in INCIDENT_KEYS
    }
    cell["protective_stop_rate"] = _mean(
        float(row["counts"]["protective_stop"] > 0) for row in valid
    )
    cell["press_rate"] = _mean(float(row["counts"]["press"] > 0) for row in valid)
    termination = {}
    for row in valid:
        reason = row["termination_reason"] or "unfinished"
        termination[reason] = termination.get(reason, 0) + 1
    cell["termination"] = termination
    cell["sim_time_s"] = _mean(row["sim_time_s"] for row in valid)
    cell["wall_time_s"] = _mean(row["wall_time_s"] for row in valid)
    cell["wall_time_total_s"] = math.fsum(row["wall_time_s"] or 0.0 for row in valid)
    cell["latency_median_s"] = _median(row["latency_median_s"] for row in valid)
    cell["latency_p90_s"] = _median(row["latency_p90_s"] for row in valid)
    cell["wait_s"] = _mean(row["wait_s"] for row in valid)
    cell["usage"] = _usage(row["usage"] for row in valid)
    cell["usage_episodes"] = sum(1 for row in valid if row["usage"])
    return cell


def _usage(blocks):
    """Key-by-key sums of ``usage`` blocks; null when there are none."""
    total = {}
    for block in blocks:
        for key, value in (block or {}).items():
            total[key] = total.get(key, 0) + value
    return total or None


def _summary(cells, unit):
    """Macro mean over the cells with results; ``unit`` names the counters."""
    used = [cell for cell in cells if cell["valid"] > 0]
    out = {
        unit + "_planned": len(cells),
        unit + "_with_results": len(used),
    }
    for key in (
        "planned",
        "valid",
        "success",
        "failed",
        "error",
        "running",
        "pending",
    ):
        out[key] = sum(cell[key] for cell in cells)
    out["complete"] = all(cell["complete"] for cell in cells)
    for key in MEAN_KEYS:
        out[key] = _mean(cell[key] for cell in used)
    errors = [cell["Score_sem"] for cell in used]
    out["Score_sem"] = (
        math.sqrt(math.fsum(error * error for error in errors)) / len(errors)
        if errors and all(error is not None for error in errors)
        else None
    )
    out["incidents"] = {
        key: _mean(cell["incidents"][key] for cell in used) for key in INCIDENT_KEYS
    }
    out["protective_stop_rate"] = _mean(cell["protective_stop_rate"] for cell in used)
    out["press_rate"] = _mean(cell["press_rate"] for cell in used)
    termination = {}
    for cell in cells:
        for reason, number in cell["termination"].items():
            termination[reason] = termination.get(reason, 0) + number
    out["termination"] = termination
    out["sim_time_s"] = _mean(cell["sim_time_s"] for cell in used)
    out["wall_time_s"] = _mean(cell["wall_time_s"] for cell in used)
    out["wall_time_total_s"] = math.fsum(cell["wall_time_total_s"] for cell in cells)
    out["latency_median_s"] = _mean(cell["latency_median_s"] for cell in used)
    out["latency_p90_s"] = _mean(cell["latency_p90_s"] for cell in used)
    out["wait_s"] = _mean(cell["wait_s"] for cell in used)
    out["usage"] = _usage(cell["usage"] for cell in cells)
    out["usage_episodes"] = sum(cell["usage_episodes"] for cell in cells)
    return out


def aggregate(rows):
    """``(cells, levels, total)`` of episode rows, as documented in the module docstring."""
    grouped = {}
    for row in rows:
        grouped.setdefault((row["task"], row["level"]), []).append(row)
    cells = []
    for (task, level), members in grouped.items():
        cell = {"task": task, "level": level}
        if members[0].get("single_setting", False):
            cell.update(single_setting=True, setting_name=members[0]["setting_name"])
        cell.update(_cell(members))
        cells.append(cell)
    levels = []
    for single, level in sorted(
        {(cell.get("single_setting", False), cell["level"]) for cell in cells}
    ):
        summary = {"level": level}
        if single:
            summary["single_setting"] = True
        summary.update(
            _summary(
                [
                    cell
                    for cell in cells
                    if cell["level"] == level
                    and cell.get("single_setting", False) == single
                ],
                "tasks",
            )
        )
        levels.append(summary)
    return cells, levels, _summary(cells, "cells")


def count_statuses(rows):
    """The ``counts`` of episode rows, as documented in the module docstring."""
    counts = {"planned": len(rows)}
    counts.update({status: 0 for status in EPISODE_STATUSES})
    for row in rows:
        counts[row["status"]] += 1
    counts["valid"] = counts["success"] + counts["failed"]
    counts["attempts"] = sum(row["attempt_count"] for row in rows)
    return counts


def over_task_levels(status, grid, *, settings=None):
    """An ``eval_status`` (with its episodes) over the task-levels ``grid`` only.

    This is a reference line next to the evaluation whose ``(task, level)``
    keys are ``grid``: its means are then over the same task-levels, and its
    own task-levels outside ``grid`` are left out. Returns ``{"counts",
    "complete", "finished", "cells", "levels", "total"}`` defined as for the
    whole status, plus ``"task_levels": {"evaluated": len(grid), "covered",
    "missing": [{"task", "level"}] in grid order, "outside": how many of its
    own are not in grid}``.

    ``settings`` maps task IDs to their ``single_setting`` flag. A single
    setting never covers the same task's graded L1 reference, or vice versa.
    """
    settings = {} if settings is None else settings

    def identity(item):
        return item["task"], item["level"], item.get("single_setting", False)

    wanted = {(task, level, settings.get(task, False)) for task, level in grid}
    own = {identity(cell) for cell in status["cells"]}
    missing = [
        (task, level)
        for task, level in grid
        if (task, level, settings.get(task, False)) not in own
    ]
    rows = [row for row in status["episodes"] if identity(row) in wanted]
    counts = count_statuses(rows)
    cells, levels, total = aggregate(rows)
    return {
        "counts": counts,
        "complete": counts["valid"] == counts["planned"],
        "finished": counts["pending"] + counts["running"] + counts["retry"] == 0,
        "cells": cells,
        "levels": levels,
        "total": total,
        "task_levels": {
            "evaluated": len(grid),
            "covered": len(grid) - len(missing),
            "missing": [{"task": task, "level": level} for task, level in missing],
            "outside": len(own - wanted),
        },
    }


# -- the whole directory -------------------------------------------------------------


def eval_status(directory, *, episodes=True, now=None):
    """The complete state of an evaluation directory as a JSON-serialisable dict.

    The structure is documented in the module docstring. ``episodes=False``
    leaves the per-episode rows out (enough for an overview); ``now`` (Unix seconds)
    replaces the clock that decides liveness. Raises ``EvalError`` when
    ``eval.json`` is missing or invalid, and for nothing else.
    """
    directory = Path(os.path.abspath(str(directory)))
    spec = load_spec(directory)
    now = time.time() if now is None else now
    workers = read_workers(directory, now)
    alive = {row["worker"] for row in workers if row["alive"]}
    rows = [_guarded_row(directory, row, spec, alive, now) for row in spec["episodes"]]
    counts = count_statuses(rows)
    cells, levels, total = aggregate(rows)
    status = {
        "schema": STATUS_SCHEMA,
        "path": str(directory),
        "generated_utc": datetime.fromtimestamp(now, timezone.utc).isoformat(
            timespec="seconds"
        ),
        "generated_unix": now,
        "spec": copy.deepcopy(
            {key: value for key, value in spec.items() if key != "episodes"}
        ),
        "counts": counts,
        "complete": counts["valid"] == counts["planned"],
        "finished": counts["pending"] + counts["running"] + counts["retry"] == 0,
    }
    if episodes:
        status["episodes"] = rows
    status.update(cells=cells, levels=levels, total=total, workers=workers)
    status["jobs"] = read_jobs(directory)
    return status
