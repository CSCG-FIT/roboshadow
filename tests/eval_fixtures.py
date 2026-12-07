"""Fabricated evaluation directories, for tests and for tools that read them.

    python3 tests/eval_fixtures.py ROOT [--seeds N] [--live SECONDS]

builds ROOT/policy-demo (an XPolicyLab policy), ROOT/hold-demo (the zero-action
baseline) and ROOT/module-demo (a policy module), which reference each other,
with episodes in every state: pending, running under a live worker, success,
failed by timeout, protective stop, error with and without ``summary.json``,
lost, waiting for a retry, and succeeded on a retry. ``--live`` then keeps the
running episodes moving for that many seconds (heartbeats, progress, previews).
An external monitoring tool has something to show from such a ROOT without a
simulator, a GPU or the image. Liveness is the age of the heartbeat files: two
minutes after the script has ended, the running episodes read as lost. Keep it
running with ``--live``, or read the tree at a fixed time (``eval_status(...,
now=fixture.now)``).

Everything here is invented: no simulator ran, the numbers mean nothing. The
files follow the layout and schemas of a real evaluation (the batch evaluation
contract; ``summary.json`` and ``provenance.json`` as the episode commands
write them) but are written with the standard library alone and without
``scripts.eval``, so tests of that code do not read back their own writer.
Episode directories hold ``provenance.json``, ``summary.json``, ``progress.json``,
``progress.jsonl`` and ``preview/``; the heavy files of a real episode
(``scene.json``, ``trace.jsonl``, ``trajectory.json``, ``actions.npz``) are not
fabricated.

In tests::

    fixture = EvalFixture(tmp_path / "eval", tasks=("P1", "P3"), levels=(1,), seeds=3)
    fixture.success("P1-L1-s1000-v1", time_s=20.0)
    fixture.failed("P1-L1-s1001-v0", P=0.5, Q=0.2, contact=1)
    fixture.lost("P1-L1-s1002-v1")

``populate(fixture)`` puts one episode into every state.
"""

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "sim_exam.eval.v1"
PROGRESS_SCHEMA = "sim_exam.progress.v1"
QUALITY_WEIGHT = 0.5
LIVE_WORKER = "22401-node09-31337"
DEAD_WORKER = "22377-node05-9120"
POLICY_MODULE = "examples.hold_policy"
WALL_CLOCK = {
    "latency": "wall",
    "fixed_latency_s": None,
    "replan_after": None,
    "align": "start",
    "inference": "local",
    "token_rate": None,
    "call_overhead_s": None,
}
# Actions per request of the fixture's served policy (a chunk).
CHUNK = 10
# (timeout_s, bonus_s, time_mode) of some real task levels; others get the default.
LIMITS = {
    ("P1", 1): (120.0, 60.0, "static"),
    ("P1", 2): (240.0, 120.0, "static"),
    ("P1", 3): (480.0, 240.0, "static"),
    ("P3", 1): (60.0, 30.0, "static"),
    ("P3", 2): (150.0, 75.0, "static"),
    ("P3", 3): (240.0, 120.0, "static"),
    ("D1", 1): (90.0, 30.0, "dynamic"),
    ("D1", 2): (90.0, 45.0, "dynamic"),
    ("D1", 3): (120.0, 60.0, "dynamic"),
    ("D2", 1): (55.0, 27.5, "dynamic"),
    ("D2", 2): (50.0, 25.0, "dynamic"),
    ("D2", 3): (45.0, 22.5, "dynamic"),
}
DEFAULT_LIMITS = (60.0, 30.0, "static")
INSTRUCTIONS = {
    "P1": "Build the house shown on the picture card lying flat on the table.",
    "P3": "Build the structure shown on the printed card on the grey baseplate.",
    "D1": "Pour the water from the flask into the target cup up to the line.",
    "D2": "Take the gold goblet off the moving tray cart and set it on the pad.",
}


def iso(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat(timespec="seconds")


def write_json(path, value):
    """Replace ``path`` atomically, as every real writer of these files does."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".{}.{}".format(path.name, os.getpid()))
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(str(temporary), str(path))


def episode_id(task, level, seed, variant):
    return "{}-L{}-s{}-v{}".format(task, level, seed, variant)


def score(P, Q):
    """The benchmark's Score (docs/evaluation.md), quality weight 0.5, all in time."""
    return 100 * P * ((1 - QUALITY_WEIGHT) + QUALITY_WEIGHT * Q)


def make_spec(
    name,
    kind="xpolicylab",
    *,
    tasks=("P1", "P3"),
    levels=(1, 2),
    seeds=3,
    first_seed=1000,
    max_attempts=2,
    references=None,
    policy_id=None,
    description="",
    created=None,
    skipped=(),
):
    """An ``eval.json`` (``sim_exam.eval.v1``) for a policy kind and a task grid."""
    created = time.time() if created is None else created
    policy = {
        "kind": kind,
        "id": policy_id,
        "name": None,
        "action_type": None,
        "frequency": None,
        "camera_size": None,
        "preview_period_s": None,
        "depth_calibration": None,
        "timeout_scale": None,
        "start_pose": None,
        "checkpoint": None,
        "server": None,
        "clock": None,
    }
    if kind == "xpolicylab":
        policy.update(
            id=policy_id or "ACT@untrained-fixture",
            name="ACT",
            action_type="joint",
            frequency=25,
            camera_size="640x360",
            preview_period_s=2.0,
            depth_calibration=False,
            timeout_scale=1,
            start_pose="scene",
            checkpoint="untrained-fixture (fabricated, not a real checkpoint)",
            server={
                "command": "bash {code}/xpolicylab/scripts/serve_policy.sh ACT {port}",
                "ready_timeout_s": 900,
                "gpu": "shared",
            },
            clock=dict(WALL_CLOCK),
        )
    elif kind == "policy":
        policy.update(id=policy_id or "hold-module", name=POLICY_MODULE)
    elif kind == "hold":
        policy.update(id=policy_id or "hold", frequency=10)
    else:
        raise ValueError("kind must be xpolicylab, policy or hold")
    episodes = []
    for task in tasks:
        for level in levels:
            timeout_s, bonus_s, time_mode = LIMITS.get((task, level), DEFAULT_LIMITS)
            for seed in range(first_seed, first_seed + seeds):
                variant = (seed * 7 + level) % 2
                episodes.append(
                    {
                        "id": episode_id(task, level, seed, variant),
                        "task": task,
                        "level": level,
                        "seed": seed,
                        "variant": variant,
                        "timeout_s": timeout_s,
                        "bonus_s": bonus_s,
                        "time_mode": time_mode,
                        "goal_count": 2,
                    }
                )
    code = "/home/fixture/roboshadow"
    return {
        "schema": SCHEMA,
        "name": name,
        "created_utc": iso(created),
        "description": description,
        "policy": policy,
        "split": "test",
        "seeds": {"first": first_seed, "count": seeds},
        "max_attempts": max_attempts,
        "wall_limit": {"base_s": 900, "per_sim_s": 40},
        "runtime": {
            "sif": None,
            "python": "/opt/roboshadow/.venv/bin/python",
            "code": code,
            "code_commit": hashlib.sha1(name.encode()).hexdigest(),
            "code_dirty": False,
            "frozen": False,
            "xpolicylab": code + "/xpolicylab/XPolicyLab"
            if kind == "xpolicylab"
            else None,
            "renderer": code + "/third_party/solver/Renderer_offline",
            "client_pythonpath": code + "/data/xpl-site",
        },
        "references": dict(references or {}),
        "episodes": episodes,
        "skipped": list(skipped),
    }


# -- a tiny JPEG writer ---------------------------------------------------------------
# Previews must be real JPEG files, and Pillow is not available where this runs.
# An image made of flat 8x8 blocks has only DC coefficients, which keeps a
# baseline encoder to a few lines.

_DC_BITS = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
_DC_VALUES = list(range(12))
_AC_BITS = [0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
_AC_VALUES = [0x00, 0xF0]


def _huffman(bits, values):
    codes, code, index = {}, 0, 0
    for length in range(1, 17):
        for _ in range(bits[length - 1]):
            codes[values[index]] = (code, length)
            code += 1
            index += 1
        code <<= 1
    return codes


def jpeg(blocks):
    """A baseline JPEG from rows of 8x8 blocks, each one ``(red, green, blue)``."""
    rows, columns = len(blocks), len(blocks[0])
    dc, ac = _huffman(_DC_BITS, _DC_VALUES), _huffman(_AC_BITS, _AC_VALUES)
    head = b"\xff\xd8"
    head += b"\xff\xe0" + struct.pack(">H5sBBBHHBB", 16, b"JFIF\0", 1, 1, 0, 1, 1, 0, 0)
    head += b"\xff\xdb" + struct.pack(">HB", 67, 0) + bytes([1] * 64)
    head += b"\xff\xc0" + struct.pack(">HBHHB", 17, 8, rows * 8, columns * 8, 3)
    head += bytes([1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0])
    for table, bits, values in (
        (0x00, _DC_BITS, _DC_VALUES),
        (0x10, _AC_BITS, _AC_VALUES),
    ):
        head += b"\xff\xc4" + struct.pack(">HB", 19 + len(values), table)
        head += bytes(bits) + bytes(values)
    head += (
        b"\xff\xda" + struct.pack(">HB", 12, 3) + bytes([1, 0, 2, 0, 3, 0, 0, 63, 0])
    )
    accumulator, width, previous = 0, 0, [0, 0, 0]
    for row in blocks:
        for red, green, blue in row:
            components = (
                0.299 * red + 0.587 * green + 0.114 * blue,
                128 - 0.168736 * red - 0.331264 * green + 0.5 * blue,
                128 + 0.5 * red - 0.418688 * green - 0.081312 * blue,
            )
            for index, value in enumerate(components):
                # The DC term of a flat block is eight times its shifted level.
                level = int(round(8 * (min(255.0, max(0.0, value)) - 128)))
                difference = level - previous[index]
                previous[index] = level
                size = abs(difference).bit_length()
                code, length = dc[size]
                accumulator = (accumulator << length) | code
                width += length
                if size:
                    if difference < 0:
                        difference += (1 << size) - 1
                    accumulator = (accumulator << size) | difference
                    width += size
                code, length = ac[0x00]
                accumulator = (accumulator << length) | code
                width += length
    padding = -width % 8
    accumulator = (accumulator << padding) | ((1 << padding) - 1)
    data = accumulator.to_bytes((width + padding) // 8, "big")
    return head + data.replace(b"\xff", b"\xff\x00") + b"\xff\xd9"


def mosaic(fraction, salt=0):
    """A stand-in for the top | left | right mosaic (768 x 144) at ``fraction`` of an episode."""
    panels = ((70, 90, 120), (120, 92, 70), (72, 112, 86))
    rows = []
    for y in range(18):
        row = []
        for x in range(96):
            panel, local = divmod(x, 32)
            red, green, blue = panels[panel]
            if y >= 11:  # the table
                red, green, blue = 205 - 4 * panel, 178, 128
            marker = 4 + int(round(fraction * 22)) + (salt + panel) % 3
            if 7 <= y <= 9 and marker <= local <= marker + 2:  # the moving object
                red, green, blue = 215, 60 + 60 * panel, 45
            if y == 17:  # elapsed share of the time limit
                red, green, blue = (
                    (240, 240, 240) if x < fraction * 96 else (40, 40, 40)
                )
            if local == 0 and panel:
                red, green, blue = 15, 15, 15
            row.append((red, green, blue))
        rows.append(row)
    return jpeg(rows)


# -- one evaluation directory ----------------------------------------------------------


class EvalFixture:
    """Writes one evaluation directory piece by piece.

    The constructor creates the directory and its ``eval.json`` (pass ``spec``,
    or the keyword arguments of ``make_spec``). Each state method fabricates one
    attempt of one planned episode and returns its episode directory. ``now``
    is the Unix time the fabricated history ends at.
    """

    def __init__(self, directory, spec=None, *, now=None, **options):
        self.directory = Path(directory)
        self.now = time.time() if now is None else now
        if spec is None:
            options.setdefault("created", self.now - 7200)
            spec = make_spec(self.directory.name, **options)
        self.spec = spec
        self.kind = spec["policy"]["kind"]
        self.rows = {row["id"]: row for row in spec["episodes"]}
        self.directory.mkdir(parents=True)
        write_json(self.directory / "eval.json", spec)
        self._slots = {}
        self._dead = {DEAD_WORKER}
        self._jobs = set()

    # paths

    def claim_dir(self, episode, attempt=1):
        return self.directory / "claims" / episode / "a{}".format(attempt)

    def episode_dir(self, episode, attempt=1):
        return self.directory / "episodes" / episode / "a{}".format(attempt)

    def log_path(self, episode, attempt=1):
        return self.directory / "logs" / "{}.a{}.log".format(episode, attempt)

    def ids(self, task=None, level=None):
        return [
            row["id"]
            for row in self.spec["episodes"]
            if task in (None, row["task"]) and level in (None, row["level"])
        ]

    # workers

    def job(self, job, *, partition="gpu", age_s=5460.0, started=True):
        """A submitted worker job: its ``slurm/jobs.jsonl`` row and sbatch output.

        ``started=False`` leaves a job that is still queued: no output, no worker.
        """
        if job in self._jobs:
            return
        self._jobs.add(job)
        folder = self.directory / "slurm"
        folder.mkdir(exist_ok=True)
        row = {
            "job": job,
            "partition": partition,
            "submitted_utc": iso(self.now - age_s),
        }
        with (folder / "jobs.jsonl").open("a", encoding="utf-8") as rows:
            rows.write(json.dumps(row, separators=(",", ":")) + "\n")
        if started:
            name = "eval-{}-{}.out".format(self.spec["name"], job)
            (folder / name).write_text(
                "worker job {} started\n".format(job), encoding="utf-8"
            )

    def worker(self, worker=LIVE_WORKER, *, alive=True, state="running", age_s=None):
        """Write (or refresh) a worker's heartbeat; a dead one is an hour stale."""
        job, pid = worker.split("-")[0], int(worker.split("-")[-1])
        host = "-".join(worker.split("-")[1:-1])
        age_s = (5.0 if alive else 3600.0) if age_s is None else age_s
        if job != "local":
            self.job(job)
        slots = [
            {
                "slot": slot,
                "port": 31234 + slot,
                "server": "ready" if self.kind == "xpolicylab" else "none",
                "server_pid": 4242 + slot if self.kind == "xpolicylab" else None,
                "episode": current[0] if current else None,
                "attempt": current[1] if current else None,
                "episodes_done": done,
            }
            for slot, (current, done) in sorted(self._slots.get(worker, {}).items())
        ] or [
            {
                "slot": 0,
                "port": 31234,
                "server": "ready" if self.kind == "xpolicylab" else "none",
                "server_pid": 4242 if self.kind == "xpolicylab" else None,
                "episode": None,
                "attempt": None,
                "episodes_done": 0,
            }
        ]
        folder = self.directory / "workers" / worker
        path = folder / "heartbeat.json"
        write_json(
            path,
            {
                "worker": worker,
                "job": job,
                "host": host,
                "pid": pid,
                "gpu": "0",
                "partition": "gpu",
                "started_utc": iso(self.now - 5400),
                "updated_utc": iso(self.now - age_s),
                "state": state,
                "left_s": 9000 if alive else 0,
                "slots": slots,
            },
        )
        os.utime(str(path), (self.now - age_s, self.now - age_s))
        (folder / "worker.log").write_text(
            "worker {} started on {}\n".format(worker, host), encoding="utf-8"
        )
        if self.kind == "xpolicylab":
            for slot in slots:
                (folder / "server-{}.log".format(slot["slot"])).write_text(
                    "policy server listening on port {}\n".format(slot["port"]),
                    encoding="utf-8",
                )
        return worker

    def _claim(self, episode, attempt, worker, slot, age_s, *, current=False):
        if episode not in self.rows:
            raise KeyError(episode)
        slots = self._slots.setdefault(worker, {})
        running, done = slots.get(slot, (None, 0))
        slots[slot] = ((episode, attempt), done) if current else (running, done + 1)
        self.worker(worker, alive=worker not in self._dead)
        folder = self.claim_dir(episode, attempt)
        if folder.is_dir():  # claimed already, e.g. by the code under test
            return folder
        folder.mkdir(parents=True)
        write_json(
            folder / "claim.json",
            {
                "episode": episode,
                "attempt": attempt,
                "worker": worker,
                "job": worker.split("-")[0],
                "host": "-".join(worker.split("-")[1:-1]),
                "slot": slot,
                "gpu": "0",
                "port": 31234 + slot if self.kind == "xpolicylab" else None,
                "claimed_utc": iso(self.now - age_s),
            },
        )
        return folder

    def _age(self, path, age_s):
        os.utime(str(path), (self.now - age_s, self.now - age_s))

    def _result(self, episode, attempt, *, exit_code, wall_time_s, reason, age_s):
        path = self.claim_dir(episode, attempt) / "result.json"
        write_json(
            path,
            {
                "exit_code": exit_code,
                "wall_time_s": wall_time_s,
                "finished_utc": iso(self.now - age_s),
                "reason": reason,
            },
        )
        self._age(path, age_s)

    # episode files

    def _policy_id(self):
        policy = self.spec["policy"]
        if self.kind == "xpolicylab":
            return "xpolicylab:" + policy["name"]
        # ``run`` names the episode after the policy module.
        return policy["name"] if self.kind == "policy" else "hold"

    def _frequency(self):
        return self.spec["policy"]["frequency"] or 10

    def _preview_period(self):
        """Simulated seconds between previews: ``run`` keeps its default of 2 s."""
        if self.kind == "policy":
            return 2.0
        return self.spec["policy"]["preview_period_s"]

    def _provenance(self, episode, attempt, started):
        row = self.rows[episode]
        command = {"xpolicylab": "xpolicylab", "policy": "run", "hold": "hold"}[
            self.kind
        ]
        arguments = [
            row["task"],
            "--level",
            str(row["level"]),
            "--seed",
            str(row["seed"]),
        ]
        arguments += ["--variant", str(row["variant"]), "--split", self.spec["split"]]
        arguments += ["--device", "cuda:0"]
        arguments += ["--output", str(self.episode_dir(episode, attempt))]
        if self.kind == "policy":
            name = self.spec["policy"]["name"]
            arguments += ["--policy", name]
            policy = {
                "module": name,
                "action_hz": self._frequency(),
                "action_mode": "joint",
            }
        elif self.kind == "hold":
            policy = {
                "module": "sim_exam.episodes.hold",
                "action_hz": self._frequency(),
            }
            arguments += ["--frequency", str(self._frequency())]
        elif self.kind == "xpolicylab":
            name = self.spec["policy"]["name"]
            arguments += ["--policy-name", name, "--url", "ws://127.0.0.1:31234"]
            arguments += ["--action-type", self.spec["policy"]["action_type"]]
            arguments += ["--frequency", str(self._frequency())]
            arguments += ["--latency", "wall", "--inference", "local"]
            policy = {
                "module": "XPolicyLab.policy." + name,
                "xpolicylab": {"commit": "f6e309e8ece2" + "0" * 28, "dirty": False},
                "server": "ws://127.0.0.1:31234",
                "action_type": self.spec["policy"]["action_type"],
                "action_hz": self._frequency(),
                "clock": dict(WALL_CLOCK),
                "additional_info": "",
            }
        write_json(
            self.episode_dir(episode, attempt) / "provenance.json",
            {
                "schema": "sim_exam.provenance.v1",
                "kind": command,
                "created_utc": iso(started),
                "command": ["python", "-m", "sim_exam", command] + arguments,
                "scene": {
                    "task": row["task"],
                    "level": row["level"],
                    "seed": row["seed"],
                    "variant": row["variant"],
                    "split": self.spec["split"],
                },
                "policy": policy,
                "code": {
                    "commit": self.spec["runtime"]["code_commit"],
                    "dirty": self.spec["runtime"]["code_dirty"],
                },
                "solver": {"commit": "3aa5a287dbe9" + "0" * 28, "dirty": False},
                "assets": {
                    "release": "2026.10.10",
                    "root": "/data/roboshadow/assets/releases/2026.10.10",
                },
                "device": "cuda:0",
                "solver_override": None,
                "versions": {
                    "python": "3.12.14",
                    "newton": "1.4.0",
                    "warp": "1.16.0",
                    "mujoco": "3.10.0",
                    "mujoco_warp": "3.10.0.2",
                    "numpy": "2.5.3",
                    "scipy": "1.18.1",
                },
            },
        )

    def _report(
        self, episode, *, P, Q, termination, time_s, contact, drop, retry, stops, press
    ):
        row = self.rows[episode]
        success = termination == "success"
        weights = (0.3, 0.7) if P in (0.0, 1.0) else (P, 1.0 - P)
        achieved = (P > 0.0, P >= 1.0)
        checkpoints = [
            {
                "id": name,
                "weight": weight,
                "predicate": predicate,
                "args": arguments,
                "stage": "task",
                "requires": requires,
                "strict_order": False,
                "terminal_only": False,
                "achieved_at": round(time_s * share, 3) if done else None,
                "failed": False,
            }
            for name, weight, predicate, arguments, requires, done, share in (
                ("grasp", weights[0], "held", {"body": "cube"}, [], achieved[0], 0.4),
                (
                    "placed",
                    weights[1],
                    "at",
                    {"target": 0},
                    ["grasp"],
                    achieved[1],
                    1.0,
                ),
            )
        ]
        incidents = (
            [
                {
                    "id": index,
                    "kind": "contact",
                    "pair": ["left/link5", "table"],
                    "time": round(time_s * (index + 1) / (contact + 2), 3),
                    "force": 12.5,
                    "duration": 0.5,
                }
                for index in range(contact)
            ]
            + [
                {
                    "id": contact + index,
                    "kind": "protective_stop",
                    "pair": ["right/link5", "table"],
                    "time": time_s,
                    "force": 63.0,
                    "duration": 0.005,
                }
                for index in range(stops)
            ]
            + [
                {
                    "id": contact + stops + index,
                    "kind": "press",
                    "pair": ["right/link7", "cube"],
                    "time": round(time_s * (index + 1) / (press + 2), 3),
                    "force": 71.0,
                    "duration": 0.0,
                }
                for index in range(press)
            ]
        )
        return {
            "task": row["task"],
            "level": row["level"],
            "seed": row["seed"],
            "variant": row["variant"],
            "policy_id": self._policy_id(),
            "scene_hash": hashlib.sha256(episode.encode()).hexdigest(),
            "P": P,
            "Q": Q,
            "SR": int(success),
            "standard_s": row["timeout_s"] / 2,
            "penalty": 0.0,
            "Score": score(P, Q),
            "counts": {
                "contact": contact,
                "protective_stop": stops,
                "press": press,
                "drop": drop,
                "retry": retry,
            },
            "contact_incidents": incidents,
            "drop_events": [
                {"body": "cube-{}".format(index), "time": round(time_s / 2, 3)}
                for index in range(drop)
            ],
            "extra_metrics": {},
            "stage_scores": {"task": P},
            "checkpoints": checkpoints,
            "finished": termination is not None,
            "termination_reason": termination,
        }

    def _summary(self, episode, attempt, report, *, time_s, wall_time_s, error, wall):
        status = "success" if report["SR"] and error is None else "failed"
        actions = int(round(time_s * self._frequency()))
        summary = {
            "status": status,
            "error": error,
            "backend": {
                "scene_hash": report["scene_hash"],
                "adapter": "solver.runtime.RigidSimulation",
                "solver": "mujoco",
                "newton_version": "1.4.0",
                "warp_version": "1.16.0",
                "device": "cuda:0",
                "substep_ms": 1.0,
                "robot_count": 2,
                "mechanisms": [],
            },
            "report": report,
            "events": [],
        }
        clock, waits = None, 0
        if self.kind == "xpolicylab":
            median, p90 = wall
            requests = -(-actions // CHUNK)
            # The robot waited a step for every request after the first.
            waits = max(0, requests - 1)
            clock = {
                **WALL_CLOCK,
                "inferences": requests,
                "first_latency_s": 7.5 if requests else None,
                "latency_s": {
                    "median": median if requests > 1 else None,
                    "p90": p90 if requests > 1 else None,
                    "max": 3 * p90 if requests > 1 else None,
                },
                "obs_latency_s": {"median": 0.004, "p90": 0.006, "max": 0.02},
                "charged_s": waits / self._frequency(),
                "wait_steps": waits,
                "wait_s": waits / self._frequency(),
                "busy_boundaries": waits,
                "overlapped_steps": 0,
                "unexecuted_actions": 0,
                "gpu": "NVIDIA GeForce RTX 4090",
            }
        summary.update(
            action_mode="joint",
            action_hz=self._frequency(),
            action_count=actions,
            wait_steps=waits,
            clock=clock,
        )
        summary.update(simulation_time_s=time_s, wall_time_s=wall_time_s)
        write_json(self.episode_dir(episode, attempt) / "summary.json", summary)

    def _monitor(
        self,
        episode,
        attempt,
        *,
        P,
        Q,
        time_s,
        termination,
        started,
        counts,
        wall,
        previews,
    ):
        """``progress.json``, ``progress.jsonl`` and ``preview/`` up to ``time_s``."""
        row = self.rows[episode]
        served = self.kind == "xpolicylab"
        folder = self.episode_dir(episode, attempt)
        folder.mkdir(parents=True, exist_ok=True)
        frequency = self._frequency()
        actions = int(round(time_s * frequency))
        reach = max(1, int(actions * 0.6))
        lines = []
        for index in range(1, actions + 1):
            done = index >= reach
            progress, quality = (P, Q) if done else (0.0, 0.0)
            lines.append(
                json.dumps(
                    {
                        "t": round(index / frequency, 6),
                        "P": progress,
                        "Q": quality,
                        "S": round(score(progress, quality), 6),
                        "wait": served and index % CHUNK == 1,
                    },
                    separators=(",", ":"),
                )
            )
        (folder / "progress.jsonl").write_text(
            "".join(line + "\n" for line in lines), encoding="utf-8"
        )
        shown = 0
        period = self._preview_period()
        if previews and period:
            (folder / "preview").mkdir(exist_ok=True)
            frames = int(time_s // period) + 1
            stride = max(1, math.ceil(frames / 12))
            index_lines = []
            for frame in range(0, frames, stride):
                at = frame * period
                step = int(round(at * frequency))
                name = "{:06d}.jpg".format(step)
                (folder / "preview" / name).write_bytes(
                    mosaic(at / row["timeout_s"], salt=row["seed"])
                )
                index_lines.append(
                    json.dumps(
                        {"file": name, "t": round(at, 6), "step": step},
                        separators=(",", ":"),
                    )
                )
                shown += 1
            (folder / "preview" / "index.jsonl").write_text(
                "".join(line + "\n" for line in index_lines), encoding="utf-8"
            )
        elapsed = 6.0 * time_s
        write_json(
            folder / "progress.json",
            {
                "schema": PROGRESS_SCHEMA,
                "task": row["task"],
                "level": row["level"],
                "seed": row["seed"],
                "variant": row["variant"],
                "policy_id": self._policy_id(),
                "instruction": INSTRUCTIONS.get(row["task"], "Complete the task."),
                "time_s": time_s,
                "timeout_s": row["timeout_s"],
                "action_count": actions,
                "action_hz": frequency,
                "P": P,
                "Q": Q,
                "Score": score(P, Q),
                "counts": counts,
                "finished": termination is not None,
                "termination_reason": termination,
                "started_utc": iso(started),
                "updated_utc": iso(min(self.now, started + elapsed)),
                "wall_s": elapsed,
                "inference_count": -(-actions // CHUNK) if served else 0,
                "latency_median_s": wall[0] if served and actions > CHUNK else None,
                "wait_steps": max(0, -(-actions // CHUNK) - 1) if served else 0,
                "preview_count": shown,
            },
        )

    def _log(self, episode, attempt, text):
        path = self.log_path(episode, attempt)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    # states

    def finished(
        self,
        episode,
        attempt=1,
        *,
        P,
        Q,
        termination,
        time_s=None,
        contact=0,
        press=0,
        drop=0,
        retry=0,
        error=None,
        wall_time_s=None,
        wall=(0.021, 0.034),
        worker=LIVE_WORKER,
        slot=0,
        age_s=1800.0,
        previews=True,
        result=True,
    ):
        """An attempt whose process wrote ``summary.json`` and exited."""
        row = self.rows[episode]
        time_s = row["timeout_s"] if time_s is None else time_s
        wall_time_s = 30.0 + 6.0 * time_s if wall_time_s is None else wall_time_s
        stops = 1 if termination == "protective_stop" else 0
        started = self.now - age_s - wall_time_s
        claim = self._claim(episode, attempt, worker, slot, age_s + wall_time_s)
        self._provenance(episode, attempt, started)
        report = self._report(
            episode,
            P=P,
            Q=Q,
            termination=termination,
            time_s=time_s,
            contact=contact,
            drop=drop,
            retry=retry,
            stops=stops,
            press=press,
        )
        self._monitor(
            episode,
            attempt,
            P=P,
            Q=Q,
            time_s=time_s,
            termination=termination,
            started=started,
            counts=report["counts"],
            wall=wall,
            previews=previews,
        )
        self._summary(
            episode,
            attempt,
            report,
            time_s=time_s,
            wall_time_s=wall_time_s,
            error=error,
            wall=wall,
        )
        ok = report["SR"] == 1 and error is None
        self._log(
            episode,
            attempt,
            json.dumps(
                {
                    "status": "success" if ok else "failed",
                    "error": error,
                    "termination_reason": termination,
                }
            )
            + "\n",
        )
        if result:
            self._result(
                episode,
                attempt,
                exit_code=0 if ok else 1,
                wall_time_s=wall_time_s + 8.0,
                reason=None,
                age_s=age_s,
            )
        self._age(claim, age_s)
        return self.episode_dir(episode, attempt)

    def success(self, episode, attempt=1, *, time_s=20.0, **options):
        options.setdefault("P", 1.0)
        options.setdefault("Q", 1.0)
        return self.finished(
            episode, attempt, termination="success", time_s=time_s, **options
        )

    def failed(self, episode, attempt=1, *, P=0.0, Q=0.0, **options):
        """Ran to the time limit without succeeding."""
        return self.finished(
            episode, attempt, P=P, Q=Q, termination="timeout", **options
        )

    def protective_stop(
        self, episode, attempt=1, *, P=0.3, Q=0.0, time_s=12.4, **options
    ):
        return self.finished(
            episode,
            attempt,
            P=P,
            Q=Q,
            termination="protective_stop",
            time_s=time_s,
            **options,
        )

    def error(
        self,
        episode,
        attempt=1,
        *,
        message=None,
        P=0.3,
        Q=0.0,
        time_s=9.6,
        **options,
    ):
        """The episode command failed but still saved a partial ``summary.json``."""
        if message is None:
            message = {
                "xpolicylab": "ValueError: The policy returned no actions "
                "(at 9.600 s of simulated time)",
                "policy": "ValueError: The policy returned a command of shape (7,), "
                "expected (14,)",
                "hold": "RuntimeError: Warp CUDA error 2: out of memory",
            }[self.kind]
        return self.finished(
            episode,
            attempt,
            P=P,
            Q=Q,
            termination=None,
            time_s=time_s,
            error=message,
            **options,
        )

    def crashed(
        self,
        episode,
        attempt=1,
        *,
        reason=None,
        exit_code=1,
        progress=True,
        worker=LIVE_WORKER,
        slot=0,
        age_s=1500.0,
        wall_time_s=40.0,
    ):
        """The process ended without ``summary.json`` (``reason``: see result.json)."""
        started = self.now - age_s - wall_time_s
        claim = self._claim(episode, attempt, worker, slot, age_s + wall_time_s)
        if progress:
            self._provenance(episode, attempt, started)
            self._monitor(
                episode,
                attempt,
                P=0.0,
                Q=0.0,
                time_s=4.0,
                termination=None,
                started=started,
                counts={
                    "contact": 0,
                    "protective_stop": 0,
                    "press": 0,
                    "drop": 0,
                    "retry": 0,
                },
                wall=(0.021, 0.034),
                previews=True,
            )
        self._log(
            episode,
            attempt,
            "Traceback (most recent call last):\n"
            '  File "sim_exam/core/physics.py", line 1, in <module>\n'
            "RuntimeError: Warp CUDA error: out of memory\n"
            if reason is None
            else "killed: {}\n".format(reason),
        )
        self._result(
            episode,
            attempt,
            exit_code=exit_code,
            wall_time_s=wall_time_s,
            reason=reason,
            age_s=age_s,
        )
        self._age(claim, age_s)
        return self.episode_dir(episode, attempt)

    def lost(self, episode, attempt=1, *, progress=True, worker=DEAD_WORKER, slot=0):
        """Claimed by a worker that died: no result, no summary, a stale heartbeat."""
        age_s = 3700.0
        self._dead.add(worker)
        claim = self._claim(episode, attempt, worker, slot, age_s, current=True)
        if progress:
            self._provenance(episode, attempt, self.now - age_s)
            self._monitor(
                episode,
                attempt,
                P=0.0,
                Q=0.0,
                time_s=6.0,
                termination=None,
                started=self.now - age_s,
                counts={
                    "contact": 0,
                    "protective_stop": 0,
                    "press": 0,
                    "drop": 0,
                    "retry": 0,
                },
                wall=(0.021, 0.034),
                previews=True,
            )
        self._log(episode, attempt, "episode started\n")
        self._age(claim, age_s)
        return self.episode_dir(episode, attempt)

    def running(
        self,
        episode,
        attempt=1,
        *,
        fraction=0.4,
        P=0.3,
        Q=0.0,
        worker=LIVE_WORKER,
        slot=0,
        previews=True,
    ):
        """In flight under a live worker: heartbeat, progress and previews, no result."""
        row = self.rows[episode]
        time_s = round(fraction * row["timeout_s"], 2)
        age_s = 90.0 + 6.0 * time_s
        claim = self._claim(episode, attempt, worker, slot, age_s, current=True)
        self._provenance(episode, attempt, self.now - age_s)
        self._monitor(
            episode,
            attempt,
            P=P,
            Q=Q,
            time_s=time_s,
            termination=None,
            started=self.now - age_s + 60.0,
            counts={
                "contact": 0,
                "protective_stop": 0,
                "press": 0,
                "drop": 0,
                "retry": 0,
            },
            wall=(0.021, 0.034),
            previews=previews,
        )
        self._log(episode, attempt, "episode started\n")
        self._age(claim, age_s)
        return self.episode_dir(episode, attempt)

    def advance(self, seconds=2.0):
        """Move every running episode on: fresh heartbeats, more progress and previews."""
        self.now = time.time()
        for worker, slots in self._slots.items():
            if worker in self._dead:
                continue
            self.worker(worker, alive=True, age_s=0.0)
            for current, _ in slots.values():
                if current is None:
                    continue
                episode, attempt = current
                folder = self.episode_dir(episode, attempt)
                path = folder / "progress.json"
                if not path.exists():
                    continue
                progress = json.loads(path.read_text(encoding="utf-8"))
                if progress["finished"]:
                    continue
                frequency = progress["action_hz"]
                before = progress["time_s"]
                after = min(progress["timeout_s"], before + seconds)
                first = progress["action_count"] + 1
                progress.update(
                    time_s=after,
                    action_count=int(round(after * frequency)),
                    updated_utc=iso(self.now),
                    wall_s=progress["wall_s"] + 6.0 * (after - before),
                )
                with (folder / "progress.jsonl").open("a", encoding="utf-8") as rows:
                    for index in range(first, progress["action_count"] + 1):
                        row = {
                            "t": round(index / frequency, 6),
                            "P": progress["P"],
                            "Q": progress["Q"],
                            "S": round(progress["Score"], 6),
                            "wait": False,
                        }
                        rows.write(json.dumps(row, separators=(",", ":")) + "\n")
                period = self._preview_period()
                if period and (folder / "preview").is_dir():
                    for frame in range(
                        int(before // period) + 1, int(after // period) + 1
                    ):
                        step = int(round(frame * period * frequency))
                        name = "{:06d}.jpg".format(step)
                        (folder / "preview" / name).write_bytes(
                            mosaic(
                                frame * period / progress["timeout_s"], progress["seed"]
                            )
                        )
                        with (folder / "preview" / "index.jsonl").open(
                            "a", encoding="utf-8"
                        ) as index:
                            line = {"file": name, "t": frame * period, "step": step}
                            index.write(json.dumps(line, separators=(",", ":")) + "\n")
                        progress["preview_count"] += 1
                write_json(path, progress)


def populate(fixture, *, good=False):
    """Put the planned episodes of ``fixture`` into every state; returns ``{state: id}``.

    The states go to the first episodes of the first two task-levels (ten of
    them, so two task-levels of five seeds show them all). The task-levels in
    between hold finished episodes and one more running one; the last
    task-level stays pending. ``good`` makes the finished episodes mostly
    successful, otherwise mostly failed.
    """
    cells = []
    for row in fixture.spec["episodes"]:
        key = (row["task"], row["level"])
        if key not in cells:
            cells.append(key)
    wall = dict(reason="wall_limit", exit_code=-9)
    plan = [
        ("success", lambda e: fixture.success(e, time_s=18.5)),
        ("failed", lambda e: fixture.failed(e, P=0.3, Q=0.0, contact=1)),
        ("protective_stop", lambda e: fixture.protective_stop(e)),
        ("running", lambda e: fixture.running(e, slot=0)),
        ("retry_lost", lambda e: fixture.lost(e)),
        ("pending", lambda e: None),
        ("error", lambda e: (fixture.crashed(e), fixture.error(e, 2, slot=1))),
        (
            "retried",
            lambda e: (fixture.lost(e, slot=1), fixture.success(e, 2, time_s=41.0)),
        ),
        (
            "error_wall_limit",
            lambda e: (fixture.crashed(e, **wall), fixture.crashed(e, 2, **wall)),
        ),
        ("retry_error", lambda e: fixture.error(e)),
    ]
    staged = fixture.ids(*cells[0]) + (fixture.ids(*cells[1]) if len(cells) > 1 else [])
    states = {}
    for episode, (state, make) in zip(staged, plan):
        make(episode)
        states[state] = episode
    used = set(staged[: len(plan)])
    last = cells[-1] if len(cells) > 2 else None
    for index, cell in enumerate(cells):
        if cell == last:
            continue
        for number, episode in enumerate(fixture.ids(*cell)):
            if episode in used:
                continue
            if "running_second" not in states and index >= 2:
                fixture.running(episode, slot=1, fraction=0.7, P=0.0)
                states["running_second"] = episode
            elif good or (number + index) % 3 == 1:
                fixture.success(episode, time_s=15.0 + 7 * number, slot=number % 2)
            else:
                fixture.failed(
                    episode,
                    P=0.3 * ((number + index) % 2),
                    drop=(number + index) % 2,
                    slot=number % 2,
                )
    return states


def build_root(root, *, seeds=6):
    """Three evaluation directories that reference each other; returns their fixtures."""
    root = Path(root)
    grid = dict(tasks=("P1", "P3", "D1"), levels=(1, 2), seeds=seeds)
    policy = EvalFixture(
        root / "policy-demo",
        kind="xpolicylab",
        references={"hold": "../hold-demo", "module": "../module-demo"},
        description="Fabricated by tests/eval_fixtures.py; an untrained policy, "
        "the numbers mean nothing.",
        skipped=[
            {
                "task": "D1",
                "level": 2,
                "seed": 1003,
                "error": "ValueError: Goal variants must actually differ",
            }
        ],
        **grid,
    )
    populate(policy)
    policy.job("22455", age_s=600.0, started=False)
    hold = EvalFixture(
        root / "hold-demo",
        kind="hold",
        description="Fabricated zero-action baseline.",
        **grid,
    )
    for number, episode in enumerate(hold.ids()):
        hold.failed(episode, drop=1 if number % 7 == 3 else 0, slot=number % 2)
    module = EvalFixture(
        root / "module-demo",
        kind="policy",
        references={"hold": "../hold-demo"},
        description="Fabricated policy module run; the numbers mean nothing.",
        **grid,
    )
    populate(module, good=True)
    return {"policy": policy, "hold": hold, "module": module}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "root", type=Path, help="new directory to hold the three evaluations"
    )
    parser.add_argument("--seeds", type=int, default=6, help="seeds per task-level")
    parser.add_argument(
        "--live",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="afterwards keep the running episodes moving for this long",
    )
    args = parser.parse_args(argv)
    if args.root.exists() and any(args.root.iterdir()):
        parser.error("{} exists and is not empty".format(args.root))
    fixtures = build_root(args.root, seeds=args.seeds)
    print(
        json.dumps(
            {name: str(fixture.directory) for name, fixture in fixtures.items()},
            indent=2,
        )
    )
    deadline = time.time() + args.live
    while time.time() < deadline:
        time.sleep(2.0)
        for fixture in fixtures.values():
            fixture.advance(2.0)


if __name__ == "__main__":
    sys.exit(main())
