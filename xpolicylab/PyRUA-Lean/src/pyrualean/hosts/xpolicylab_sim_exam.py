# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""sim-exam through its own XPolicyLab environment client: the host of ``--robot sim_exam``.

sim-exam's ``python -m sim_exam xpolicylab TASK --policy-name PyRUA_Lean --action-type ee
--depth-calibration ...`` owns the simulator, the scorer and the episode record, and drives
the adapter's ``deploy.py`` (``integrations/xpolicylab/PyRUA_Lean``).  The adapter's
``model.py`` starts one PyRUA-Lean episode per trial on the first observation and hands it
the :class:`.xpolicylab_bridge.Bridge` it serves; :func:`boot` builds the robot's tools over
that bridge.  Nothing here starts sim-exam: a stand-alone ``pyrualean play --robot sim_exam``
has no simulator to talk to, and is refused with the command that runs one.

The observation must carry the top camera's depth and the cameras' calibration (sim-exam's
``--depth-calibration``): the perception reads them, and a client that does not send them is
refused at boot.  When the program finishes, the session in ``deploy.py`` holds the arms on
its last action until sim-exam's scorer ends the episode; the verdict arrives with
``trial_end``.  Plan it with ``--inference remote``: the model thinks behind an API, so
sim-exam runs the steps the answer cannot change while it waits (docs/xpolicylab.md there).
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..prompt import TaskCard
from .robodojo_native import NativeBackend
from .sim_exam_sight import calibration, depth_of
from .sim_exam_tools import CAMERAS, SimExamToolkit, angles
from .xpolicylab_bridge import Bridge, BridgeEnv

ROBOT = "sim_exam"
BOOT_TIMEOUT_S = 600.0
#: How long the program's end waits for sim-exam's verdict: sim-exam holds the arms until the
#: scorer ends the episode, which can be the whole remaining time limit (1200 s simulated at
#: most, simulated faster than real time while nothing renders).
VERDICT_TIMEOUT_S = 3600.0
DEFAULT_MAX_EPISODE_STEPS = 1500


@dataclass(frozen=True)
class Cell:
    """One sim-exam episode as the policy server knows it.

    ``task`` is sim-exam's case label, ``TASK-L<level>`` or ``TASK`` alone for a
    single-setting task such as ``R1`` (``task_name`` in the observation's status),
    ``seed`` an index for the record only: the scene is sim-exam's to choose.
    """

    suite: str
    task: str
    seed: int
    max_episode_steps: int = DEFAULT_MAX_EPISODE_STEPS
    cuda_device: int | None = None

    @property
    def tag(self) -> str:
        return f"{self.task}_s{self.seed}"


def add_cell_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", required=True, help="sim-exam task label, e.g. B3-L1")
    parser.add_argument("--suite", default="piper", help="XPolicyLab env_cfg_type (piper)")
    parser.add_argument("--seed", type=int, default=0, help="index for the record")


def cell_from_args(args: argparse.Namespace) -> Cell:
    return Cell(
        suite=str(getattr(args, "suite", None) or "piper"),
        task=str(args.task),
        seed=int(args.seed),
        cuda_device=getattr(args, "cuda_device", None),
    )


def add_boot_args(parser: argparse.ArgumentParser) -> None:  # noqa: ARG001 - nothing to add
    return None


def boot_options(args: argparse.Namespace) -> dict[str, Any]:  # noqa: ARG001
    return {}


class SimExamBridgeEnv(BridgeEnv):
    """:class:`.xpolicylab_bridge.BridgeEnv` that waits for sim-exam's verdict long enough."""

    def conclude(self) -> None:
        self.bridge.finish()
        self.bridge.verdict(timeout_s=VERDICT_TIMEOUT_S, alive=self.alive)


def lacking(obs: dict[str, Any]) -> list[str]:
    """What robot ``sim_exam`` reads and this observation does not hold."""

    vision = obs.get("vision") or {}
    missing = []
    head = vision.get("cam_head") or {}
    if depth_of(head) is None:
        missing.append("cam_head depth")
    for name in CAMERAS:
        if calibration(vision.get(name) or {}) is None:
            missing.append(f"{name} intrinsic_matrix / extrinsics_matrix")
    return missing


def boot(
    cell: Cell,
    out_dir: Path,
    *,
    rpent_root: str | None = None,  # noqa: ARG001 - the host interface; nothing of RPent's runs
    env_only: bool = False,
    bridge: Bridge | None = None,
    boot_timeout_s: float = BOOT_TIMEOUT_S,
    **_: Any,
) -> tuple[SimExamToolkit, list[Any]]:
    """The robot's tools over ``bridge``, which sim-exam's client is already talking to.

    ``env_only`` leaves SAM3 out (enough to dump a task card).  SAM3 is loaded in this
    process, or, with ``$PYRUALEAN_SAM3_SERVICE`` set, asked of a shared service
    (:mod:`.sam3_remote`): a service that is not up yet is waited for here, before the first
    action, and one that cannot be reached raises.
    """

    if bridge is None:
        raise RuntimeError(
            "robot sim_exam runs under sim-exam's own client: start a policy server with "
            "the adapter (XPolicyLab's setup_policy_server.py, bench_name=sim-exam, "
            "robot=sim_exam, action_type=ee) and run `python -m sim_exam xpolicylab TASK "
            "--policy-name PyRUA_Lean --action-type ee --depth-calibration --port PORT ...` "
            "(sim-exam docs/xpolicylab.md)"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    bridge.first_obs(boot_timeout_s)
    missing = lacking(bridge.get_obs())
    if missing:
        raise RuntimeError(
            f"the observation has no {', '.join(missing)}: robot {ROBOT} reads them; run "
            "sim-exam's client with --depth-calibration"
        )
    sam3 = None
    if not env_only:
        from .sam3_remote import sam3_for

        sam3 = sam3_for(cuda_device=cell.cuda_device)
    toolkit = SimExamToolkit(
        SimExamBridgeEnv(bridge),
        sam3,
        out_dir,
        verdict=lambda: bool((bridge.over or {}).get("success")),
    )
    (out_dir / "host.json").write_text(
        json.dumps({"robot": ROBOT, "task": cell.task, "frequency": toolkit.frequency}) + "\n"
    )
    return toolkit, []


def make_backend(toolkit: SimExamToolkit) -> NativeBackend:
    return NativeBackend(toolkit)  # type: ignore[arg-type] - the same interface


def _fmt(values: Any) -> str:
    return "[" + ", ".join(f"{float(v):.3f}" for v in values) + "]"


def clock_fact(status: dict[str, Any]) -> str | None:
    """How sim-exam's clock (``--latency``) charges the model's thinking, for the card."""

    latency = status.get("latency")
    if latency == "zero":
        return (
            "free: the simulation is paused while you think; only motion calls spend simulated time"
        )
    if latency == "wall":
        return (
            "charged: the wall time from one native action to the next (your thinking, "
            "tool calls, image analysis) is spent as simulated time while both arms hold "
            "their last command; only the wait for the very first action is free. "
            "state().time_s shows the time spent"
        )
    if latency == "tokens":
        return (
            f"charged by what you generate: {float(status.get('call_overhead_s') or 0):g} "
            "simulated seconds per model response plus your output (reasoning included) at "
            f"{float(status.get('token_rate') or 0):g} tokens per second, spent while both arms "
            "hold their last command; how fast the API answers does not count. "
            "state().time_s shows the time spent"
        )
    if latency == "fixed":
        return (
            f"each native action costs {float(status.get('fixed_latency_s') or 0):g} "
            "simulated seconds more, however long you think"
        )
    return None


def dump_card(toolkit: SimExamToolkit, cell: Cell, out_dir: Path) -> TaskCard:
    """Write ``card.json`` plus the step-0 images and return the card.

    The instruction, both arms' starting TCPs, orientations and openings, the action rate and
    the time limit.  Nothing privileged.
    """

    record = toolkit.state.records[0]
    raw = record["state"]
    card_dir = out_dir / "card"
    card_dir.mkdir(exist_ok=True)
    images: dict[str, str] = {}
    for camera in CAMERAS:
        source = toolkit.state.artifact_path(f"{camera}.png", step=0)
        if source.is_file():
            target = card_dir / f"{camera}.png"
            shutil.copyfile(source, target)
            images[camera] = str(target)
    facts: dict[str, Any] = {}
    for arm, pose in toolkit.start_poses.items():
        pitch, yaw, roll = angles(pose.r)
        facts[f"{arm} arm initial TCP [x, y, z]"] = f"{_fmt(pose.xyz)} m"
        facts[f"{arm} gripper initial pitch / yaw / roll"] = (
            f"{round(pitch)} / {round(yaw)} / {round(roll)} deg"
        )
        opening = raw.get(f"{arm}_ee_joint_state") or [0.0]
        facts[f"{arm} gripper opening"] = f"{float(opening[0]):.2f} (1 = open, 0 = closed)"
    facts["gripper full opening"] = (
        f"{toolkit.jaw_stroke_m:.2f} m between the pads at an opening of 1"
    )
    frequency = toolkit.frequency
    status = toolkit._status()
    try:
        budget = int(status.get("step_limit"))
    except (TypeError, ValueError):
        budget = cell.max_episode_steps
    facts["native actions per simulated second"] = frequency
    facts["time limit"] = (
        f"{budget / frequency:.1f} simulated seconds ({budget} native actions; a motion call "
        "spends one per 1/frequency s)"
    )
    clock = clock_fact(status)
    if clock:
        facts["thinking time"] = clock
    card = TaskCard(
        suite=cell.suite,
        task="sim-exam episode",
        seed=cell.seed,
        task_language=record["instruction"],
        object_names=[],
        images=images,
        max_env_steps=budget,
        robot=ROBOT,
        facts=facts,
    )
    (out_dir / "card.json").write_text(card.to_json() + "\n", encoding="utf-8")
    return card


__all__ = [
    "Cell",
    "SimExamBridgeEnv",
    "add_boot_args",
    "add_cell_args",
    "boot",
    "boot_options",
    "cell_from_args",
    "clock_fact",
    "dump_card",
    "lacking",
    "make_backend",
]
