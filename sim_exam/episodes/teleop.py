"""Replay a real-rig recording's commands from the layout it starts in.

  python -m sim_exam teleop TASK --output DIR [--device cuda:0] [--seed S]

The R tasks start from sampled layouts, where the recorded servo commands mean
nothing; ``real_replay.recorded_scene`` puts every object back at rest at its
recorded first pose (``recorded_layout``), and only that scene replays them.
It sends the recorded joint and jaw servo targets open loop, one
``env.step(..., action_mode="joint_sample")`` per sample at the recording's
command rate. Objects move only through contact; nothing sets their pose.
After the last sample both arms hold the final geometric target with zero
velocity reference for ``SETTLE_S`` so the scorer sees the released objects
at rest. The scorer ends the episode at success, so a replay that succeeds
stops before the recording does.

The output directory receives the episode in the layout of ``hold`` and
``xpolicylab`` (``episodes/policy_episode.py``) with policy id
``real-teleop``; ``python -m sim_exam review teleop DIR`` compares it with the
recording's accepted object trajectory. See docs/real-replay.md.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from sim_exam.core.physics import PhysicsEnvironment
from sim_exam.episodes import provenance
from sim_exam.episodes.policy_episode import PolicyEpisode
from sim_exam.io import atomic_json
from sim_exam.tasks import registry
from sim_exam.tasks.common.real_replay import recorded_scene, teleop

SETTLE_S = 2.5
POLICY_ID = "real-teleop"


def replay(env, directory):
    """Send ``env``'s recorded commands and settle; returns the summary."""
    if not env.scene.config.get("recorded_layout", False):
        raise ValueError("Recorded commands replay only from the recorded layout")
    recording = teleop(env.scene.task)
    if str(recording["action_mode"]) != "joint_sample":
        raise ValueError("Recorded commands must be joint targets")
    frequency = int(recording["command_hz"])
    commands = np.asarray(recording["commands"], dtype=float)
    geometric = np.asarray(recording["source_position_commands"], dtype=float)
    episode = PolicyEpisode(
        env,
        directory,
        frequency=frequency,
        policy_id=POLICY_ID,
        action_mode="joint_sample",
        sample_frequency=int(recording["sample_hz"]),
        preview_period_s=0,
    )
    status, error = "failed", None
    try:
        total_steps = len(commands) + round(SETTLE_S * frequency)
        for index in range(total_steps):
            if episode.finished:
                break
            waiting = index >= len(commands)
            # While settling, hold the last geometric target (no velocity
            # feedforward) instead of the last recorded servo command.
            command = geometric[-1] if waiting else commands[index]
            episode.act(command.copy(), source="wait" if waiting else "policy")
        status = "success" if episode.report["SR"] else "failed"
    except KeyboardInterrupt:
        status, error = "interrupted", "Replay interrupted"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return episode.save_result(
        status=status,
        error=error,
        execution_mode="real_teleop_replay",
        policy_id=POLICY_ID,
        recorded_command_count=len(commands),
        position_encoding=str(recording["position_encoding"]),
        control_clock="source integer physics steps",
        control_encoding=env.scene.metadata["real_replay"]["control_encoding"],
        control_equivalence=env.scene.metadata["real_replay"]["control_equivalence"],
        control_limitations=env.scene.metadata["real_replay"]["control_limitations"],
    )


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m sim_exam teleop",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    recorded = sorted(
        t for t, task in registry().items() if "real_replay" in task.capabilities
    )
    p.add_argument("task", choices=recorded)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Episode seed; the layout is the recorded one",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if not args.device.startswith("cuda"):
        p.error("Physics runs on CUDA: pass --device cuda:N")
    if args.output.exists() and (
        not args.output.is_dir() or any(args.output.iterdir())
    ):
        p.error(
            "Output must be a new or empty directory; existing episode data is preserved"
        )
    scene = recorded_scene(args.task, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    record = provenance.collect(
        task=args.task,
        level=1,
        seed=args.seed,
        variant=0,
        split="test",
        policy="sim_exam.episodes.teleop",
        device=args.device,
        solver=None,
        command="teleop",
        argv=sys.argv[1:] if argv is None else argv,
    )
    record["policy"].update(
        action_hz=int(teleop(args.task)["command_hz"]),
        policy_id=POLICY_ID,
        recorded_layout=True,
    )
    atomic_json(args.output / "provenance.json", record)
    with PhysicsEnvironment(scene, device=args.device) as env:
        result = replay(env, args.output)
    print(
        json.dumps(
            {
                **{k: result[k] for k in ["status", "error", "action_count"]},
                "termination_reason": result["report"]["termination_reason"],
                "wall_time_s": result["wall_time_s"],
                "control_limitations": result["control_limitations"],
            },
            ensure_ascii=False,
        )
    )
    raise SystemExit(0 if result["status"] == "success" else 1)


if __name__ == "__main__":
    main()
