"""Run the zero-action baseline on one scene and save the episode.

  python -m sim_exam hold TASK --output DIR [--level N] [--seed S]
      [--variant V] [--split train|test] [--device cuda:0] [--frequency 10]

Both arms are told to stay where the scene starts them: every action is the
scene's initial commanded joint angles and jaw openings, executed with
``env.step(..., action_mode="joint")`` until the scorer ends the episode,
normally by ``timeout``. The score is what a task gives for doing nothing, the
line a policy has to beat.

The command is the scene's initial target and never a measured value: an arm
settles slightly off its target, so feeding measured angles back as the next
target makes it creep. Nothing is observed, so no renderer is needed.

The output directory receives the measured episode in the layout of
``xpolicylab`` (provenance, scene, actions, trajectory, trace, summary,
``progress.json`` and ``progress.jsonl``; no previews), with ``hold`` as the
policy id.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from sim_exam.core.physics import PhysicsEnvironment
from sim_exam.episodes import provenance
from sim_exam.episodes.policy_episode import SIDES, PolicyEpisode, frequency_problem
from sim_exam.io import atomic_json
from sim_exam.tasks import generate_scene, registry


def hold_command(scene):
    """The 14-D ``action_mode="joint"`` command of ``scene``'s initial targets.

    Per arm, left then right: the six initial joint angles (rad) and the
    commanded jaw opening (m), the targets the arms start with.
    """
    robots = {robot["id"]: robot for robot in scene.robots}
    values = []
    for side in SIDES:
        robot = robots[side]
        values += [robot["joints"][f"joint{number}"] for number in range(1, 7)]
        values.append(robot.get("gripper_command_opening", robot["gripper_opening"]))
    return np.asarray(values, dtype=float)


def hold(env, directory, *, frequency=10):
    """Hold ``env``'s initial command until the scorer ends the episode.

    Writes the episode to ``directory`` and returns its summary.
    """
    episode = PolicyEpisode(
        env,
        directory,
        frequency=frequency,
        policy_id="hold",
        action_mode="joint",
        preview_period_s=0,
    )
    command = hold_command(env.scene)
    status, error = "failed", None
    try:
        while not episode.finished:
            episode.act(command)
        status = "success" if episode.report["SR"] else "failed"
    except KeyboardInterrupt:
        status, error = "interrupted", "Evaluation interrupted"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return episode.save_result(status=status, error=error)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m sim_exam hold",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("task", choices=sorted(registry()))
    p.add_argument("--level", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--variant", type=int, default=0)
    p.add_argument("--split", choices=["train", "test"], default="test")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--frequency",
        type=int,
        default=10,
        help="actions per simulated second (default 10)",
    )
    args = p.parse_args(argv)
    if not args.device.startswith("cuda"):
        p.error("Physics runs on CUDA: pass --device cuda:N")
    if args.frequency < 1:
        p.error("--frequency must be positive")
    if args.output.exists() and (
        not args.output.is_dir() or any(args.output.iterdir())
    ):
        p.error(
            "Output must be a new or empty directory; existing episode data is preserved"
        )
    scene = generate_scene(
        args.task, args.level, args.seed, split=args.split, variant=args.variant
    )
    problem = frequency_problem(scene, args.frequency)
    if problem is not None:
        p.error(f"--frequency {args.frequency}: {problem}")
    args.output.mkdir(parents=True, exist_ok=True)
    record = provenance.collect(
        task=args.task,
        level=args.level,
        seed=args.seed,
        variant=args.variant,
        split=args.split,
        policy="sim_exam.episodes.hold",
        device=args.device,
        solver=None,
        command="hold",
        argv=sys.argv[1:] if argv is None else argv,
    )
    record["policy"].update(action_hz=args.frequency)
    atomic_json(args.output / "provenance.json", record)

    with PhysicsEnvironment(scene, device=args.device) as env:
        result = hold(env, args.output, frequency=args.frequency)
    print(
        json.dumps(
            {
                **{k: result[k] for k in ["status", "error", "action_count"]},
                "termination_reason": result["report"]["termination_reason"],
                "wall_time_s": result["wall_time_s"],
            },
            ensure_ascii=False,
        )
    )
    raise SystemExit(0 if result["status"] == "success" else 1)


if __name__ == "__main__":
    main()
