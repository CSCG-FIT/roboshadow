"""Run a policy module on one scene and save the episode.

  python -m sim_exam run TASK --policy MODULE --output DIR [--level N]
      [--seed S] [--variant V] [--split train|test] [--device cuda:0]
      [--max-steps N] [--camera-size WxH]

``MODULE`` is any importable module that defines ``make_policy(task)``
(docs/writing-policies.md). ``task`` describes the episode (task id, level,
seed, variant, split, instruction, action mode and frequency); the returned
callable maps one observation (``env.observe()``: the three work cameras,
proprioception, joint angles, the instruction and the simulated time) to one
14-D command. The module may set ``ACTION_MODE`` (``joint``, ``joint_sample``,
``tcp`` or ``delta_tcp``; default ``joint``) and ``FREQUENCY`` (commands per
simulated second; default 10). The policy only observes and acts: the
simulation advances with ``env.step`` and nothing else. ``--max-steps`` stops
the episode after that many commands (status ``partial`` unless it already
succeeded).

The output directory receives the measured episode in the layout of
``xpolicylab`` and ``hold``: provenance, scene, actions, trajectory, trace,
progress, camera previews and summary. ``--camera-size`` resizes the work
cameras, cropping the calibrated image about its centre when the aspect ratio
changes, with matching intrinsics.
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

from sim_exam.episodes import provenance
from sim_exam.episodes.policy_episode import (
    ACTION_MODES,
    PolicyEpisode,
    frequency_problem,
)
from sim_exam.io import atomic_json
from sim_exam.tasks import generate_scene, registry


def load_policy(name):
    """The policy module ``name`` and its action mode and frequency."""
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as error:
        # Only the module itself (or a package on its path) may be missing; a
        # missing dependency of an existing module is the module's own error.
        if error.name is None or not (
            name == error.name or name.startswith(error.name + ".")
        ):
            raise
        raise ValueError(f"No policy module {name!r}") from None
    if not callable(getattr(module, "make_policy", None)):
        raise ValueError(f"{name} does not define make_policy(task)")
    mode = getattr(module, "ACTION_MODE", "joint")
    if mode not in ACTION_MODES:
        raise ValueError(f"{name}.ACTION_MODE must be one of {', '.join(ACTION_MODES)}")
    frequency = getattr(module, "FREQUENCY", 10)
    if isinstance(frequency, bool) or not isinstance(frequency, int) or frequency < 1:
        raise ValueError(f"{name}.FREQUENCY must be a positive integer")
    return module, mode, frequency


def run_policy(
    env, directory, policy, *, frequency, action_mode, policy_id, max_steps=None
):
    """Let ``policy`` observe and act until the scorer ends the episode.

    Writes the episode to ``directory`` and returns its summary.
    """
    episode = PolicyEpisode(
        env,
        directory,
        frequency=frequency,
        policy_id=policy_id,
        action_mode=action_mode,
    )
    status, error = "failed", None
    try:
        steps = 0
        while not episode.finished and (max_steps is None or steps < max_steps):
            episode.act(policy(episode.observe()))
            steps += 1
        if episode.report["SR"]:
            status = "success"
        elif not episode.finished:
            status = "partial"
    except KeyboardInterrupt:
        status, error = "interrupted", "Evaluation interrupted"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return episode.save_result(status=status, error=error)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m sim_exam run",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("task", choices=sorted(registry()))
    p.add_argument("--policy", required=True, help="module defining make_policy(task)")
    p.add_argument("--level", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--variant", type=int, default=0)
    p.add_argument("--split", choices=["train", "test"], default="test")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-steps", type=int, help="stop after this many commands")
    p.add_argument(
        "--camera-size",
        help="work camera WIDTHxHEIGHT; a new aspect ratio crops about the centre",
    )
    args = p.parse_args(argv)
    try:
        module, action_mode, frequency = load_policy(args.policy)
    except ValueError as error:
        p.error(str(error))
    definition = registry()[args.task]
    if args.level not in definition.levels:
        if definition.single_setting:
            p.error(f"{args.task} has one setting and no difficulty levels")
        p.error(f"{args.task} has no level {args.level}")
    if args.max_steps is not None and args.max_steps < 1:
        p.error("--max-steps must be positive")
    if not args.device.startswith("cuda"):
        p.error("Physics runs on CUDA: pass --device cuda:N")
    if args.output.exists() and (
        not args.output.is_dir() or any(args.output.iterdir())
    ):
        p.error(
            "Output must be a new or empty directory; existing episode data is preserved"
        )
    from sim_exam.core.physics import PhysicsEnvironment

    scene = generate_scene(
        args.task, args.level, args.seed, split=args.split, variant=args.variant
    )
    problem = frequency_problem(scene, frequency, action_mode)
    if problem is not None:
        p.error(f"{module.__name__}.FREQUENCY {frequency}: {problem}")
    if args.camera_size is not None:
        try:
            width, height = map(int, args.camera_size.lower().split("x"))
            scene.cameras = resized_cameras(scene.cameras, width, height)
        except ValueError as error:
            p.error(f"--camera-size: {error}")
    args.output.mkdir(parents=True, exist_ok=True)
    record = provenance.collect(
        task=args.task,
        level=args.level,
        seed=args.seed,
        variant=args.variant,
        split=args.split,
        policy=module.__name__,
        device=args.device,
        solver=None,
        command="run",
        argv=sys.argv[1:] if argv is None else argv,
    )
    record["policy"].update(action_hz=frequency, action_mode=action_mode)
    atomic_json(args.output / "provenance.json", record)
    policy = module.make_policy(
        {
            "task": args.task,
            "level": args.level,
            "seed": args.seed,
            "variant": args.variant,
            "split": args.split,
            "instruction": scene.goal["instruction"],
            "action_mode": action_mode,
            "frequency": frequency,
        }
    )
    with PhysicsEnvironment(scene, device=args.device) as env:
        result = run_policy(
            env,
            args.output,
            policy,
            frequency=frequency,
            action_mode=action_mode,
            policy_id=module.__name__,
            max_steps=args.max_steps,
        )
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


def resized_cameras(cameras, width, height):
    """Work cameras resized to ``width`` x ``height`` with matching intrinsics.

    A different aspect ratio first crops the calibrated image symmetrically
    (a narrower field of view, no stretching), then scales it.
    """
    if min(width, height) < 2 or width % 2 or height % 2:
        raise ValueError("width and height must be even and at least 2")
    result = []
    for camera in cameras:
        source_w, source_h = camera["width"], camera["height"]
        crop_w = min(source_w, source_h * width / height)
        crop_h = crop_w * height / width
        offset_x, offset_y = (source_w - crop_w) / 2, (source_h - crop_h) / 2
        factor = width / crop_w
        intr = camera["intrinsics"]
        # Pixel centres sit at i + 0.5 (core/cameras.py): crop shifts, scale multiplies.
        intrinsics = {
            **intr,
            "fx": intr["fx"] * factor,
            "fy": intr["fy"] * factor,
            "cx": (intr["cx"] - offset_x) * factor,
            "cy": (intr["cy"] - offset_y) * factor,
            **({"skew": intr["skew"] * factor} if "skew" in intr else {}),
        }
        result.append(
            {**camera, "width": width, "height": height, "intrinsics": intrinsics}
        )
    return result


if __name__ == "__main__":
    main()
