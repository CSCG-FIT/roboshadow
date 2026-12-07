"""Command line: ``python -m sim_exam scene {show,export,init,validate,observe}``.

``show`` prints the readable YAML view of a scene; ``export`` rewrites the
committed scene snapshots (``tasks/<id>/scenes/*.yaml``, or checks them with
``--check``); ``init`` writes a scene (and, with ``--references``, the goal
reference renders used for printed cards and review; policies never receive
them); ``validate`` steps it passively and scores it;
``observe`` exports one policy observation.
"""

import argparse
import json
from pathlib import Path

from sim_exam.core.scene import Scene
from sim_exam.io import atomic_json
from sim_exam.tasks import generate_scene


def _parser():
    parser = argparse.ArgumentParser(
        prog="python -m sim_exam scene", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("show", help="print a scene as readable YAML")
    show.add_argument("task")
    show.add_argument("--level", type=int, default=1, choices=[1, 2, 3])
    show.add_argument("--seed", type=int, default=0)
    show.add_argument("--variant", type=int, default=0)
    show.add_argument("--split", choices=["train", "test"], default="test")
    export = commands.add_parser(
        "export", help="write the scene snapshots of tasks/<id>/scenes"
    )
    export.add_argument("tasks", nargs="*", help="task ids (default: all)")
    export.add_argument(
        "--check", action="store_true", help="only report out-of-date snapshots"
    )
    init = commands.add_parser("init", help="generate a scene")
    init.add_argument("task")
    init.add_argument("--level", type=int, default=1, choices=[1, 2, 3])
    init.add_argument("--seed", type=int, default=0)
    init.add_argument("--variant", type=int)
    init.add_argument("--split", choices=["train", "test"], default="test")
    init.add_argument("--output", type=Path, required=True, help="directory")
    init.add_argument(
        "--references", action="store_true", help="render goal reference views"
    )
    validate = commands.add_parser(
        "validate", help="step a scene passively and score it"
    )
    validate.add_argument("scene", type=Path)
    validate.add_argument("--device", default="cuda:0")
    validate.add_argument("--duration", type=float, default=0.1)
    validate.add_argument("--output", type=Path, required=True)
    observe = commands.add_parser("observe", help="export one policy observation")
    observe.add_argument("scene", type=Path)
    observe.add_argument("--physics-device", default="cuda:0")
    observe.add_argument("--camera-device", default="cuda:0")
    observe.add_argument("--wrench", action="store_true")
    observe.add_argument("--output", type=Path, required=True)
    return parser


def _export(args):
    from sim_exam.tasks import registry
    from sim_exam.tasks.snapshot import expected, task_folder

    stale = []
    for task in args.tasks or sorted(registry()):
        wanted = dict(expected(task))
        folder = task_folder(task) / "scenes"
        present = set(folder.glob("*.yaml")) if folder.is_dir() else set()
        for path in sorted(present - set(wanted)):
            stale.append(path)
            if not args.check:
                path.unlink()
        for path, text in wanted.items():
            if path.is_file() and path.read_text(encoding="utf-8") == text:
                continue
            stale.append(path)
            if not args.check:
                path.parent.mkdir(exist_ok=True)
                path.write_text(text, encoding="utf-8")
    for path in stale:
        print(("out of date: " if args.check else "wrote: ") + str(path))
    if args.check and stale:
        raise SystemExit(1)


def _validate(args):
    from sim_exam.core.physics import PhysicsEnvironment
    from sim_exam.core.reward import RewardEvaluator

    scene = Scene.from_dict(json.loads(args.scene.read_text()))
    with PhysicsEnvironment(scene, device=args.device) as env:
        evaluator = RewardEvaluator(scene)
        evaluator.observe(env.snapshot())
        for _ in range(round(args.duration * 10)):
            evaluator.observe(env.step(0.1))
        atomic_json(
            args.output, {"physics": env.metadata, "report": evaluator.report()}
        )
    print("Validation report:", args.output)


def _observe(args):
    import numpy as np
    from PIL import Image

    from sim_exam.core.physics import PhysicsEnvironment

    scene = Scene.from_dict(json.loads(args.scene.read_text()))
    with PhysicsEnvironment(scene, device=args.physics_device) as env:
        observation = env.observe(include_wrench=args.wrench, device=args.camera_device)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "sim_exam.policy-observation.v4",
        "time_s": observation["time_s"],
        "instruction": observation["instruction"],
        "proprioception": observation["proprioception"].tolist(),
        "joint_positions": observation["joint_positions"].tolist(),
        "cameras": {},
    }
    for name, camera in observation["cameras"].items():
        manifest["cameras"][name] = {}
        for channel, data in camera.items():
            filename = f"{name}-{channel}." + ("png" if channel == "rgb" else "npy")
            if channel == "rgb":
                Image.fromarray(data).save(out / filename)
            else:
                np.save(out / filename, data, allow_pickle=False)
            manifest["cameras"][name][channel] = filename
    if "wrench" in observation:
        manifest["wrench"] = observation["wrench"].tolist()
    atomic_json(out / "observation.json", manifest)
    print("Policy observation:", out / "observation.json")


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.command == "show":
        from sim_exam.tasks.snapshot import dumps

        scene = generate_scene(
            args.task, args.level, args.seed, split=args.split, variant=args.variant
        )
        print(dumps(scene), end="")
    elif args.command == "export":
        _export(args)
    elif args.command == "init":
        scene = generate_scene(
            args.task, args.level, args.seed, split=args.split, variant=args.variant
        )
        atomic_json(args.output / "scene.json", scene.to_dict())
        references = []
        if args.references:
            from sim_exam.core.render import render_reference

            references = [
                render_reference(scene, index, view, args.output / "references").name
                for index, goal in enumerate(scene.goals)
                for view in range(len(goal["views"]))
            ]
        print(
            json.dumps(
                {"scene_hash": scene.scene_hash, "references": references},
                ensure_ascii=False,
            )
        )
    elif args.command == "validate":
        _validate(args)
    else:
        _observe(args)


if __name__ == "__main__":
    main()
