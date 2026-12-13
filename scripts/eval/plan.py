"""Plan a batch evaluation: draw the seed table and write ``eval.json``.

    python -m scripts.eval.plan EVAL_DIR --policy-kind xpolicylab|policy|hold \\
        --policy-id ID --tasks all|P1,P3,... --seeds COUNT [options]

Creates the new evaluation directory EVAL_DIR holding ``eval.json`` (schema
``sim_exam.eval.v1``): what is evaluated, with which code, and one row per
episode. Workers (``scripts.eval.worker``) then claim and run those episodes.
An existing EVAL_DIR is refused; a plan is never rewritten.

Seed table: for every task-level, the first COUNT seeds from ``--first-seed``
whose scene generates. Every seed is tried with ``generate_scene(task, level,
seed, split=SPLIT)`` and the goal variant it draws is recorded, so each
episode runs exactly this scene. A seed whose scene raises is listed under
``skipped`` and the next seed takes its place, up to ``first + 3 * COUNT + 10``.
``--split test`` (the default) draws the held-out test assets; ``train`` the
training assets. No scene hash is recorded: hashes can differ between CPU
types, and each run's ``summary.json`` carries its own.

``--tasks all`` means the benchmark tasks; ``example`` only when named. Every
level of a task is planned (``--levels`` filters graded tasks).

This module runs with the simulator's Python (it generates scenes);
everything else under ``scripts/eval`` needs only the host's ``python3``.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .state import (
    ACTION_TYPES,
    POLICY_KINDS,
    SCHEMA,
    SERVER_GPUS,
    SPLITS,
    EvalError,
    create_eval,
    episode_id,
    reference_path,
    utc_now,
    validate_spec,
)

REPO = Path(__file__).resolve().parents[2]
FREQUENCY = {"xpolicylab": 25, "hold": 10}
"""Default ``--frequency``; a policy module sets its own (``FREQUENCY``)."""


def scan_limit(first, count):
    """Seeds at or above this are no longer tried for a task-level."""
    return first + 3 * count + 10


def benchmark_tasks():
    """The ids ``--tasks all`` stands for."""
    from sim_exam.tasks import registry

    return sorted(task.id for task in registry().values() if task.benchmark)


def scene_row(job):
    """The plan row of one (task, level, seed, split, frequency), or why it has none."""
    task, level, seed, split, frequency = job
    from sim_exam.tasks import generate_scene, get_task

    metadata = {}
    try:
        definition = get_task(task)
        if definition.single_setting:
            metadata = {
                "single_setting": True,
                "setting_name": definition.levels[1].label,
            }
        scene = generate_scene(task, level, seed, split=split)
    except Exception as error:
        return {
            "task": task,
            "level": level,
            "seed": seed,
            "error": "{}: {}".format(type(error).__name__, error),
            **metadata,
        }
    limits = scene.config["limits"]
    variant = int(scene.selected_goal)
    problem = None
    if frequency is not None:
        from sim_exam.episodes.policy_episode import frequency_problem

        problem = frequency_problem(scene, frequency)
    return {
        "row": {
            "id": episode_id(
                task, level, seed, variant, single_setting=definition.single_setting
            ),
            "task": task,
            "level": level,
            "seed": seed,
            "variant": variant,
            "timeout_s": float(limits["timeout_s"]),
            "bonus_s": float(limits["bonus_s"]),
            "time_mode": scene.config["time_mode"],
            "goal_count": len(scene.goals),
            **metadata,
        },
        "frequency_problem": problem,
    }


def seed_table(cells, *, first, count, split, frequency=None, jobs=1):
    """``(episodes, skipped, frequency_problems)`` for ``cells`` of (task, level).

    Episodes are grouped by cell in the order given, seeds ascending. Scenes are
    generated in rounds over all cells at once, in ``jobs`` processes.
    """
    limit = scan_limit(first, count)
    rows = {cell: [] for cell in cells}
    cursor = {cell: first for cell in cells}
    skipped, problems = [], {}
    pool = ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else None
    try:
        while True:
            batch = []
            for cell in cells:
                stop = min(cursor[cell] + count - len(rows[cell]), limit)
                batch += [
                    (cell[0], cell[1], seed, split, frequency)
                    for seed in range(cursor[cell], stop)
                ]
                cursor[cell] = max(cursor[cell], stop)
            if not batch:
                break
            if pool is None:
                results = map(scene_row, batch)
            else:
                chunk = max(1, len(batch) // (jobs * 8))
                results = pool.map(scene_row, batch, chunksize=chunk)
            for job, result in zip(batch, results):
                if "error" in result:
                    skipped.append(result)
                    continue
                rows[job[:2]].append(result["row"])
                if result["frequency_problem"]:
                    problems.setdefault(job[:2], result["frequency_problem"])
    finally:
        if pool is not None:
            pool.shutdown()
    skipped.sort(
        key=lambda row: (cells.index((row["task"], row["level"])), row["seed"])
    )
    return [row for cell in cells for row in rows[cell]], skipped, problems


def _tidy(number):
    return int(number) if float(number).is_integer() else float(number)


def _parser():
    parser = argparse.ArgumentParser(
        prog="python -m scripts.eval.plan",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("eval_dir", type=Path, help="new evaluation directory")
    parser.add_argument("--policy-kind", required=True, choices=POLICY_KINDS)
    parser.add_argument(
        "--policy-id",
        required=True,
        help="display name of what is evaluated (policy and checkpoint)",
    )
    group = parser.add_argument_group("--policy-kind policy")
    group.add_argument(
        "--policy-module",
        metavar="MODULE",
        help="importable module defining make_policy(task), run as "
        "python -m sim_exam run TASK --policy MODULE",
    )
    group = parser.add_argument_group("--policy-kind xpolicylab or policy")
    group.add_argument("--camera-size", help="work camera WIDTHxHEIGHT (default: full)")
    group = parser.add_argument_group("--policy-kind xpolicylab")
    group.add_argument("--policy-name", help="XPolicyLab/policy/<NAME>")
    group.add_argument("--action-type", choices=ACTION_TYPES, help="default joint")
    group.add_argument(
        "--preview-period",
        type=float,
        help="simulated seconds between preview frames (default 2; 0: none)",
    )
    group.add_argument(
        "--latency",
        help="simulated time a call of the policy takes: wall (its measured "
        "wall time, the default), zero, SECONDS per request, or "
        "tokens:RATE,OVERHEAD (the model's reported output tokens at RATE per "
        "second plus OVERHEAD seconds per model call)",
    )
    group.add_argument(
        "--replan-after",
        type=int,
        help="ask for the next chunk once this many actions of the current one "
        "ran (default: when it is used up)",
    )
    group.add_argument(
        "--align",
        choices=("start", "time"),
        help="where a new chunk starts (default: start without --replan-after, "
        "else time)",
    )
    group.add_argument(
        "--timeout-scale",
        type=float,
        help="multiply every task's time limit by this (bonus time unchanged; "
        "default 1): results are not comparable with the tasks' own limits",
    )
    group.add_argument(
        "--start-pose",
        choices=("scene", "ready"),
        help="where the arms start: the scene's joints (default) or the real "
        "station's ready pose (the episodes' scene_hash changes)",
    )
    group.add_argument(
        "--depth-calibration",
        action="store_true",
        default=None,
        help="send the top camera's depth and the cameras' calibration too",
    )
    group.add_argument(
        "--inference",
        choices=("local", "remote"),
        help="where the policy computes: next to the simulation (local, the "
        "default: with wall latency one episode per GPU) or elsewhere, e.g. "
        "behind an API (remote: episodes may share a GPU and the simulation "
        "runs on while a request is answered)",
    )
    group.add_argument(
        "--server-command",
        help="shell line that starts one policy server per worker slot, with "
        "{port} and optionally {slot} {code} {xpolicylab} {eval}; without it "
        "workers are given the URL of a server started elsewhere",
    )
    group.add_argument(
        "--ready-timeout",
        type=float,
        help="seconds to wait for a started server's port (default 900)",
    )
    group.add_argument(
        "--server-gpu",
        choices=SERVER_GPUS,
        help="where the started servers compute: on the worker's GPU next to "
        "the simulation (shared, the default) or on a second GPU of their own "
        "(own: every worker job asks for two GPUs), for a model that does not "
        "fit next to a heavy scene",
    )
    parser.add_argument("--checkpoint", help="path or label of the weights")
    parser.add_argument(
        "--frequency",
        type=int,
        help="actions per simulated second (default 25 for xpolicylab, 10 for "
        "hold; a policy module sets its own)",
    )
    parser.add_argument(
        "--tasks", required=True, help="all (the benchmark tasks) or P1,P3,..."
    )
    parser.add_argument(
        "--levels",
        default="1,2,3",
        help="graded tasks only (default 1,2,3); single settings are always included",
    )
    parser.add_argument(
        "--seeds", type=int, required=True, metavar="COUNT", help="per task-level"
    )
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=2,
        help="attempts per episode before an error or a lost worker is final",
    )
    parser.add_argument(
        "--wall-base", type=float, default=1800, help="wall limit: base seconds"
    )
    parser.add_argument(
        "--wall-per-sim",
        type=float,
        default=80,
        help="wall limit: seconds per simulated second of the time limit",
    )
    group = parser.add_argument_group(
        "runtime", "what the episodes run with (defaults: this checkout)"
    )
    group.add_argument(
        "--code",
        type=Path,
        help="checkout that runs the episodes (default: this one; the plan's "
        "scenes always come from this one, so another must generate the same)",
    )
    group.add_argument("--xpolicylab", type=Path, help="XPolicyLab checkout")
    group.add_argument("--renderer", type=Path, help="built SimOptica checkout")
    group.add_argument(
        "--client-pythonpath",
        type=Path,
        help="PYTHONPATH of an xpolicylab or policy episode: the XPolicyLab "
        "client's packages (default <data>/xpl-site if present) or where the "
        "policy module and its packages are found",
    )
    group.add_argument(
        "--python",
        type=Path,
        help="the Python that runs the episodes as PYTHON -m sim_exam ...: an "
        "interpreter, or a wrapper that runs one in a container (default: the "
        "one running this plan)",
    )
    group.add_argument(
        "--sif",
        type=Path,
        help="Apptainer image the episodes run in, passed as SIM_EXAM_SIF "
        "(default: SIM_EXAM_SIF or the current image, none outside one)",
    )
    parser.add_argument(
        "--reference",
        nargs="+",
        action="extend",
        default=[],
        metavar="LABEL=DIR",
        help="another evaluation directory whose results are a reference line "
        "(conventional label: hold); DIR as typed in the shell",
    )
    parser.add_argument("--description", default="")
    parser.add_argument("--name", help="default: the directory's name")
    parser.add_argument("--jobs", type=int, help="processes generating scenes")
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    kind = args.policy_kind
    directory = Path(os.path.abspath(str(args.eval_dir)))
    if os.path.lexists(str(directory)):
        parser.error(
            "{} already exists; an evaluation directory is planned once".format(
                directory
            )
        )
    name = args.name or directory.name
    if not name.strip() or not args.policy_id.strip():
        parser.error("--name and --policy-id must not be empty")

    only = {
        "--policy-name": args.policy_name,
        "--action-type": args.action_type,
        "--preview-period": args.preview_period,
        "--latency": args.latency,
        "--replan-after": args.replan_after,
        "--align": args.align,
        "--depth-calibration": args.depth_calibration,
        "--timeout-scale": args.timeout_scale,
        "--start-pose": args.start_pose,
        "--inference": args.inference,
        "--server-command": args.server_command,
        "--ready-timeout": args.ready_timeout,
        "--server-gpu": args.server_gpu,
        "--xpolicylab": args.xpolicylab,
    }
    given = [flag for flag, value in only.items() if value is not None]
    if kind != "xpolicylab" and given:
        parser.error(
            "{} apply to --policy-kind xpolicylab only".format(", ".join(given))
        )
    if kind == "xpolicylab" and not args.policy_name:
        parser.error("--policy-kind xpolicylab needs --policy-name")
    if kind != "policy" and args.policy_module is not None:
        parser.error("--policy-module applies to --policy-kind policy only")
    if kind == "policy" and not args.policy_module:
        parser.error("--policy-kind policy needs --policy-module")
    if kind == "policy" and not all(
        part.isidentifier() for part in args.policy_module.split(".")
    ):
        parser.error(
            "--policy-module takes a module name like examples.hold_policy, "
            "got {!r}".format(args.policy_module)
        )
    if kind == "hold" and args.camera_size is not None:
        parser.error("--camera-size applies to --policy-kind xpolicylab and policy")
    if kind == "policy" and args.frequency is not None:
        parser.error(
            "--frequency does not apply to --policy-kind policy: the module's "
            "FREQUENCY sets it"
        )
    frequency = args.frequency if args.frequency is not None else FREQUENCY.get(kind)
    if frequency is not None and frequency < 1:
        parser.error("--frequency must be positive")
    if args.seeds < 1 or args.first_seed < 0:
        parser.error("--seeds must be at least 1 and --first-seed at least 0")
    if args.max_attempts < 1:
        parser.error("--max-attempts must be at least 1")
    if args.wall_base < 0 or args.wall_per_sim < 0:
        parser.error("--wall-base and --wall-per-sim must not be negative")
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if args.server_command is not None and "{port}" not in args.server_command:
        parser.error(
            "--server-command must use {port}: every slot starts its own server"
        )
    if args.timeout_scale is not None and not args.timeout_scale > 0:
        parser.error("--timeout-scale must be positive")
    if args.ready_timeout is not None and args.server_command is None:
        parser.error("--ready-timeout needs --server-command")
    if args.server_gpu is not None and args.server_command is None:
        parser.error("--server-gpu needs --server-command")
    if args.ready_timeout is not None and args.ready_timeout <= 0:
        parser.error("--ready-timeout must be positive")
    if args.preview_period is not None and args.preview_period < 0:
        parser.error("--preview-period must be 0 or positive")
    clock = None
    if kind == "xpolicylab":
        from sim_exam.episodes.scheduler import Clock

        try:
            latency, fixed = Clock.parse_latency(args.latency or "wall")
            rate, overhead = Clock.parse_tokens(args.latency or "wall")
            clock = Clock(
                latency,
                fixed,
                args.replan_after,
                args.align,
                args.inference or "local",
                token_rate=rate,
                call_overhead_s=overhead,
            ).describe()
        except ValueError as error:
            parser.error("--latency/--replan-after: {}".format(error))

    references = {}
    for item in args.reference:
        label, separator, target = item.partition("=")
        if not separator or not label.strip() or not target.strip():
            parser.error("--reference takes LABEL=DIR, got {!r}".format(item))
        if label in references:
            parser.error("--reference {} is given twice".format(label))
        target = os.path.abspath(target)
        if target == str(directory):
            parser.error("--reference {} is the evaluation itself".format(label))
        if os.path.dirname(target) == str(directory.parent):
            target = os.path.join("..", os.path.basename(target))
        references[label] = target
    for label, target in references.items():
        # A reference may well be planned after this evaluation, so this is no
        # error; but a mistyped DIR would leave its line empty in every report.
        where = reference_path(directory, target)
        if not (where / "eval.json").is_file():
            print(
                "reference {}: {} has no eval.json yet; its line stays empty "
                "until an evaluation is planned there".format(label, where),
                file=sys.stderr,
            )

    from sim_exam import paths
    from sim_exam.episodes import provenance
    from sim_exam.tasks import LEVELS, registry

    registered = registry()
    if args.tasks == "all":
        tasks = benchmark_tasks()
    else:
        tasks = [task for task in args.tasks.split(",") if task]
        unknown = [task for task in tasks if task not in registered]
        if unknown or not tasks or len(set(tasks)) != len(tasks):
            parser.error(
                "--tasks takes all or distinct task ids from {}".format(
                    ",".join(sorted(registered))
                )
            )
    try:
        levels = sorted({int(level) for level in args.levels.split(",") if level})
    except ValueError:
        levels = []
    if not levels or not set(levels) <= set(LEVELS):
        parser.error("--levels takes levels from {}".format(LEVELS))
    cells = [
        (task, level)
        for task in tasks
        for level in ((1,) if registered[task].single_setting else levels)
    ]

    def cell_name(task, level):
        return task if registered[task].single_setting else "{} L{}".format(task, level)

    code = Path(os.path.abspath(str(args.code))) if args.code else REPO
    if not (code / "sim_exam" / "__main__.py").is_file():
        parser.error("--code {} is not a RoboShadow checkout".format(code))
    # Not resolved: a virtual environment's python is a symlink out of it.
    python = Path(os.path.abspath(str(args.python or sys.executable)))
    if not python.is_file():
        parser.error("--python {} is not a file".format(python))
    xpolicylab = None
    if kind == "xpolicylab":
        xpolicylab = Path(
            os.path.abspath(str(args.xpolicylab or paths.xpolicylab_root()))
        )
        if not (xpolicylab / "policy" / args.policy_name / "deploy.py").is_file():
            parser.error(
                "no XPolicyLab policy {} in {}; pass --xpolicylab".format(
                    args.policy_name, xpolicylab
                )
            )
    renderer = args.renderer
    if renderer is None and (paths.renderer_root() / "_bin" / "Release").exists():
        renderer = paths.renderer_root()
    if renderer is not None:
        renderer = Path(os.path.abspath(str(renderer)))
        if not renderer.is_dir():
            parser.error("--renderer {} is not a directory".format(renderer))
    elif kind != "hold":
        parser.error(
            "a policy needs camera images: build the renderer or pass --renderer "
            "(found none at {})".format(paths.renderer_root())
        )
    client = args.client_pythonpath
    if (
        client is None
        and kind == "xpolicylab"
        and (paths.data_root() / "xpl-site").is_dir()
    ):
        client = paths.data_root() / "xpl-site"
    if client is not None:
        client = Path(os.path.abspath(str(client)))
        if not client.is_dir():
            parser.error("--client-pythonpath {} is not a directory".format(client))
    image = args.sif if args.sif is not None else paths.runtime_image_path()
    if image is not None:
        image = image.expanduser().resolve()
        if not image.is_file():
            parser.error("runtime image {} is not a file".format(image))
    repository = provenance.repository(code)

    policy = {
        "kind": kind,
        "id": args.policy_id,
        "name": None,
        "action_type": None,
        "frequency": frequency,
        "camera_size": None,
        "preview_period_s": None,
        "depth_calibration": None,
        "timeout_scale": None,
        "start_pose": None,
        "checkpoint": args.checkpoint,
        "server": None,
        "clock": clock,
    }
    if kind == "xpolicylab":
        policy.update(
            name=args.policy_name,
            action_type=args.action_type or "joint",
            camera_size=args.camera_size,
            preview_period_s=_tidy(
                2.0 if args.preview_period is None else args.preview_period
            ),
            depth_calibration=bool(args.depth_calibration),
            timeout_scale=_tidy(args.timeout_scale or 1),
            start_pose=args.start_pose or "scene",
        )
        if args.server_command is not None:
            policy["server"] = {
                "command": args.server_command,
                "ready_timeout_s": _tidy(args.ready_timeout or 900),
                "gpu": args.server_gpu or "shared",
            }
    elif kind == "policy":
        policy.update(name=args.policy_module, camera_size=args.camera_size)
    spec = {
        "schema": SCHEMA,
        "name": name,
        "created_utc": utc_now(),
        "description": args.description,
        "policy": policy,
        "split": args.split,
        "seeds": {"first": args.first_seed, "count": args.seeds},
        "max_attempts": args.max_attempts,
        "wall_limit": {
            "base_s": _tidy(args.wall_base),
            "per_sim_s": _tidy(args.wall_per_sim),
        },
        "runtime": {
            "python": str(python),
            "sif": None if image is None else str(image),
            "code": str(code),
            "code_commit": repository["commit"],
            "code_dirty": repository["dirty"],
            "frozen": (code / "FROZEN.json").is_file(),
            "xpolicylab": None if xpolicylab is None else str(xpolicylab),
            "renderer": None if renderer is None else str(renderer),
            "client_pythonpath": None if client is None else str(client),
        },
        "references": references,
        "episodes": [],
        "skipped": [],
    }
    try:
        validate_spec(spec)
    except EvalError as error:
        parser.error(str(error))

    scenes = len(cells) * args.seeds
    jobs = args.jobs or min(len(os.sched_getaffinity(0)), 32, max(1, scenes // 4))
    print(
        "generating {} scenes for {} task-levels in {} process(es)".format(
            scenes, len(cells), jobs
        ),
        file=sys.stderr,
        flush=True,
    )
    episodes, skipped, problems = seed_table(
        cells,
        first=args.first_seed,
        count=args.seeds,
        split=args.split,
        frequency=frequency,
        jobs=jobs,
    )
    scale = args.timeout_scale or 1
    if scale != 1:
        for row in episodes:
            row["timeout_s"] = _tidy(round(row["timeout_s"] * scale, 9))
    if problems:
        parser.error(
            "--frequency {}: {}".format(
                frequency,
                "; ".join(
                    "{}: {}".format(cell_name(task, level), problem)
                    for (task, level), problem in problems.items()
                ),
            )
        )
    planned = {cell: 0 for cell in cells}
    for row in episodes:
        planned[(row["task"], row["level"])] += 1
    empty = [cell for cell in cells if not planned[cell]]
    if empty:
        task, level = empty[0]
        reason = next(
            row["error"]
            for row in skipped
            if (row["task"], row["level"]) == (task, level)
        )
        parser.error(
            "no scene generates for {} (seeds {} to {}), e.g. {}: {}; "
            "name the task settings to evaluate".format(
                ", ".join(cell_name(*cell) for cell in empty),
                args.first_seed,
                scan_limit(args.first_seed, args.seeds) - 1,
                cell_name(task, level),
                reason,
            )
        )
    spec.update(episodes=episodes, skipped=skipped)
    try:
        create_eval(directory, spec)
    except EvalError as error:
        parser.error(str(error))
    summary = {
        "eval": str(directory),
        "name": name,
        "policy": args.policy_id,
        "kind": kind,
        "tasks": tasks,
        "task_levels": len(cells),
        "episodes": len(episodes),
        "skipped": len(skipped),
        "short": [
            {"task": task, "level": level, "episodes": planned[(task, level)]}
            for task, level in cells
            if planned[(task, level)] < args.seeds
        ],
        "code_commit": repository["commit"],
        "code_dirty": repository["dirty"],
    }
    graded = [task for task in tasks if not registered[task].single_setting]
    single = [task for task in tasks if registered[task].single_setting]
    if graded:
        summary["levels"] = levels
    if single:
        summary["single_setting_tasks"] = single
    for item in summary["short"]:
        task = registered[item["task"]]
        if task.single_setting:
            item.update(single_setting=True, setting_name=task.levels[1].label)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
