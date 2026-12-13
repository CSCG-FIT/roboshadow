"""Command line: ``python -m sim_exam <command> ...`` (``<command> -h`` for details).

tasks                                   list tasks and their settings
scene show|export|init|validate|observe scenes and their YAML snapshots
run TASK --policy MODULE                run your own policy module
xpolicylab TASK                         evaluate a policy served by XPolicyLab
hold TASK                               zero-action baseline: both arms hold their pose
teleop TASK                             replay a real-rig recording (R1-R9) from its first layout
replay EPISODE                          replay recorded actions in fresh physics
render EPISODE                          stills or video of an episode (offline renderer)
review t2|measured|quick|teleop|webp    task-specific and quick reviews, WebP previews
assets download|link|verify|dev|status|publish|pack|pull  asset releases
docs [--check]                          refresh the generated blocks of the docs

Batch evaluation over a seed table is not a subcommand: see
``python -m scripts.eval.plan|worker|submit|report -h`` (docs/batch-evaluation.md).
"""

import importlib
import json
import sys

COMMANDS = {
    "scene": "sim_exam.scene_cli",
    "run": "sim_exam.episodes.run",
    "xpolicylab": "sim_exam.episodes.xpolicylab",
    "hold": "sim_exam.episodes.hold",
    "teleop": "sim_exam.episodes.teleop",
    "replay": "sim_exam.episodes.replay",
    "render": "sim_exam.review.episode_render",
    "assets": "sim_exam.asset_store",
    "docs": "sim_exam.docgen",
}
REVIEWS = {
    "t2": "sim_exam.review.tasks.t2",
    "measured": "sim_exam.review.measured_render",
    "quick": "sim_exam.review.quick_render",
    "teleop": "sim_exam.review.real_replay",
    "webp": "sim_exam.review.webp",
}


def tasks(argv):
    """Print every task with its settings (``--json`` for data)."""
    from sim_exam.tasks import task_catalog

    catalog = task_catalog()
    if "--json" in argv:
        print(json.dumps(catalog, ensure_ascii=False, indent=2))
        return
    for task in catalog:
        flag = "" if task["benchmark"] else "  (not in the benchmark)"
        print(f"{task['id']:8} {task['name']}{flag}")
        if task["single_setting"]:
            print(f"         {task['setting']['name']}")
        else:
            for level in task["levels"]:
                print(f"         L{level['level']} {level['label']}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in {"-h", "--help"}:
        print(__doc__)
        return
    command, rest = argv[0], argv[1:]
    if command == "tasks":
        tasks(rest)
    elif command == "review":
        if not rest or rest[0] not in REVIEWS:
            raise SystemExit(
                f"usage: python -m sim_exam review {{{','.join(REVIEWS)}}} ..."
            )
        importlib.import_module(REVIEWS[rest[0]]).main(rest[1:])
    elif command in COMMANDS:
        importlib.import_module(COMMANDS[command]).main(rest)
    else:
        raise SystemExit(f"Unknown command {command!r}; see python -m sim_exam --help")


if __name__ == "__main__":
    main()
