"""Generated blocks in the documentation (``python -m sim_exam docs``).

Task READMEs (``sim_exam/tasks/<id>/README.md``) and ``docs/tasks.md``
contain blocks

    <!-- generated:NAME begin -->
    ...
    <!-- generated:NAME end -->

whose content comes from the task registry and the generated scenes (seed 0,
test split). ``docs`` rewrites them,
``docs --check`` lists stale ones and fails. The output is deterministic:
fixed order and number formats, no timestamps.

Task README blocks: ``levels`` or ``setting``, and ``goals``.
docs/tasks.md block: ``task-index``.
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np

from sim_exam import paths

BLOCK = re.compile(
    r"(<!-- generated:([\w-]+) begin -->\n)(.*?)(<!-- generated:\2 end -->)",
    re.DOTALL,
)
TIME_MODES = {"static": "static", "dynamic": "dynamic"}


def _number(value, digits=1):
    # Values below 1 (sub-millimetre tolerances, 0.5 ms substeps) keep two
    # decimals, so 0.65 mm is not shown as 0.7 mm.
    digits = max(digits, 2) if abs(float(value)) < 1 else digits
    text = f"{round(float(value), digits):.{digits}f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _task_folder(task):
    from sim_exam.tasks.snapshot import task_folder

    return task_folder(task)


def levels_block(task):
    from sim_exam.tasks import get_task

    if get_task(task).single_setting:
        raise ValueError(f"{task}: use the generated:setting block")
    rows = [
        "| Level | Name | Position tolerance | Orientation tolerance | Time limit "
        "| Standard time | Time mode | Substep | Quality weight |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    notes = []
    for number, level in sorted(get_task(task).levels.items()):
        # Some labels repeat the level ("L1 · ..."); the first column has it.
        label = level.label.removeprefix(f"L{number} · ")
        rows.append(
            f"| L{number} | {label} | {_number(level.tolerance_m * 1000)} mm "
            f"| {_number(np.rad2deg(level.tolerance_rad))}° | {_number(level.timeout_s)} s "
            f"| {_standard(task, level)} | {TIME_MODES[level.time_mode]} "
            f"| {_number(level.substep_ms, 2)} ms | {_number(level.quality_weight, 2)} |"
        )
        if level.goal_mode == "rule_objective":
            notes.append(
                f"L{number} is a rule objective: one goal, no reference final state."
            )
        elif level.goal_mode == "scene_objective":
            notes.append(
                f"L{number} has one goal, set by the scene itself; there are no variants."
            )
    if get_task(task).time_budget is not None:
        notes.append(STANDARD_NOTE)
    return "\n".join(rows + ([""] + notes if notes else [])) + "\n"


STANDARD_NOTE = (
    "The standard time follows the task's own rule and need not be 80 % of the "
    "time limit; see [evaluation.md](../../../docs/evaluation.md#scoring)."
)


def _standard(task, level):
    """The standard time column: 80 % of the time limit, unless the task says otherwise."""
    from sim_exam.tasks import get_task

    if get_task(task).time_budget is not None:
        return "see below"
    return f"{_number(level.timeout_s * 0.8)} s"


def setting_block(task):
    from sim_exam.tasks import get_task

    definition = get_task(task)
    if not definition.single_setting:
        raise ValueError(f"{task}: use the generated:levels block")
    setting = definition.levels[1]
    rows = [
        "| Setting | Position tolerance | Orientation tolerance | Time limit "
        "| Standard time | Time mode | Substep | Quality weight |",
        "|---|---|---|---|---|---|---|---|",
        f"| {setting.label} | {_number(setting.tolerance_m * 1000)} mm "
        f"| {_number(np.rad2deg(setting.tolerance_rad))}° | {_number(setting.timeout_s)} s "
        f"| {_standard(task, setting)} | {TIME_MODES[setting.time_mode]} "
        f"| {_number(setting.substep_ms, 2)} ms | {_number(setting.quality_weight, 2)} |",
    ]
    if setting.goal_mode == "rule_objective":
        rows += ["", "One rule objective, no reference final state."]
    elif setting.goal_mode == "scene_objective":
        rows += ["", "One goal, set by the scene itself; there are no variants."]
    return "\n".join(rows) + "\n"


def _checkpoint_rows(goal):
    rows = [
        "| Checkpoint | Weight | Predicate | Requires | Description |",
        "|---|---|---|---|---|",
    ]
    for checkpoint in goal["checkpoints"]:
        flags = []
        if checkpoint.get("terminal_only"):
            flags.append("judged at the end only")
        if checkpoint.get("strict_order"):
            flags.append("strict order")
        label = checkpoint.get("label") or ""
        text = "; ".join([x for x in [label, *flags] if x])
        requires = ", ".join(f"`{r}`" for r in checkpoint.get("requires", [])) or "—"
        rows.append(
            f"| `{checkpoint['id']}` | {_number(checkpoint['weight'], 3)} "
            f"| `{checkpoint['predicate']}` | {requires} | {text or '—'} |"
        )
    return rows


def _signature(goal):
    return [
        (
            c["id"],
            c["predicate"],
            round(c["weight"], 9),
            json.dumps(c.get("args"), sort_keys=True),
        )
        for c in goal["checkpoints"]
    ]


def goals_block(task):
    from sim_exam.tasks import generate_scene, get_task

    lines = []
    definition = get_task(task)
    for number in sorted(definition.levels):
        scene = generate_scene(task, number, 0, split="test", variant=0)
        goals = scene.goals
        label = (
            definition.levels[number].label
            if definition.single_setting
            else f"L{number}"
        )
        variants = "variant" if len(goals) == 1 else "variants"
        lines.append(f"**{label}**: {len(goals)} goal {variants} (seed 0, test split)")
        lines.append("")
        for index, goal in enumerate(goals):
            name = goal.get("name")
            label = f"`{goal['id']}`" + (
                f", {name}" if name and name != goal["id"] else ""
            )
            instruction = " ".join(str(goal.get("instruction", "")).split())
            lines.append(f"- Variant {index} ({label}): {instruction}")
        lines.append("")
        same = all(_signature(g) == _signature(goals[0]) for g in goals)
        for index, goal in enumerate(goals if not same else goals[:1]):
            if not same:
                lines.append(f"Checkpoints of variant {index}:")
                lines.append("")
            lines.extend(_checkpoint_rows(goal))
            lines.append("")
        goal = goals[0]
        success = ", ".join(
            f"`{c['predicate']}`" for c in goal.get("success_conditions") or []
        )
        quality = (goal.get("quality") or {}).get("metric")
        lines.append(
            f"Additional success conditions: {success or 'none'}; "
            f"quality metric: `{quality}`"
            + (
                "; all variants share these checkpoints"
                if same and len(goals) > 1
                else ""
            )
            + "."
        )
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def task_index_block():
    from sim_exam.tasks import registry

    rows = [
        "| Task | Name | Capabilities | Docs |",
        "|---|---|---|---|",
    ]
    # Registry order: the RS-Exam families P, D, S, M, T, then B2, R1-R9, example.
    for task_id, task in sorted(
        registry().items(), key=lambda item: not item[1].benchmark
    ):
        folder = _task_folder(task_id).relative_to(paths.REPO_ROOT).as_posix()
        name = task.name + (" (not in the benchmark)" if not task.benchmark else "")
        rows.append(
            f"| {task_id} | {name} | {', '.join(task.capabilities)} "
            f"| [README](../{folder}/README.md) |"
        )
    return "\n".join(rows) + "\n"


def _render(name, task):
    if task is not None:
        builders = {
            "levels": levels_block,
            "setting": setting_block,
            "goals": goals_block,
        }
        if name not in builders:
            raise ValueError(f"Unknown task README block {name!r}")
        return builders[name](task)
    builders = {
        "task-index": task_index_block,
    }
    if name not in builders:
        raise ValueError(f"Unknown docs block {name!r}")
    return builders[name]()


def documents():
    """``(path, task or None)`` of every file with generated blocks."""
    from sim_exam.tasks import registry

    yield paths.REPO_ROOT / "docs" / "tasks.md", None
    for task in sorted(registry()):
        yield _task_folder(task) / "README.md", task


def refresh(path, task):
    """The text of ``path`` with its blocks regenerated."""
    text = path.read_text(encoding="utf-8")
    return BLOCK.sub(
        lambda m: m.group(1) + _render(m.group(2), task) + m.group(4), text
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m sim_exam docs", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument("--check", action="store_true", help="only report stale files")
    args = parser.parse_args(argv)
    stale, missing = [], []
    for path, task in documents():
        if not path.is_file():
            missing.append(path)
            continue
        text = refresh(path, task)
        if text != path.read_text(encoding="utf-8"):
            stale.append(path)
            if not args.check:
                path.write_text(text, encoding="utf-8")
    for path in stale:
        print(("out of date: " if args.check else "wrote: ") + str(path))
    for path in missing:
        print(f"missing: {path}")
    if missing or (args.check and stale):
        raise SystemExit(1)
