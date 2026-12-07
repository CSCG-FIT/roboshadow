"""The aggregate report of an evaluation directory, next to its reference lines.

    python3 -m scripts.eval.report EVAL_DIR [--output FILE] [--markdown]

Prints JSON (schema ``sim_exam.eval-report.v1``): what was evaluated, the
episode counts by status, the per-task-level aggregates (``cells``), the
per-level and overall macro means (``levels``, ``total``), one row per planned
episode and, for every label under ``references`` in ``eval.json``, the same
aggregates read from that evaluation directory. The numbers and their exact
definitions come from ``scripts/eval/state.py``.

A reference's ``counts``, ``complete``, ``cells``, ``levels`` and ``total``
are over the task-levels of this evaluation only, so its macro means sit next
to means over the same grid; its task-levels outside this evaluation are left
out. ``task_levels`` says how many of this evaluation's task-levels it covers
(``evaluated``, ``covered``, the ``missing`` ones and how many of its own are
``outside``), and ``notes`` says it in words when it does not cover them all.

``--markdown`` prints one table per level instead: a row per task with the
valid/planned episode count, Score, P, Q, SR, the time penalty, the
mean contact, drop and retry counts, the
protective-stop and hand-press rates, the policy's request latency and the
time the robot waited for it, and each reference's Score, then the
macro-mean row.

Only valid episodes (success or failed: run to their own end under the scorer)
enter a mean. A task-level with fewer valid episodes than planned is marked
``incomplete`` and its numbers carry a ``*``; it is never silently averaged
over fewer episodes. ``--output`` refuses to overwrite a file.

Standard library only: runs with the host's ``python3`` from a checkout root.
"""

import argparse
import json
import sys
from pathlib import Path

from .state import EvalError, eval_status, over_task_levels, reference_path

SCHEMA = "sim_exam.eval-report.v1"
LISTED = 8
"""A note names at most this many missing task-levels."""
SPEC_KEYS = (
    "name",
    "created_utc",
    "description",
    "policy",
    "split",
    "seeds",
    "max_attempts",
    "wall_limit",
    "runtime",
)
EPISODE_KEYS = (
    "id",
    "task",
    "level",
    "seed",
    "variant",
    "status",
    "valid",
    "attempt_count",
    "attempt_status",
    "error",
    "P",
    "Q",
    "SR",
    "Score",
    "penalty",
    "counts",
    "termination_reason",
    "scene_hash",
    "sim_time_s",
    "wall_time_s",
    "latency_median_s",
    "latency_p90_s",
    "wait_s",
    "usage",
    "agent",
    "dir",
)


def _task_level(item):
    return (
        item["task"]
        if item.get("single_setting", False)
        else "{task}-L{level}".format(**item)
    )


def _reference(directory, value, spec, grid, now, setting_metadata):
    """A reference line over ``grid``, this evaluation's ``(task, level)`` keys."""
    path = reference_path(directory, value)
    block = {"reference": value, "path": str(path)}
    try:
        status = eval_status(path, now=now)
    except EvalError as error:
        block["error"] = str(error)
        return block
    other = status["spec"]
    notes = []
    if other["split"] != spec["split"]:
        notes.append("split {} instead of {}".format(other["split"], spec["split"]))
    if other["seeds"] != spec["seeds"]:
        notes.append(
            "seeds {first}+{count}".format(**other["seeds"])
            + " instead of {first}+{count}".format(**spec["seeds"])
        )
    clocks = (other["policy"]["clock"], spec["policy"]["clock"])
    if None not in clocks and clocks[0] != clocks[1]:
        notes.append("clock {} instead of {}".format(*map(_clock_text, clocks)))
    scales = [
        other["policy"].get("timeout_scale") or 1,
        spec["policy"].get("timeout_scale") or 1,
    ]
    if scales[0] != scales[1]:
        notes.append("time limits x{:g} instead of x{:g}".format(*scales))
    settings = {
        task: row.get("single_setting", False) for task, row in setting_metadata.items()
    }
    part = over_task_levels(status, grid, settings=settings)
    coverage = part["task_levels"]
    missing = coverage["missing"]
    names_by_task = {
        task: row["setting_name"]
        for task, row in setting_metadata.items()
        if row.get("single_setting", False)
    }
    for item in missing:
        if settings.get(item["task"], False):
            item.update(single_setting=True, setting_name=names_by_task[item["task"]])
    if missing:
        names = ", ".join(_task_level(item) for item in missing[:LISTED])
        if len(missing) > LISTED:
            names += " and {} more".format(len(missing) - LISTED)
        notes.append(
            "covers {} of the {} task-levels evaluated here (not {})".format(
                coverage["covered"], coverage["evaluated"], names
            )
        )
    block.update(
        name=other["name"],
        policy=other["policy"],
        split=other["split"],
        seeds=other["seeds"],
        notes=notes,
        task_levels=coverage,
    )
    for key in ("counts", "complete", "cells", "levels", "total"):
        block[key] = part[key]
    return block


def build_report(directory, now=None):
    """The report of an evaluation directory as a JSON-serialisable dict."""
    status = eval_status(directory, now=now)
    spec = status["spec"]
    grid = [(cell["task"], cell["level"]) for cell in status["cells"]]
    setting_metadata = {cell["task"]: cell for cell in status["cells"]}
    report = {
        "schema": SCHEMA,
        "generated_utc": status["generated_utc"],
        "eval": status["path"],
    }
    report.update({key: spec.get(key) for key in SPEC_KEYS})
    report.update(
        skipped=spec.get("skipped", []),
        counts=status["counts"],
        complete=status["complete"],
        finished=status["finished"],
        cells=status["cells"],
        levels=status["levels"],
        total=status["total"],
        episodes=[
            dict(
                {key: row[key] for key in EPISODE_KEYS},
                **(
                    {"single_setting": True, "setting_name": row["setting_name"]}
                    if row.get("single_setting", False)
                    else {}
                ),
            )
            for row in status["episodes"]
        ],
        references={
            label: _reference(status["path"], value, spec, grid, now, setting_metadata)
            for label, value in spec.get("references", {}).items()
        },
    )
    return report


# -- markdown -----------------------------------------------------------------------


def _fixed(value, digits):
    return "–" if value is None else "{:.{}f}".format(value, digits)


def _percent(value):
    return "–" if value is None else "{:.0f}%".format(100 * value)


def _score(aggregate, digits=1):
    """``Score ± SEM``, starred when it is over fewer episodes than planned."""
    if aggregate is None or aggregate["Score"] is None:
        return "–"
    text = _fixed(aggregate["Score"], digits)
    if aggregate["Score_sem"] is not None:
        text += " ± " + _fixed(aggregate["Score_sem"], digits)
    return text + ("" if aggregate["complete"] else " *")


def _others(aggregate):
    """Where the planned episodes that are not valid are."""
    parts = [
        "{} {}".format(aggregate[key], key)
        for key in ("error", "running", "pending")
        if aggregate[key]
    ]
    return ", ".join(parts)


def _count(aggregate):
    text = "{}/{}".format(aggregate["valid"], aggregate["planned"])
    if aggregate["complete"]:
        return text
    return "{} incomplete ({})".format(text, _others(aggregate))


def _numbers(aggregate):
    star = "" if aggregate["complete"] or aggregate["valid"] == 0 else " *"
    parts = aggregate["incidents"]
    return [
        _score(aggregate),
        _fixed(aggregate["P"], 3) + star,
        _fixed(aggregate["Q"], 3) + star,
        _fixed(aggregate["SR"], 3) + star,
        _fixed(aggregate["penalty"], 2) + star,
        _fixed(parts["contact"], 2),
        _fixed(parts["drop"], 2),
        _fixed(parts["retry"], 2),
        _percent(aggregate["protective_stop_rate"]),
        _percent(aggregate["press_rate"]),
        _fixed(aggregate["latency_median_s"], 3),
        _fixed(aggregate["wait_s"], 1),
    ]


def _reference_score(block, key, tasks=None, **match):
    """A reference's Score for one row with its own valid/planned count.

    ``tasks``, on a macro-mean row, is how many tasks this evaluation plans at
    that level. When the reference's mean is over a different number of
    tasks (it misses some, or has no results for them), that number out of
    ``tasks`` follows the count: ``(4/4; 1/2 tasks)``.
    """
    if "error" in block:
        return "n/a"
    found = next(
        (
            item
            for item in block[key]
            if all(
                (item.get(name, False) if name == "single_setting" else item[name])
                == value
                for name, value in match.items()
            )
        ),
        None,
    )
    if found is None:
        return "–"
    count = "{}/{}".format(found["valid"], found["planned"])
    if tasks is not None and found["tasks_with_results"] != tasks:
        count += "; {}/{} tasks".format(found["tasks_with_results"], tasks)
    if found["Score"] is None:
        return "– ({})".format(count)
    return "{} ({})".format(_score(found), count)


def _row(cells):
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def _clock_text(clock):
    """How a served policy's time is charged, in words."""
    if clock["latency"] == "tokens":
        latency = "token clock: {:g} s per model call + output at {:g} tokens/s".format(
            clock["call_overhead_s"], clock["token_rate"]
        )
    else:
        latency = {"wall": "wall-clock latency", "zero": "no latency"}.get(
            clock["latency"]
        ) or "fixed latency {:g} s".format(clock["fixed_latency_s"])
    if clock["replan_after"] is None:
        replan = "new chunk when used up"
    else:
        replan = "new chunk after {} actions".format(clock["replan_after"])
    return "{}, {}, aligned at {}, {} inference".format(
        latency, replan, clock["align"], clock["inference"]
    )


def _policy_line(policy):
    parts = ["kind " + policy["kind"]]
    if policy.get("name"):
        what = "module " if policy["kind"] == "policy" else "XPolicyLab policy "
        parts.append(what + policy["name"])
    if policy.get("action_type"):
        parts.append("action type " + policy["action_type"])
    if policy.get("frequency"):
        parts.append("{} Hz".format(policy["frequency"]))
    if policy.get("camera_size"):
        parts.append("cameras " + policy["camera_size"])
    if policy.get("clock"):
        parts.append(_clock_text(policy["clock"]))
    if policy.get("depth_calibration"):
        parts.append("with depth and camera calibration")
    if policy.get("timeout_scale") not in (None, 1):
        parts.append(
            "time limits x{:g} (not comparable with the tasks' own)".format(
                policy["timeout_scale"]
            )
        )
    if policy.get("checkpoint"):
        parts.append("checkpoint " + policy["checkpoint"])
    return "`{}` ({})".format(policy["id"], ", ".join(parts))


def markdown(report):
    """The report as Markdown: a header, one table per level, what was left out."""
    counts, runtime = report["counts"], report["runtime"]
    references = report["references"]
    commit = (runtime.get("code_commit") or "unknown")[:12]
    state_of_code = {True: "uncommitted changes", False: "clean", None: "state unknown"}
    lines = ["# Evaluation report: {}".format(report["name"]), ""]
    if report["description"]:
        lines += [report["description"], ""]
    lines += [
        "- Policy: " + _policy_line(report["policy"]),
        "- Seeds: split `{}`, {} per task-level from {}; at most {} attempt(s) "
        "per episode".format(
            report["split"],
            report["seeds"]["count"],
            report["seeds"]["first"],
            report["max_attempts"],
        ),
        "- Code: `{}` ({}{})".format(
            commit,
            state_of_code[runtime.get("code_dirty")],
            ", frozen" if runtime.get("frozen") else "",
        ),
        "- Directory: `{}`".format(report["eval"]),
        "- Generated: {}".format(report["generated_utc"]),
        "- Episodes: {planned} planned, {valid} valid ({success} success, "
        "{failed} failed), {error} error, {running} running, {retry} waiting "
        "for a retry, {pending} pending".format(**counts),
    ]
    if report["complete"]:
        lines.append("- Complete: every planned episode is valid.")
    else:
        lines.append(
            "- **INCOMPLETE: {} of {} planned episodes are valid.** Rows marked "
            "`incomplete` and numbers marked `*` are over fewer episodes than "
            "planned and are not results for the whole grid.".format(
                counts["valid"], counts["planned"]
            )
        )
    for label, block in references.items():
        if "error" in block:
            text = "unavailable ({})".format(block["error"])
        else:
            text = "`{}` from `{}`, {}/{} valid{}".format(
                block["policy"]["id"],
                block["reference"],
                block["counts"]["valid"],
                block["counts"]["planned"],
                "".join("; " + note for note in block["notes"]),
            )
        lines.append("- Reference `{}`: {}".format(label, text))
    lines += [
        "",
        "Means are over valid episodes only: those that ran to their own end "
        "under the scorer (success or failed). Episodes that ended in an error "
        "are listed below and never averaged. Score is given with its standard "
        "error. Penalty is the mean of the points lost to lateness; contact, "
        "drop and retry are mean counts per episode and are not scored. A reference Score is followed by "
        "that evaluation's own valid/planned count; every reference number is "
        "over the task-levels of this evaluation only. Protective stop and Hand "
        "press are the shares of episodes with at least one; presses are not "
        "scored. Latency is the median over episodes of each episode's median "
        "request time of the policy (wall seconds, the first request left out) "
        "and Wait the mean simulated seconds the robot waited for it.",
    ]
    header = ["Task", "n valid/planned", "Score", "P", "Q", "SR", "Time penalty"]
    header += ["contact", "drop", "retry", "Protective stop", "Hand press"]
    header += ["Latency s", "Wait s"]
    header += ["{} Score".format(label) for label in references]
    for level in report["levels"]:
        number = level["level"]
        single = level.get("single_setting", False)
        heading = "Single setting" if single else "L{}".format(number)
        lines += ["", "## " + heading, "", _row(header)]
        lines.append(_row(["---"] * 2 + ["---:"] * (len(header) - 2)))
        for cell in report["cells"]:
            if cell["level"] != number or cell.get("single_setting", False) != single:
                continue
            cells = [cell["task"], _count(cell)] + _numbers(cell)
            cells += [
                _reference_score(
                    block,
                    "cells",
                    task=cell["task"],
                    level=number,
                    single_setting=single,
                )
                for block in references.values()
            ]
            lines.append(_row(cells))
        name = "**macro mean** ({}/{} tasks)".format(
            level["tasks_with_results"], level["tasks_planned"]
        )
        cells = [name, _count(level)] + _numbers(level)
        cells += [
            _reference_score(
                block,
                "levels",
                tasks=level["tasks_planned"],
                level=number,
                single_setting=single,
            )
            for block in references.values()
        ]
        lines.append(_row(cells))
    total = report["total"]
    lines += [
        "",
        "## All settings",
        "",
        "Macro mean over the {}/{} task-levels with results: Score {}, P {}, Q {}, "
        "SR {}; {} valid of {} planned episodes{}.".format(
            total["cells_with_results"],
            total["cells_planned"],
            _score(total),
            _fixed(total["P"], 3),
            _fixed(total["Q"], 3),
            _fixed(total["SR"], 3),
            total["valid"],
            total["planned"],
            "" if total["complete"] else " (**incomplete**)",
        ),
    ]
    if total["usage"]:
        lines.append(
            "Policy usage over the {} valid episode(s) that report one: {}.".format(
                total["usage_episodes"],
                ", ".join(
                    "{} {}".format(
                        key, _fixed(value, 4) if isinstance(value, float) else value
                    )
                    for key, value in sorted(total["usage"].items())
                ),
            )
        )
    agents = sorted(
        {
            ", ".join("{} {}".format(k, v) for k, v in sorted(row["agent"].items()))
            for row in report["episodes"]
            if row.get("agent")
        }
    )
    for agent in agents:
        lines.append("Policy reports running: {}.".format(agent))
    for label, block in references.items():
        if "error" not in block:
            lines.append(
                "Reference `{}`: Score {} over {}/{} task-levels, {} valid of {} "
                "planned episodes.".format(
                    label,
                    _score(block["total"]),
                    block["total"]["cells_with_results"],
                    total["cells_planned"],
                    block["total"]["valid"],
                    block["total"]["planned"],
                )
            )
    left_out = [row for row in report["episodes"] if not row["valid"]]
    if left_out or report["skipped"]:
        lines += ["", "## Not in the means", ""]
    by_status = {}
    for row in left_out:
        by_status.setdefault(row["status"], []).append(row)
    for status in ("error", "retry", "running", "pending"):
        rows = by_status.get(status, [])
        if not rows:
            continue
        if status in ("error", "retry"):
            lines.append("{} ({}):".format(status, len(rows)))
            lines.append("")
            for row in rows[:40]:
                lines.append(
                    "- `{}` after {} attempt(s): {}".format(
                        row["id"], row["attempt_count"], row["error"]
                    )
                )
            if len(rows) > 40:
                lines.append("- ... and {} more".format(len(rows) - 40))
            lines.append("")
        else:
            lines += ["{}: {} episode(s).".format(status, len(rows)), ""]
    if report["skipped"]:
        lines.append(
            "Seeds skipped by the plan because their scene did not generate ({}):".format(
                len(report["skipped"])
            )
        )
        lines.append("")
        for row in report["skipped"][:40]:
            lines.append(
                "- {} seed {}: {}".format(
                    _task_level(row), row.get("seed"), row.get("error")
                )
            )
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.eval.report",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("eval_dir", type=Path, help="an evaluation directory")
    parser.add_argument("--output", type=Path, help="write here instead of stdout")
    parser.add_argument(
        "--markdown", action="store_true", help="tables instead of JSON"
    )
    args = parser.parse_args(argv)
    try:
        report = build_report(args.eval_dir)
    except EvalError as error:
        parser.error(str(error))
    if args.markdown:
        text = markdown(report)
    else:
        text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.output is None:
        # Task names and error texts are not ASCII; the terminal's locale may be.
        sys.stdout.buffer.write(text.encode("utf-8"))
        return
    try:
        with open(str(args.output), "x", encoding="utf-8") as stream:
            stream.write(text)
    except FileExistsError:
        parser.error("{} exists; a report is never overwritten".format(args.output))
    except OSError as error:
        parser.error("cannot write {}: {}".format(args.output, error))


if __name__ == "__main__":
    main()
