"""Batch evaluation directory: status rules, claims, aggregates and the report."""

import ast
import errno
import json
import math
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import pytest

from scripts.eval import report, state
from sim_exam import paths
from tests.eval_fixtures import (
    DEAD_WORKER,
    LIVE_WORKER,
    EvalFixture,
    build_root,
    make_spec,
    populate,
    write_json,
)

EVAL_SCRIPTS = paths.REPO_ROOT / "scripts" / "eval"


def rows_by_id(directory, **options):
    return {
        row["id"]: row for row in state.eval_status(directory, **options)["episodes"]
    }


def summary_of(fixture, episode, attempt=1):
    path = fixture.episode_dir(episode, attempt) / "summary.json"
    return path, json.loads(path.read_text(encoding="utf-8"))


# -- the modules themselves ----------------------------------------------------------


def test_host_side_modules_import_nothing_outside_the_standard_library():
    """Everything but the plan runs on a bare host Python 3.9, so no numpy, no sim_exam."""
    checked, offenders = [], []
    for path in sorted(EVAL_SCRIPTS.glob("*.py")):
        if path.name == "plan.py":
            continue
        checked.append(path.name)
        # feature_version rejects syntax that Python 3.9 cannot parse.
        tree = ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module]
            else:
                continue  # a relative import stays inside scripts/eval
            offenders += [
                f"{path.name}:{node.lineno} imports {name}"
                for name in names
                if name.split(".")[0] not in sys.stdlib_module_names
                and not name.startswith("scripts.eval")
            ]
    assert {"state.py", "report.py"} <= set(checked)
    assert not offenders, offenders


# -- eval.json -----------------------------------------------------------------------


def test_an_evaluation_directory_is_created_once_and_read_back(tmp_path):
    spec = make_spec("round-trip", kind="xpolicylab", seeds=2)
    directory = state.create_eval(tmp_path / "evals" / "round-trip", spec)
    assert state.load_spec(directory) == spec
    assert state.find_evals(tmp_path / "evals") == [directory]
    (tmp_path / "evals" / "not-an-eval").mkdir()
    assert state.find_evals(tmp_path / "evals") == [directory]
    before = (directory / "eval.json").read_bytes()
    with pytest.raises(state.EvalError, match="already exists"):
        state.create_eval(directory, make_spec("other", kind="hold"))
    assert (directory / "eval.json").read_bytes() == before
    with pytest.raises(state.EvalError, match="no eval.json"):
        state.eval_status(tmp_path / "evals" / "not-an-eval")


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda spec: spec.update(schema="sim_exam.eval.v0"), "schema"),
        (lambda spec: spec["policy"].update(kind="vla"), "policy.kind"),
        (lambda spec: spec["policy"].update(name=None), "policy.name"),
        (lambda spec: spec["policy"].pop("server"), "policy.server is missing"),
        (lambda spec: spec["policy"].update(camera_size="641x360"), "camera_size"),
        (lambda spec: spec.update(max_attempts=0), "max_attempts"),
        (lambda spec: spec["episodes"].append(dict(spec["episodes"][0])), "repeats"),
        (lambda spec: spec["episodes"][0].update(variant=5), r"episodes\[0\].id"),
        (lambda spec: spec["episodes"][0].update(timeout_s=0), "timeout_s"),
        (lambda spec: spec.pop("runtime"), "runtime"),
        (lambda spec: spec["runtime"].pop("sif"), r"runtime\.sif"),
        (lambda spec: spec["runtime"].update(sif=7), r"runtime\.sif"),
    ],
)
def test_a_plan_that_breaks_the_contract_is_rejected(tmp_path, change, message):
    spec = make_spec("broken", kind="xpolicylab", seeds=2)
    change(spec)
    with pytest.raises(state.EvalError, match=message):
        state.create_eval(tmp_path / "broken", spec)
    assert not (tmp_path / "broken").exists()
    (tmp_path / "written").mkdir()
    (tmp_path / "written" / "eval.json").write_text(json.dumps(spec))
    with pytest.raises(state.EvalError, match=message):
        state.eval_status(tmp_path / "written")


def test_a_half_written_plan_is_not_an_evaluation_yet(tmp_path):
    text = json.dumps(make_spec("partial", kind="hold"))
    (tmp_path / "partial").mkdir()
    (tmp_path / "partial" / "eval.json").write_text(text[: len(text) // 2])
    with pytest.raises(state.EvalError, match="JSONDecodeError"):
        state.eval_status(tmp_path / "partial")
    (tmp_path / "partial" / "eval.json").write_text(text)
    assert state.eval_status(tmp_path / "partial")["counts"]["planned"] == 12


# -- status --------------------------------------------------------------------------


def test_every_state_gets_the_status_the_contract_defines(tmp_path):
    fixture = EvalFixture(
        tmp_path / "eval", kind="xpolicylab", tasks=("P3",), levels=(1,), seeds=10
    )
    (
        success,
        timeout,
        stop,
        error_once,
        error_twice,
        killed,
        lost_once,
        lost_twice,
        running,
        pending,
    ) = fixture.ids()
    fixture.success(success, time_s=20.0)
    fixture.failed(timeout, P=0.3, Q=0.5, contact=1)
    fixture.protective_stop(stop)
    fixture.error(error_once, message="RuntimeError: boom", P=0.3)
    fixture.crashed(error_twice)
    fixture.error(error_twice, 2, message="RuntimeError: boom again")
    fixture.crashed(killed, reason="wall_limit", exit_code=-9)
    fixture.lost(lost_once)
    fixture.lost(lost_twice)
    fixture.lost(lost_twice, 2)
    fixture.running(running)

    status = state.eval_status(fixture.directory)
    json.dumps(status, allow_nan=False)
    rows = {row["id"]: row for row in status["episodes"]}
    assert list(rows) == fixture.ids()
    assert {
        name: (row["status"], row["attempt_status"], row["attempt_count"], row["valid"])
        for name, row in rows.items()
    } == {
        success: ("success", "success", 1, True),
        timeout: ("failed", "failed", 1, True),
        stop: ("failed", "failed", 1, True),
        error_once: ("retry", "error", 1, False),
        error_twice: ("error", "error", 2, False),
        killed: ("retry", "error", 1, False),
        lost_once: ("retry", "lost", 1, False),
        lost_twice: ("error", "lost", 2, False),
        running: ("running", "running", 1, False),
        pending: ("pending", None, 0, False),
    }
    assert status["counts"] == {
        "planned": 10,
        "pending": 1,
        "running": 1,
        "success": 1,
        "failed": 2,
        "retry": 3,
        "error": 2,
        "valid": 3,
        "attempts": 11,
    }
    assert not status["complete"] and not status["finished"]

    row = rows[success]
    assert (row["P"], row["Q"], row["SR"], row["Score"], row["penalty"]) == (
        1.0,
        1.0,
        1,
        100.0,
        0.0,
    )
    assert row["termination_reason"] == "success" and row["error"] is None
    assert row["counts"] == {
        "contact": 0,
        "protective_stop": 0,
        "press": 0,
        "drop": 0,
        "retry": 0,
    }
    assert len(row["scene_hash"]) == 64 and row["policy_id"] == "xpolicylab:ACT"
    assert row["sim_time_s"] == 20.0 and row["wall_time_s"] == 150.0
    assert (row["latency_median_s"], row["latency_p90_s"]) == (0.021, 0.034)
    # A request every 10 actions, and a step's wait for each but the first.
    assert row["wait_s"] == pytest.approx(49 / 25)
    assert (row["worker"], row["slot"], row["exit_code"]) == (LIVE_WORKER, 0, 0)
    assert (fixture.directory / row["dir"] / "summary.json").is_file()
    assert (fixture.directory / row["log"]).is_file()
    # A finished episode's numbers come from its summary, not from live progress.
    assert row["progress"] is None and row["summary"] is True

    assert rows[timeout]["Score"] == pytest.approx(100 * 0.3 * 0.75)
    assert rows[timeout]["termination_reason"] == "timeout"
    assert rows[stop]["termination_reason"] == "protective_stop"
    assert rows[stop]["counts"]["protective_stop"] == 1

    # An error keeps its partial report, but is not valid.
    assert rows[error_once]["error"] == "RuntimeError: boom"
    assert rows[error_once]["P"] == 0.3 and rows[error_once]["summary"] is True
    assert rows[error_twice]["error"] == "RuntimeError: boom again"
    assert [past["status"] for past in rows[error_twice]["history"]] == ["error"]
    assert rows[error_twice]["history"][0]["error"] == "no summary.json"
    assert rows[error_twice]["history"][0]["exit_code"] == 1
    assert rows[killed]["error"] == "wall_limit"
    assert (rows[killed]["result_reason"], rows[killed]["exit_code"]) == (
        "wall_limit",
        -9,
    )
    assert rows[killed]["P"] is None and rows[killed]["summary"] is False
    assert rows[killed]["progress"]["schema"] == "sim_exam.progress.v1"

    assert DEAD_WORKER in rows[lost_once]["error"]
    assert rows[lost_once]["worker"] == DEAD_WORKER
    assert [past["status"] for past in rows[lost_twice]["history"]] == ["lost"]

    live = rows[running]
    assert live["P"] is None and live["Score"] is None
    assert live["progress"]["time_s"] == pytest.approx(0.4 * 60.0)
    assert live["progress"]["finished"] is False
    assert live["worker"] == LIVE_WORKER and live["exit_code"] is None
    assert rows[pending]["dir"] is None and rows[pending]["history"] == []

    workers = {row["worker"]: row for row in status["workers"]}
    assert workers[LIVE_WORKER]["alive"] and not workers[DEAD_WORKER]["alive"]
    assert workers[LIVE_WORKER]["age_s"] < state.ALIVE_S < workers[DEAD_WORKER]["age_s"]
    assert workers[LIVE_WORKER]["slots"][0]["episode"] == running
    assert state.alive_workers(fixture.directory) == {LIVE_WORKER}
    assert state.episode_status(fixture.directory, running)["status"] == "running"
    # The submitted jobs, oldest first; each worker above belongs to one of them.
    assert [sorted(job) for job in status["jobs"]] == [
        ["job", "partition", "submitted_utc"]
    ] * 2
    assert [job["job"] for job in status["jobs"]] == ["22401", "22377"]
    assert {job["job"] for job in status["jobs"]} == {
        worker["job"] for worker in status["workers"]
    }


def test_a_silent_worker_turns_its_running_episode_into_a_lost_attempt(tmp_path):
    fixture = EvalFixture(tmp_path / "eval", kind="hold", tasks=("P3",), levels=(1,))
    episode = fixture.ids()[0]
    fixture.running(episode)
    heartbeat_age = 5.0  # the fixture's live worker wrote its heartbeat 5 s ago
    alive_until = fixture.now + state.ALIVE_S - heartbeat_age
    assert (
        rows_by_id(fixture.directory, now=alive_until - 1)[episode]["status"]
        == "running"
    )
    row = rows_by_id(fixture.directory, now=alive_until + 1)[episode]
    assert (row["status"], row["attempt_status"]) == ("retry", "lost")
    assert LIVE_WORKER in row["error"]
    status = state.eval_status(fixture.directory, now=alive_until + 1)
    assert [worker["alive"] for worker in status["workers"]] == [False]


def test_a_fresh_claim_is_running_before_its_worker_has_written_anything(tmp_path):
    fixture = EvalFixture(tmp_path / "eval", kind="hold", tasks=("P3",), levels=(1,))
    unseen, silent = fixture.ids()[:2]
    # Another NFS client can list a claim directory before the claim.json in it:
    # with nobody to ask, the claim gets as long as a worker has to show life.
    fixture.claim_dir(unseen).mkdir(parents=True)
    claimed = fixture.claim_dir(unseen).stat().st_mtime
    row = rows_by_id(fixture.directory, now=claimed + state.ALIVE_S - 1)[unseen]
    assert (row["status"], row["worker"]) == ("running", None)
    row = rows_by_id(fixture.directory, now=claimed + state.ALIVE_S + 1)[unseen]
    assert (row["status"], row["attempt_status"]) == ("retry", "lost")
    assert "claim.json is missing" in row["error"]
    # A known worker that never wrote a heartbeat only has the claim's grace.
    taken = state.claim_next(fixture.directory, "local-silent-1")
    assert (taken["row"]["id"], taken["attempt"]) == (silent, 1)
    claimed = fixture.claim_dir(silent).stat().st_mtime
    row = rows_by_id(fixture.directory, now=claimed + state.CLAIM_GRACE_S - 1)[silent]
    assert (row["status"], row["worker"]) == ("running", "local-silent-1")
    row = rows_by_id(fixture.directory, now=claimed + state.CLAIM_GRACE_S + 1)[silent]
    assert (row["status"], row["attempt_status"]) == ("retry", "lost")
    assert "local-silent-1 stopped heartbeating" in row["error"]


def test_a_summary_that_appears_or_changes_later_is_read_again(tmp_path):
    fixture = EvalFixture(tmp_path / "eval", kind="hold", tasks=("P3",), levels=(1,))
    episode = fixture.ids()[0]
    fixture.success(episode)
    path, summary = summary_of(fixture, episode)
    hidden = path.with_suffix(".pending")
    # Another NFS client can see result.json before the summary written first.
    path.rename(hidden)
    row = rows_by_id(fixture.directory)[episode]
    assert (row["status"], row["error"]) == ("retry", "no summary.json")
    hidden.rename(path)
    row = rows_by_id(fixture.directory)[episode]
    assert (row["status"], row["Score"]) == ("success", 100.0)
    # A finished attempt is cached; replacing its summary must still be noticed.
    summary["report"].update(SR=0, Score=12.5, termination_reason="timeout")
    write_json(path, summary)
    row = rows_by_id(fixture.directory)[episode]
    assert (row["status"], row["Score"]) == ("failed", 12.5)
    summary["error"] = "RuntimeError: late"
    write_json(path, summary)
    assert rows_by_id(fixture.directory)[episode]["error"] == "RuntimeError: late"


def test_a_status_belongs_to_its_caller(tmp_path):
    fixture = EvalFixture(
        tmp_path / "eval", kind="xpolicylab", tasks=("P3",), levels=(1,)
    )
    done, live, _ = fixture.ids()
    fixture.failed(done, contact=1)
    fixture.running(live)
    status = state.eval_status(fixture.directory, now=fixture.now)
    expected = json.loads(json.dumps(status))
    # Finished attempts are remembered between readings; a reader that decorates
    # what it was given must not find its changes in the next reading.
    rows = {row["id"]: row for row in status["episodes"]}
    status["spec"]["policy"]["id"] = "changed"
    status["spec"]["skipped"].append("changed")
    rows[done]["counts"]["contact"] = 99
    rows[live]["progress"]["P"] = 99
    status["workers"][0]["slots"][0]["episode"] = "changed"
    status["cells"][0]["termination"]["changed"] = 1
    assert state.eval_status(fixture.directory, now=fixture.now) == expected


def test_truncated_and_odd_files_become_error_rows_not_exceptions(tmp_path):
    fixture = EvalFixture(
        tmp_path / "eval", kind="xpolicylab", tasks=("P3",), levels=(1,), seeds=8
    )
    (
        cut,
        no_report,
        wrong_type,
        odd_claim,
        cut_claim,
        cut_live,
        fine,
        not_a_number,
    ) = fixture.ids()
    for episode in (cut, no_report, wrong_type, cut_claim, fine, not_a_number):
        fixture.failed(episode, P=0.3, previews=False)
    path, summary = summary_of(fixture, cut)
    path.write_text(path.read_text()[:200])  # a reader arrived mid-write
    path, summary = summary_of(fixture, no_report)
    del summary["report"]
    write_json(path, summary)
    write_json(summary_of(fixture, wrong_type)[0], ["not", "an", "object"])
    path, summary = summary_of(fixture, not_a_number)
    summary["report"]["Score"] = float("nan")
    write_json(path, summary)
    with (fixture.directory / "slurm" / "jobs.jsonl").open("a") as jobs:
        jobs.write('{"job": "22402", "parti')  # a row that is being appended
    (fixture.directory / "claims").mkdir(exist_ok=True)
    (fixture.directory / "claims" / odd_claim).write_text("not a directory")
    (fixture.claim_dir(cut_claim) / "claim.json").write_text('{"episode": "P3')
    fixture.running(cut_live, previews=False)
    (fixture.episode_dir(cut_live) / "progress.json").write_text('{"schema": ')
    heartbeat = fixture.directory / "workers" / LIVE_WORKER / "heartbeat.json"
    heartbeat.write_text(heartbeat.read_text()[:40])

    status = state.eval_status(fixture.directory)
    json.dumps(status, allow_nan=False)
    rows = {row["id"]: row for row in status["episodes"]}
    assert rows[cut]["attempt_status"] == "error"
    assert "summary.json is unreadable" in rows[cut]["error"]
    assert rows[no_report]["attempt_status"] == "error"
    assert rows[no_report]["error"] == "summary.json has no usable report"
    assert rows[wrong_type]["attempt_status"] == "error"
    assert "summary.json is unreadable" in rows[wrong_type]["error"]
    # NaN is not JSON: the status must stay serialisable, so the file is unreadable.
    assert rows[not_a_number]["attempt_status"] == "error"
    assert "NaN is not JSON" in rows[not_a_number]["error"]
    assert rows[not_a_number]["Score"] is None
    assert [job["job"] for job in status["jobs"]] == ["22401"]
    assert rows[odd_claim]["status"] == "error" and not rows[odd_claim]["valid"]
    assert "NotADirectoryError" in rows[odd_claim]["error"]
    # An unreadable claim does not hide a finished attempt's result.
    assert rows[cut_claim]["status"] == "failed" and rows[cut_claim]["worker"] is None
    # The heartbeat file itself is fresh, so its worker still counts as alive.
    assert rows[cut_live]["status"] == "running" and rows[cut_live]["progress"] is None
    assert rows[fine]["status"] == "failed" and rows[fine]["Score"] == 15.0
    assert (
        status["workers"][0]["alive"] and "unreadable" in status["workers"][0]["error"]
    )
    # None of the odd episodes reaches a mean, and none is handed out again.
    assert status["cells"][0]["valid"] == 2
    assert status["cells"][0]["Score"] == 15.0
    claimed = state.claim_next(fixture.directory, "local-test-1", now=fixture.now + 600)
    assert claimed["row"]["id"] in (cut, no_report, wrong_type)
    assert claimed["attempt"] == 2


# -- aggregates ----------------------------------------------------------------------


@pytest.fixture
def scored(tmp_path):
    """Two tasks, two levels, three seeds, with results that can be averaged by hand."""
    fixture = EvalFixture(
        tmp_path / "scored",
        kind="xpolicylab",
        tasks=("P1", "P3"),
        levels=(1, 2),
        seeds=3,
        max_attempts=1,
    )
    a1, a2, a3 = fixture.ids("P1", 1)
    # 100 = 100 * 1 * 1; 30 = 100 * 0.5 * (0.5 + 0.5 * 0.2): contacts and drops
    # are counted, not scored.
    fixture.success(
        a1, time_s=20.0, wall_time_s=100.0, wall=(0.02, 0.03), previews=False
    )
    fixture.failed(
        a2,
        P=0.5,
        Q=0.2,
        contact=1,
        drop=1,
        wall_time_s=200.0,
        wall=(0.04, 0.05),
        previews=False,
    )
    # An error with a tempting partial report: it must not reach any mean.
    fixture.error(a3, P=0.9, Q=1.0, previews=False)
    b1, b2, b3 = fixture.ids("P3", 1)
    fixture.protective_stop(b1, P=0.3, Q=0.0, time_s=12.0, previews=False)  # 15
    fixture.failed(b2, retry=3, press=2, previews=False)  # 0
    fixture.running(b3, previews=False)
    c1, c2, c3 = fixture.ids("P3", 2)
    fixture.failed(c1, contact=12, previews=False)  # 0
    fixture.lost(c2)
    return fixture


def test_aggregates_average_valid_episodes_and_expose_the_denominator(scored):
    status = state.eval_status(scored.directory)
    cells = {(cell["task"], cell["level"]): cell for cell in status["cells"]}
    assert list(cells) == [("P1", 1), ("P1", 2), ("P3", 1), ("P3", 2)]

    cell = cells[("P1", 1)]
    counts = ("planned", "valid", "success", "failed", "error", "running", "pending")
    assert [cell[key] for key in counts] == [3, 2, 1, 1, 1, 0, 0]
    assert cell["complete"] is False
    assert cell["Score"] == pytest.approx((100 + 30) / 2)
    assert cell["Score_sem"] == pytest.approx(35.0)
    assert (cell["P"], cell["Q"], cell["SR"]) == pytest.approx((0.75, 0.6, 0.5))
    assert cell["penalty"] == 0.0
    assert cell["incidents"] == pytest.approx(
        {"contact": 0.5, "drop": 0.5, "retry": 0.0}
    )
    assert cell["protective_stop_rate"] == 0.0 and cell["press_rate"] == 0.0
    assert cell["termination"] == {"success": 1, "timeout": 1}
    assert cell["sim_time_s"] == pytest.approx((20.0 + 120.0) / 2)
    assert cell["wall_time_s"] == pytest.approx(150.0)
    assert cell["wall_time_total_s"] == pytest.approx(300.0)
    assert cell["latency_median_s"] == pytest.approx(0.03)
    assert cell["latency_p90_s"] == pytest.approx(0.04)
    assert cell["wait_s"] == pytest.approx((49 + 299) / 2 / 25)

    cell = cells[("P3", 1)]
    assert [cell[key] for key in counts] == [3, 2, 0, 2, 0, 1, 0]
    assert cell["Score"] == pytest.approx(15 / 2)
    assert cell["incidents"] == pytest.approx({"contact": 0, "drop": 0, "retry": 1.5})
    assert cell["protective_stop_rate"] == 0.5 and cell["press_rate"] == 0.5
    assert cell["termination"] == {"protective_stop": 1, "timeout": 1}

    cell = cells[("P3", 2)]
    assert [cell[key] for key in counts] == [3, 1, 0, 1, 1, 0, 1]
    assert (cell["Score"], cell["penalty"]) == (0.0, 0.0)
    assert cell["incidents"]["contact"] == 12.0
    assert cell["Score_sem"] is None

    empty = cells[("P1", 2)]
    assert [empty[key] for key in counts] == [3, 0, 0, 0, 0, 0, 3]
    for key in ("Score", "P", "Q", "SR", "penalty", "Score_sem"):
        assert empty[key] is None
    assert empty["incidents"] == {"contact": None, "drop": None, "retry": None}
    assert empty["sim_time_s"] is None and empty["latency_median_s"] is None
    assert empty["protective_stop_rate"] is None and empty["termination"] == {}
    assert empty["press_rate"] is None
    assert empty["wall_time_total_s"] == 0.0

    first, second = status["levels"]
    assert (first["level"], first["tasks_planned"], first["tasks_with_results"]) == (
        1,
        2,
        2,
    )
    assert [first[key] for key in counts] == [6, 4, 1, 3, 1, 1, 0]
    assert first["Score"] == pytest.approx((65.0 + 7.5) / 2)
    assert first["SR"] == pytest.approx(0.25)
    assert first["Score_sem"] == pytest.approx(math.sqrt(35.0**2 + 7.5**2) / 2)
    assert first["protective_stop_rate"] == pytest.approx(0.25)
    assert first["press_rate"] == pytest.approx(0.25)
    assert first["termination"] == {"success": 1, "timeout": 2, "protective_stop": 1}
    assert first["complete"] is False
    # One task has no result at this level: the mean is over the other only.
    assert (second["tasks_planned"], second["tasks_with_results"]) == (2, 1)
    assert [second[key] for key in counts] == [6, 1, 0, 1, 1, 0, 4]
    assert second["Score"] == 0.0 and second["Score_sem"] is None

    total = status["total"]
    assert (total["cells_planned"], total["cells_with_results"]) == (4, 3)
    assert [total[key] for key in counts] == [12, 5, 1, 4, 2, 1, 4]
    assert total["Score"] == pytest.approx((65.0 + 7.5 + 0.0) / 3)
    assert total["wall_time_total_s"] == pytest.approx(
        sum(cell["wall_time_total_s"] for cell in status["cells"])
    )
    assert status["counts"]["valid"] == 5 and status["counts"]["error"] == 2
    assert not status["complete"] and not status["finished"]
    assert "episodes" not in state.eval_status(scored.directory, episodes=False)


def test_policy_reports_are_summed_over_valid_episodes(scored):
    rows = {
        row["id"]: row
        for row in state.eval_status(scored.directory)["episodes"]
        if row["task"] == "P1" and row["level"] == 1
    }
    valid = [row for row in rows.values() if row["valid"]]
    error = next(row for row in rows.values() if row["status"] == "error")
    agent = {"system": "pyrualean", "commit": "abc123", "model": "m", "x": 3}
    for row, tokens in zip(valid, (1000, 2500)):
        (scored.directory / row["dir"] / "policy_report.json").write_text(
            json.dumps(
                {
                    "agent": agent,
                    "usage": {"input_tokens": tokens, "cost_usd": 0.5, "note": "x"},
                }
            )
        )
    # An error's report is not counted, as its numbers are not.
    (scored.directory / error["dir"]).mkdir(parents=True, exist_ok=True)
    (scored.directory / error["dir"] / "policy_report.json").write_text(
        json.dumps({"usage": {"input_tokens": 10**6}})
    )
    status = state.eval_status(scored.directory)
    cell = next(c for c in status["cells"] if (c["task"], c["level"]) == ("P1", 1))
    assert cell["usage"] == {"input_tokens": 3500, "cost_usd": 1.0}
    assert cell["usage_episodes"] == 2
    assert status["total"]["usage"] == {"input_tokens": 3500, "cost_usd": 1.0}
    row = next(r for r in status["episodes"] if r["id"] == valid[0]["id"])
    assert row["agent"] == {
        "system": "pyrualean",
        "commit": "abc123",
        "model": "m",
    }
    other = next(c for c in status["cells"] if (c["task"], c["level"]) == ("P3", 1))
    assert other["usage"] is None and other["usage_episodes"] == 0


def test_an_evaluation_is_complete_only_when_every_episode_is_valid(tmp_path):
    fixture = EvalFixture(tmp_path / "eval", kind="hold", tasks=("P3",), levels=(1,))
    first, second, third = fixture.ids()
    fixture.failed(first)
    fixture.failed(second, drop=1)
    fixture.crashed(third)
    fixture.crashed(third, 2)
    status = state.eval_status(fixture.directory)
    assert status["finished"] and not status["complete"]
    assert status["cells"][0]["complete"] is False
    fixture.spec["max_attempts"] = 3
    write_json(fixture.directory / "eval.json", fixture.spec)
    assert not state.eval_status(fixture.directory)["finished"]
    fixture.failed(third, 3)
    status = state.eval_status(fixture.directory)
    assert status["complete"] and status["finished"]
    assert status["cells"][0]["complete"] and status["levels"][0]["complete"]
    assert status["total"]["Score"] == 0.0


# -- claims --------------------------------------------------------------------------


def drain(directory, worker, start):
    """Claim until nothing is left, like one worker slot; ``start`` lines the slots up."""
    if isinstance(start, float):
        time.sleep(max(0.0, start - time.time()))
    else:
        start.wait()
    taken = []
    while True:
        claimed = state.claim_next(directory, worker, slot=0, gpu="0", port=31000)
        if claimed is None:
            return taken
        taken.append((claimed["row"]["id"], claimed["attempt"]))


@pytest.mark.parametrize("pool", ["threads", "processes"])
def test_concurrent_claims_never_hand_out_the_same_attempt(tmp_path, pool):
    fixture = EvalFixture(
        tmp_path / "eval", kind="hold", tasks=("P1", "P3"), levels=(1, 2), seeds=6
    )
    workers = [f"local-node{index}-{1000 + index}" for index in range(12)]
    if pool == "threads":
        start = threading.Barrier(len(workers))
        with ThreadPoolExecutor(len(workers)) as executor:
            taken = list(
                executor.map(
                    lambda name: drain(fixture.directory, name, start), workers
                )
            )
    else:
        with ProcessPoolExecutor(len(workers)) as executor:
            start = [time.time() + 2.0] * len(workers)
            taken = list(
                executor.map(drain, [fixture.directory] * len(workers), workers, start)
            )
    claims = [claim for worker in taken for claim in worker]
    assert sorted(claims) == sorted((episode, 1) for episode in fixture.ids())
    status = state.eval_status(fixture.directory)
    assert status["counts"]["running"] == status["counts"]["planned"] == 24
    owners = {row["id"]: row["worker"] for row in status["episodes"]}
    for worker, mine in zip(workers, taken):
        assert all(owners[episode] == worker for episode, _ in mine)
    assert state.claim_next(fixture.directory, "local-late-1") is None


def test_concurrent_retries_stay_within_max_attempts(tmp_path):
    fixture = EvalFixture(
        tmp_path / "eval", kind="hold", tasks=("P1", "P3"), levels=(1,), seeds=6
    )
    lost = fixture.ids("P1")
    exhausted, crashed, done = (
        fixture.ids("P3")[:2],
        fixture.ids("P3")[2:4],
        fixture.ids("P3")[4:],
    )
    for episode in lost:
        fixture.lost(episode)
    for episode in exhausted:
        fixture.crashed(episode)
        fixture.crashed(episode, 2)
    for episode in crashed:
        fixture.crashed(episode)
    for episode in done:
        fixture.failed(episode)

    workers = [f"local-node{index}-{2000 + index}" for index in range(12)]
    start = threading.Barrier(len(workers))
    with ThreadPoolExecutor(len(workers)) as executor:
        taken = list(
            executor.map(lambda name: drain(fixture.directory, name, start), workers)
        )
    claims = sorted(claim for worker in taken for claim in worker)
    assert claims == sorted((episode, 2) for episode in lost + crashed)
    attempts = sorted(path.name for path in (fixture.directory / "claims").glob("*/a*"))
    assert set(attempts) == {"a1", "a2"}
    # Second attempts that die too are final: nothing is handed out a third time.
    for episode, attempt in claims:
        state.write_result(
            fixture.directory, episode, attempt, exit_code=1, wall_time_s=1.0
        )
    later = time.time() + 10 * state.SETTLE_S
    assert state.claim_next(fixture.directory, "local-late-1", now=later) is None
    counts = state.eval_status(fixture.directory, now=later)["counts"]
    assert (counts["error"], counts["failed"], counts["retry"]) == (10, 2, 0)


def test_new_episodes_are_claimed_round_robin_before_any_retry(tmp_path):
    fixture = EvalFixture(
        tmp_path / "eval", kind="hold", tasks=("P1", "P3"), levels=(1,), seeds=2
    )
    a_first, a_second, b_first, b_second = fixture.ids()
    assert [row["id"] for row in state.claim_order(fixture.spec)] == [
        a_first,
        b_first,
        a_second,
        b_second,
    ]
    fixture.lost(a_first)
    order = []
    while True:
        claimed = state.claim_next(fixture.directory, "local-test-1")
        if claimed is None:
            break
        order.append((claimed["row"]["id"], claimed["attempt"]))
    assert order == [(b_first, 1), (a_second, 1), (b_second, 1), (a_first, 2)]


def test_a_claim_records_who_runs_what_and_where(tmp_path, monkeypatch):
    fixture = EvalFixture(
        tmp_path / "eval", kind="hold", tasks=("P1", "P3"), levels=(1,), seeds=1
    )
    a1, b3 = fixture.ids()
    monkeypatch.setenv("SLURM_JOB_ID", "22401")
    worker = state.worker_id(host="node09", pid=31337)
    assert worker == "22401-node09-31337"
    monkeypatch.delenv("SLURM_JOB_ID")
    assert state.worker_id(pid=7) == f"local-{state.short_hostname()}-7"

    # A worker with little time left only takes what still fits.
    spec = state.load_spec(fixture.directory)
    limits = {row["id"]: state.wall_limit_s(spec, row) for row in spec["episodes"]}
    assert limits == {a1: 900 + 40 * 120.0, b3: 900 + 40 * 60.0}
    claimed = state.claim_next(
        fixture.directory,
        worker,
        slot=1,
        gpu="0",
        port=31234,
        job="22401",
        host="node09",
        accept=lambda row: state.wall_limit_s(spec, row) <= 3600,
    )
    assert (claimed["row"], claimed["attempt"]) == (fixture.rows[b3], 1)
    assert claimed["output"] == str(fixture.directory / "episodes" / b3 / "a1")
    assert claimed["log"] == str(fixture.directory / "logs" / f"{b3}.a1.log")
    # The episode command wants a new output directory; the log's directory is there.
    assert not (fixture.directory / "episodes" / b3).exists()
    assert (fixture.directory / "logs").is_dir()
    written = json.loads((fixture.claim_dir(b3) / "claim.json").read_text())
    assert written == claimed["claim"]
    assert {key: written[key] for key in written if key != "claimed_utc"} == {
        "episode": b3,
        "attempt": 1,
        "worker": worker,
        "job": "22401",
        "host": "node09",
        "slot": 1,
        "gpu": "0",
        "port": 31234,
    }
    assert state.claim_next(fixture.directory, worker, accept=lambda row: False) is None
    assert (
        state.claim_next(
            fixture.directory,
            worker,
            accept=lambda row: state.wall_limit_s(spec, row) <= 3600,
        )
        is None
    )
    assert rows_by_id(fixture.directory)[a1]["status"] == "pending"


def test_a_claim_whose_files_cannot_be_written_is_not_left_running(
    tmp_path, monkeypatch
):
    fixture = EvalFixture(
        tmp_path / "eval", kind="hold", tasks=("P3",), levels=(1,), seeds=2
    )
    # The log's directory cannot be made: nothing is claimed.
    logs = fixture.directory / "logs"
    logs.write_text("not a directory")
    with pytest.raises(FileExistsError):
        state.claim_next(fixture.directory, "local-test-1")
    assert not any(
        state.attempt_numbers(fixture.directory, episode) for episode in fixture.ids()
    )
    logs.unlink()

    # claim.json cannot be written: the claim gets its result before the error
    # goes on, so it is retried instead of looking taken by a live worker.
    write = state.atomic_json

    def quota(path, value):
        if os.path.basename(str(path)) == "claim.json":
            raise OSError(errno.EDQUOT, "Disk quota exceeded")
        write(path, value)

    monkeypatch.setattr(state, "atomic_json", quota)
    with pytest.raises(OSError, match="quota"):
        state.claim_next(fixture.directory, "local-test-1")
    monkeypatch.undo()
    state.write_heartbeat(
        fixture.directory, {"worker": "local-test-1", "state": "running", "slots": []}
    )
    episodes = state.eval_status(fixture.directory)["episodes"]
    (row,) = [row for row in episodes if row["attempt"]]
    assert (row["status"], row["attempt_count"]) == ("retry", 1)
    assert (row["attempt_status"], row["error"]) == ("error", "launch_failed")
    assert row["result_reason"] == "launch_failed" and row["exit_code"] is None


def test_a_lost_attempt_is_retried_and_the_retry_is_the_result(tmp_path):
    fixture = EvalFixture(
        tmp_path / "eval", kind="hold", tasks=("P3",), levels=(1,), seeds=1
    )
    (episode,) = fixture.ids()
    fixture.lost(episode)
    assert rows_by_id(fixture.directory)[episode]["status"] == "retry"

    state.write_heartbeat(
        fixture.directory, {"worker": "local-retry-1", "state": "running", "slots": []}
    )
    claimed = state.claim_next(fixture.directory, "local-retry-1", slot=0)
    assert (claimed["row"]["id"], claimed["attempt"]) == (episode, 2)
    row = rows_by_id(fixture.directory)[episode]
    assert (row["status"], row["attempt"], row["worker"]) == (
        "running",
        2,
        "local-retry-1",
    )
    assert state.claim_next(fixture.directory, "local-other-2") is None

    # The episode process writes its directory, then the worker records the exit.
    fixture.success(episode, 2, time_s=25.0, result=False)
    record = state.write_result(
        fixture.directory, episode, 2, exit_code=0, wall_time_s=180.5
    )
    assert set(record) == {"exit_code", "wall_time_s", "finished_utc", "reason"}
    assert record["reason"] is None
    with pytest.raises(FileExistsError):
        state.write_result(fixture.directory, episode, 2, exit_code=0, wall_time_s=1.0)
    with pytest.raises(ValueError, match="reason"):
        state.write_result(
            fixture.directory, episode, 1, exit_code=1, wall_time_s=1.0, reason="tired"
        )
    with pytest.raises(FileNotFoundError):
        state.write_result(fixture.directory, episode, 3, exit_code=1, wall_time_s=1.0)

    status = state.eval_status(fixture.directory)
    row = status["episodes"][0]
    assert (row["status"], row["attempt_count"], row["SR"]) == ("success", 2, 1)
    assert (row["exit_code"], row["finished_utc"]) == (0, record["finished_utc"])
    assert [past["status"] for past in row["history"]] == ["lost"]
    assert status["complete"] and status["counts"]["attempts"] == 2
    assert state.claim_next(fixture.directory, "local-other-2") is None


def test_a_crash_is_retried_only_after_its_summary_had_time_to_appear(tmp_path):
    fixture = EvalFixture(
        tmp_path / "eval", kind="hold", tasks=("P3",), levels=(1,), seeds=2
    )
    crashed, failed = fixture.ids()
    for episode in (crashed, failed):
        claimed = state.claim_next(fixture.directory, "local-test-1")
        assert (claimed["row"]["id"], claimed["attempt"]) == (episode, 1)
    state.write_result(
        fixture.directory,
        crashed,
        1,
        exit_code=1,
        wall_time_s=3.0,
        reason="server_died",
    )
    # This one did write a summary with an error: there is nothing to wait for.
    fixture.error(failed, message="RuntimeError: boom")
    row = rows_by_id(fixture.directory)[crashed]
    assert (row["status"], row["error"]) == ("retry", "server_died")
    assert 0 < state.retry_wait_s(fixture.directory) <= state.SETTLE_S + 5
    claimed = state.claim_next(fixture.directory, "local-test-1")
    assert (claimed["row"]["id"], claimed["attempt"]) == (failed, 2)
    assert state.claim_next(fixture.directory, "local-test-1") is None
    later = time.time() + state.SETTLE_S + 5
    assert state.retry_wait_s(fixture.directory, now=later) is None
    claimed = state.claim_next(fixture.directory, "local-test-1", now=later)
    assert (claimed["row"]["id"], claimed["attempt"]) == (crashed, 2)


def test_heartbeats_decide_who_is_alive(tmp_path):
    fixture = EvalFixture(tmp_path / "eval", kind="hold", tasks=("P3",), levels=(1,))
    assert state.read_workers(fixture.directory) == []
    heartbeat = {
        "worker": "22401-node09-31337",
        "job": "22401",
        "host": "node09",
        "pid": 31337,
        "gpu": "0",
        "partition": "gpu",
        "started_utc": state.utc_now(),
        "state": "running",
        "left_s": 12345,
        "slots": [
            {
                "slot": 0,
                "port": 31234,
                "server": "ready",
                "server_pid": 4242,
                "episode": None,
                "attempt": None,
                "episodes_done": 0,
            }
        ],
    }
    written = state.write_heartbeat(fixture.directory, heartbeat)
    path = state.heartbeat_path(fixture.directory, heartbeat["worker"])
    assert (
        path == fixture.directory / "workers" / heartbeat["worker"] / "heartbeat.json"
    )
    assert json.loads(path.read_text()) == written
    assert written == {**heartbeat, "updated_utc": written["updated_utc"]}
    (row,) = state.read_workers(fixture.directory)
    assert row["alive"] and row["age_s"] < 60 and row["slots"] == heartbeat["slots"]
    now = path.stat().st_mtime
    assert state.alive_workers(fixture.directory, now + state.ALIVE_S - 1) == {
        heartbeat["worker"]
    }
    assert state.alive_workers(fixture.directory, now + state.ALIVE_S + 1) == set()
    # A final heartbeat is rewritten in place, never appended.
    state.write_heartbeat(fixture.directory, {**heartbeat, "state": "done"})
    assert [row["state"] for row in state.read_workers(fixture.directory)] == ["done"]
    assert os.listdir(path.parent) == ["heartbeat.json"]


def test_submitted_jobs_are_listed_oldest_first(tmp_path):
    fixture = EvalFixture(tmp_path / "eval", kind="hold", tasks=("P3",), levels=(1,))
    assert state.read_jobs(fixture.directory) == []
    first = state.append_job(fixture.directory, 22401, "gpu")
    assert first == {
        "job": "22401",
        "partition": "gpu",
        "submitted_utc": first["submitted_utc"],
    }
    # Without --partition, Slurm picks its default one.
    second = state.append_job(fixture.directory, "22402", None)
    path = state.jobs_path(fixture.directory)
    assert path == fixture.directory / "slurm" / "jobs.jsonl"
    assert [json.loads(line) for line in path.read_text().splitlines()] == [
        first,
        second,
    ]
    assert state.read_jobs(fixture.directory) == [first, second]
    assert state.eval_status(fixture.directory)["jobs"] == [first, second]


# -- the fixture others build on -----------------------------------------------------


def test_the_demo_tree_shows_every_state_with_real_preview_images(tmp_path):
    from PIL import Image

    result = subprocess.run(
        [
            sys.executable,
            str(paths.REPO_ROOT / "tests/eval_fixtures.py"),
            tmp_path / "root",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    made = json.loads(result.stdout)
    assert sorted(made) == ["hold", "module", "policy"]
    evals = state.find_evals(tmp_path / "root")
    assert [path.name for path in evals] == ["hold-demo", "module-demo", "policy-demo"]
    status = {path.name: state.eval_status(path) for path in evals}
    assert [status[name]["spec"]["policy"]["kind"] for name in sorted(status)] == [
        "hold",
        "policy",
        "xpolicylab",
    ]
    policy = status["policy-demo"]
    assert all(policy["counts"][name] > 0 for name in state.EPISODE_STATUSES)
    # One submitted job has not started: it has no worker yet.
    queued = {job["job"] for job in policy["jobs"]} - {
        worker["job"] for worker in policy["workers"]
    }
    assert queued == {"22455"}
    kinds = {"hold": "hold", "module": "policy"}
    for label, target in policy["spec"]["references"].items():
        other = state.reference_path(policy["path"], target)
        assert state.eval_status(other)["spec"]["policy"]["kind"] == kinds[label]
    assert status["hold-demo"]["complete"]

    def running(name):
        return [row for row in status[name]["episodes"] if row["status"] == "running"]

    # Both policy kinds write previews with their progress (hold: progress only).
    for name in ("module-demo", "policy-demo"):
        assert all(row["progress"]["preview_count"] > 0 for row in running(name))
    preview = evals[2] / running("policy-demo")[0]["dir"] / "preview"
    frames = [
        json.loads(line) for line in (preview / "index.jsonl").read_text().splitlines()
    ]
    assert len(frames) == running("policy-demo")[0]["progress"]["preview_count"]
    # Like the recorder, only mosaics and their index: goals are not previewed.
    assert {path.name for path in preview.iterdir()} == {
        "index.jsonl",
        *(frame["file"] for frame in frames),
    }
    for frame in frames:
        with Image.open(preview / frame["file"]) as image:
            image.load()
            assert (image.format, image.size, image.mode) == ("JPEG", (768, 144), "RGB")
    # The progress bar of the mosaic is drawn where the fixture says it is.
    with Image.open(preview / frames[-1]["file"]) as image:
        assert image.getpixel((2, 140))[0] > 200 and image.getpixel((764, 140))[0] < 80


def test_populate_names_one_episode_per_state(tmp_path):
    fixture = EvalFixture(
        tmp_path / "eval", kind="hold", tasks=("P1", "P3"), levels=(1,), seeds=5
    )
    states = populate(fixture)
    rows = rows_by_id(fixture.directory)
    assert {name: rows[episode]["status"] for name, episode in states.items()} == {
        "success": "success",
        "failed": "failed",
        "protective_stop": "failed",
        "running": "running",
        "retry_lost": "retry",
        "pending": "pending",
        "error": "error",
        "retried": "success",
        "error_wall_limit": "error",
        "retry_error": "retry",
    }
    assert rows[states["retried"]]["attempt_count"] == 2
    assert rows[states["error_wall_limit"]]["error"] == "wall_limit"


# -- the report ----------------------------------------------------------------------


def test_report_joins_the_evaluation_with_its_reference_lines(tmp_path):
    fixtures = build_root(tmp_path / "root", seeds=5)
    directory = fixtures["policy"].directory
    result = report.build_report(directory)
    json.dumps(result, allow_nan=False)
    status = state.eval_status(directory, now=None)
    assert result["schema"] == "sim_exam.eval-report.v1"
    assert result["eval"] == str(directory)
    for key in (
        "name",
        "created_utc",
        "policy",
        "split",
        "seeds",
        "max_attempts",
        "runtime",
    ):
        assert result[key] == fixtures["policy"].spec[key]
    assert result["skipped"] == fixtures["policy"].spec["skipped"]
    assert result["counts"] == status["counts"] and result["complete"] is False
    assert result["cells"] == status["cells"]
    assert result["levels"] == status["levels"] and result["total"] == status["total"]
    assert [row["id"] for row in result["episodes"]] == fixtures["policy"].ids()
    assert {row["status"] for row in result["episodes"]} == set(state.EPISODE_STATUSES)
    valid = [row for row in result["episodes"] if row["valid"]]
    assert all(len(row["scene_hash"]) == 64 and row["dir"] for row in valid)

    assert list(result["references"]) == ["hold", "module"]
    for label, kind in (("hold", "hold"), ("module", "policy")):
        other = state.eval_status(fixtures[label].directory, episodes=False)
        block = result["references"][label]
        assert block["path"] == str(fixtures[label].directory)
        assert block["policy"]["kind"] == kind and block["notes"] == []
        assert block["task_levels"] == {
            "evaluated": 6,
            "covered": 6,
            "missing": [],
            "outside": 0,
        }
        assert block["cells"] == other["cells"] and block["levels"] == other["levels"]
        assert block["total"] == other["total"] and block["counts"] == other["counts"]
    assert result["references"]["hold"]["complete"] is True


def test_report_says_when_a_reference_is_missing_or_not_comparable(tmp_path):
    other = EvalFixture(
        tmp_path / "other", kind="hold", tasks=("P3",), levels=(1,), first_seed=7
    )
    for episode in other.ids():
        other.failed(episode)
    fixture = EvalFixture(
        tmp_path / "eval",
        kind="hold",
        tasks=("P3",),
        levels=(1,),
        references={"hold": "../other", "previous": str(tmp_path / "nowhere")},
    )
    result = report.build_report(fixture.directory)
    assert result["references"]["hold"]["notes"] == ["seeds 7+3 instead of 1000+3"]
    assert "no eval.json" in result["references"]["previous"]["error"]
    text = report.markdown(result)
    assert "Reference `hold`: `hold` from `../other`, 3/3 valid; seeds 7+3" in text
    assert "Reference `previous`: unavailable" in text
    assert (
        "| P3 | 0/3 incomplete (3 pending) | – | – | – | – | – | – | – | – | – |"
        in text
    )
    assert text.count("| n/a |") == 2


def test_a_reference_is_averaged_over_the_evaluated_task_levels_only(tmp_path):
    """Its task-levels outside the evaluation are left out, missing ones are named."""
    policy = EvalFixture(
        tmp_path / "policy",
        kind="hold",
        tasks=("P1", "P3"),
        levels=(1, 2),
        seeds=2,
        references={"hold": "../hold"},
    )
    for episode in policy.ids():
        policy.failed(episode, P=0.2)
    # Covers P1-L1 of the policy's four task-levels; D1-L1 is its own extra.
    hold = EvalFixture(
        tmp_path / "hold", kind="hold", tasks=("P1", "D1"), levels=(1,), seeds=2
    )
    for episode in hold.ids("P1", 1):
        hold.failed(episode)
    for episode in hold.ids("D1", 1):
        hold.success(episode)
    own = state.eval_status(hold.directory)
    assert own["total"]["Score"] > 0.0 and own["counts"]["planned"] == 4

    block = report.build_report(policy.directory)["references"]["hold"]
    assert block["task_levels"] == {
        "evaluated": 4,
        "covered": 1,
        "missing": [
            {"task": "P1", "level": 2},
            {"task": "P3", "level": 1},
            {"task": "P3", "level": 2},
        ],
        "outside": 1,
    }
    note = "covers 1 of the 4 task-levels evaluated here (not P1-L2, P3-L1, P3-L2)"
    assert block["notes"] == [note]
    assert block["cells"] == [cell for cell in own["cells"] if cell["task"] == "P1"]
    [level] = block["levels"]
    assert (level["level"], level["tasks_planned"], level["Score"]) == (1, 1, 0.0)
    assert (block["total"]["cells_planned"], block["total"]["Score"]) == (1, 0.0)
    assert block["counts"]["planned"] == block["counts"]["valid"] == 2
    assert block["complete"] is True

    text = report.markdown(report.build_report(policy.directory))
    assert f"- Reference `hold`: `hold` from `../hold`, 2/2 valid; {note}" in text
    lines = text.splitlines()
    first, second = lines.index("## L1"), lines.index("## L2")
    assert lines[first + 4].endswith("| 0.0 ± 0.0 (2/2) |")  # P1
    assert lines[first + 5].endswith("| – |")  # P3
    assert lines[first + 6].startswith("| **macro mean** (2/2 tasks) | 4/4 | 10.0")
    assert lines[first + 6].endswith("| 0.0 ± 0.0 (2/2; 1/2 tasks) |")
    assert lines[second + 6].startswith("| **macro mean**")
    assert lines[second + 6].endswith("| – |")
    assert (
        "Reference `hold`: Score 0.0 ± 0.0 over 1/4 task-levels, 2 valid of 2 "
        "planned episodes." in text
    )


def test_markdown_marks_incomplete_cells_and_lists_what_is_left_out(scored, tmp_path):
    reference = EvalFixture(
        tmp_path / "hold", kind="hold", tasks=("P1", "P3"), levels=(1, 2), seeds=3
    )
    for episode in reference.ids():
        reference.failed(episode, drop=1 if episode.startswith("P3-L1") else 0)
    scored.spec["references"] = {"hold": "../hold"}
    write_json(scored.directory / "eval.json", scored.spec)
    text = report.markdown(report.build_report(scored.directory))
    lines = text.splitlines()

    assert "**INCOMPLETE: 5 of 12 planned episodes are valid.**" in text
    header = (
        "| Task | n valid/planned | Score | P | Q | SR | Time penalty | contact | drop "
        "| retry | Protective stop | Hand press | Latency s | Wait s | hold Score |"
    )
    first, second = lines.index("## L1"), lines.index("## L2")
    assert lines[first + 2] == header and lines[second + 2] == header
    assert lines[first + 4 : first + 7] == [
        "| P1 | 2/3 incomplete (1 error) | 65.0 ± 35.0 * | 0.750 * | 0.600 * | 0.500 * "
        "| 0.00 * | 0.50 | 0.50 | 0.00 | 0% | 0% | 0.030 | 7.0 | 0.0 ± 0.0 (3/3) |",
        "| P3 | 2/3 incomplete (1 running) | 7.5 ± 7.5 * | 0.150 * | 0.000 * | 0.000 * "
        "| 0.00 * | 0.00 | 0.00 | 1.50 | 50% | 50% | 0.021 | 3.6 | 0.0 ± 0.0 (3/3) |",
        "| **macro mean** (2/2 tasks) | 4/6 incomplete (1 error, 1 running) "
        "| 36.2 ± 17.9 * | 0.450 * | 0.300 * | 0.250 * | 0.00 * | 0.25 | 0.25 | 0.75 "
        "| 25% | 25% | 0.026 | 5.3 | 0.0 ± 0.0 (6/6) |",
    ]
    assert lines[second + 4 : second + 7] == [
        "| P1 | 0/3 incomplete (3 pending) | – | – | – | – | – | – | – | – | – | – "
        "| – | – | 0.0 ± 0.0 (3/3) |",
        "| P3 | 1/3 incomplete (1 error, 1 pending) | 0.0 * | 0.000 * | 0.000 * "
        "| 0.000 * | 0.00 * | 12.00 | 0.00 | 0.00 | 0% | 0% | 0.021 | 15.0 "
        "| 0.0 ± 0.0 (3/3) |",
        "| **macro mean** (1/2 tasks) | 1/6 incomplete (1 error, 4 pending) | 0.0 * "
        "| 0.000 * | 0.000 * | 0.000 * | 0.00 * | 12.00 | 0.00 | 0.00 | 0% | 0% "
        "| 0.021 | 15.0 | 0.0 ± 0.0 (6/6) |",
    ]
    assert "Macro mean over the 3/4 task-levels with results: Score 24.2" in text
    assert "5 valid of 12 planned episodes (**incomplete**)" in text
    left_out = text[text.index("## Not in the means") :]
    error, lost = scored.ids("P1", 1)[2], scored.ids("P3", 2)[1]
    assert (
        f"- `{error}` after 1 attempt(s): ValueError: The policy returned" in left_out
    )
    assert f"- `{lost}` after 1 attempt(s): lost: worker {DEAD_WORKER}" in left_out
    assert "running: 1 episode(s)." in left_out and "pending: 4 episode(s)." in left_out

    complete = report.markdown(report.build_report(reference.directory))
    assert "- Complete: every planned episode is valid." in complete
    # The directory line carries pytest's own path, which is named after this test.
    marks = "\n".join(
        line for line in complete.splitlines() if not line.startswith("- Directory:")
    )
    assert "incomplete" not in marks.lower() and " * |" not in marks
    assert "## Not in the means" not in complete
    assert "| P1 | 3/3 | 0.0 ± 0.0 | 0.000 | 0.000 | 0.000 | 0.00 |" in complete
    # The baseline asks nothing of a policy: no latency, no wait.
    assert "| 0% | 0% | – | – |" in complete
    assert (
        "wall-clock latency, new chunk when used up, aligned at start, local "
        "inference" in text
    )


def test_a_reference_on_another_clock_says_so(tmp_path):
    wall, zero = (
        EvalFixture(
            tmp_path / name, kind="xpolicylab", tasks=("P1",), levels=(1,), seeds=1
        )
        for name in ("wall", "zero")
    )
    zero.spec["policy"]["clock"]["latency"] = "zero"
    write_json(zero.directory / "eval.json", zero.spec)
    wall.spec["references"] = {"zero": "../zero"}
    write_json(wall.directory / "eval.json", wall.spec)
    block = report.build_report(wall.directory)["references"]["zero"]
    assert block["notes"] == [
        "clock no latency, new chunk when used up, aligned at start, local "
        "inference instead of wall-clock latency, new chunk when used up, "
        "aligned at start, local inference"
    ]


def test_a_plan_from_before_the_clock_is_read_on_the_paused_clock(tmp_path):
    wall, paused, hold = (
        EvalFixture(tmp_path / name, kind=kind, tasks=("P1",), levels=(1,), seeds=1)
        for name, kind in (
            ("wall", "xpolicylab"),
            ("paused", "xpolicylab"),
            ("hold", "hold"),
        )
    )
    for fixture in (paused, hold):
        del fixture.spec["policy"]["clock"]
        write_json(fixture.directory / "eval.json", fixture.spec)
    assert state.load_spec(paused.directory)["policy"]["clock"] == {
        "latency": "zero",
        "fixed_latency_s": None,
        "replan_after": None,
        "align": "start",
        "inference": "local",
        "token_rate": None,
        "call_overhead_s": None,
    }
    assert state.load_spec(hold.directory)["policy"]["clock"] is None
    # Its file stays as it is, and a new plan must say its clock.
    assert "clock" not in json.loads((paused.directory / "eval.json").read_text())
    with pytest.raises(state.EvalError, match="policy.clock is missing"):
        state.create_eval(tmp_path / "new", paused.spec)
    wall.spec["references"] = {"paused": "../paused"}
    write_json(wall.directory / "eval.json", wall.spec)
    block = report.build_report(wall.directory)["references"]["paused"]
    assert block["notes"] == [
        "clock no latency, new chunk when used up, aligned at start, local "
        "inference instead of wall-clock latency, new chunk when used up, "
        "aligned at start, local inference"
    ]


def test_a_plan_from_before_depth_calibration_is_read_without_it(tmp_path):
    served, hold = (
        EvalFixture(tmp_path / kind, kind=kind, tasks=("P1",), levels=(1,), seeds=1)
        for kind in ("xpolicylab", "hold")
    )
    for fixture in (served, hold):
        del fixture.spec["policy"]["depth_calibration"]
        write_json(fixture.directory / "eval.json", fixture.spec)
    assert state.load_spec(served.directory)["policy"]["depth_calibration"] is False
    assert state.load_spec(hold.directory)["policy"]["depth_calibration"] is None
    with pytest.raises(state.EvalError, match="policy.depth_calibration is missing"):
        state.create_eval(tmp_path / "new", served.spec)


def test_a_clock_from_before_the_token_clock_is_read_without_it(tmp_path):
    fixture = EvalFixture(
        tmp_path / "eval", kind="xpolicylab", tasks=("P1",), levels=(1,), seeds=1
    )
    for key in ("token_rate", "call_overhead_s"):
        del fixture.spec["policy"]["clock"][key]
    write_json(fixture.directory / "eval.json", fixture.spec)
    clock = state.load_spec(fixture.directory)["policy"]["clock"]
    assert (clock["token_rate"], clock["call_overhead_s"]) == (None, None)
    with pytest.raises(state.EvalError, match="token_rate"):
        state.create_eval(tmp_path / "new", fixture.spec)
    tokens = make_spec("tokens", "xpolicylab", tasks=("P1",), levels=(1,), seeds=1)
    tokens["policy"]["clock"].update(latency="tokens", token_rate=50, call_overhead_s=2)
    # Its time is not measured: episodes may share a GPU.
    assert state.slot_limit(state.validate_spec(tokens)) is None
    tokens["policy"]["clock"]["token_rate"] = 0
    with pytest.raises(state.EvalError, match="token_rate"):
        state.validate_spec(tokens)


def test_a_clock_from_before_inference_is_read_as_local(tmp_path):
    fixture = EvalFixture(
        tmp_path / "eval", kind="xpolicylab", tasks=("P1",), levels=(1,), seeds=1
    )
    del fixture.spec["policy"]["clock"]["inference"]
    del fixture.spec["policy"]["server"]["gpu"]
    write_json(fixture.directory / "eval.json", fixture.spec)
    spec = state.load_spec(fixture.directory)
    assert spec["policy"]["clock"]["inference"] == "local"
    assert state.slot_limit(spec) == 1
    # Its server ran on the worker's one GPU.
    assert spec["policy"]["server"]["gpu"] == "shared"
    assert state.job_gpus(spec) == 1
    # The file stays as it is, and a new plan must say where the policy computes.
    saved = json.loads((fixture.directory / "eval.json").read_text())
    assert "inference" not in saved["policy"]["clock"]
    with pytest.raises(state.EvalError, match=r"inference: local\|remote"):
        state.create_eval(tmp_path / "new", fixture.spec)
    with pytest.raises(state.EvalError, match="policy.clock must be"):
        state.validate_spec(
            {
                **saved,
                "policy": {
                    **saved["policy"],
                    "clock": {**saved["policy"]["clock"], "inference": "cloud"},
                },
            }
        )


@pytest.mark.parametrize(
    ("latency", "inference", "limit"),
    [("wall", "local", 1), ("wall", "remote", None), ("zero", "local", None)],
)
def test_only_a_measured_policy_next_to_the_simulation_runs_alone(
    latency, inference, limit
):
    # A policy computing elsewhere is not slowed down by a second episode on
    # the GPU, and one whose time is not measured cannot be.
    spec = make_spec("slots", "xpolicylab", tasks=("P1",), levels=(1,), seeds=1)
    spec["policy"]["clock"].update(latency=latency, inference=inference)
    assert state.slot_limit(state.validate_spec(spec)) == limit
    hold = make_spec("hold", "hold", tasks=("P1",), levels=(1,))
    assert state.slot_limit(hold) is None


def test_report_command_writes_json_or_markdown_and_never_overwrites(tmp_path):
    fixtures = build_root(tmp_path / "root", seeds=2)
    directory = fixtures["policy"].directory

    def run(*arguments):
        return subprocess.run(
            [sys.executable, "-m", "scripts.eval.report", directory, *arguments],
            cwd=paths.REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    printed = run()
    assert printed.returncode == 0, printed.stderr
    assert json.loads(printed.stdout)["schema"] == "sim_exam.eval-report.v1"
    output = tmp_path / "report.json"
    written = run("--output", output)
    assert written.returncode == 0 and written.stdout == ""
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["cells"] == json.loads(printed.stdout)["cells"]
    again = run("--output", output, "--markdown")
    assert again.returncode == 2 and "never overwritten" in again.stderr
    assert json.loads(output.read_text(encoding="utf-8")) == saved
    nowhere = run("--output", tmp_path / "nowhere" / "report.json")
    assert nowhere.returncode == 2 and "cannot write" in nowhere.stderr
    tables = run("--markdown")
    assert tables.returncode == 0, tables.stderr
    assert tables.stdout.startswith("# Evaluation report: policy-demo\n")
    assert "## L1" in tables.stdout and "| hold Score | module Score |" in tables.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "scripts.eval.report", tmp_path / "nowhere"],
        cwd=paths.REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert missing.returncode == 2 and "no eval.json" in missing.stderr
