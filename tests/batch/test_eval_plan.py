"""Planning a batch evaluation: the seed table and ``eval.json`` from real scenes."""

import json
import os
import subprocess
import sys

import pytest

from scripts.eval import plan, state
from sim_exam import paths
from sim_exam.episodes import provenance
from sim_exam.tasks import registry
from tests.scene_cache import generate_scene


@pytest.fixture
def run_plan(tmp_path):
    """Run the plan command; ``run_plan.python`` is the episodes' Python it records."""
    wrapper = tmp_path / "bin" / "python"
    wrapper.parent.mkdir()
    wrapper.write_text("#!/bin/sh\n")

    def run(*arguments, python=wrapper, env=None):
        command = [sys.executable, "-m", "scripts.eval.plan", *map(str, arguments)]
        if python is not None:
            command += ["--python", str(python)]
        return subprocess.run(
            command,
            cwd=paths.REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=900,
            env=env,
        )

    run.python = wrapper
    return run


@pytest.mark.parametrize("source", ["explicit", "environment", "container", "local"])
def test_plan_pins_the_image_and_resolves_its_mutable_alias(tmp_path, run_plan, source):
    image = tmp_path / "fixed.sif"
    image.write_text("image")
    other = tmp_path / "other.sif"
    other.write_text("another image")
    alias = tmp_path / "latest.sif"
    alias.symlink_to(image)
    environment = os.environ.copy()
    for name in ("SIM_EXAM_SIF", "APPTAINER_CONTAINER"):
        environment.pop(name, None)
    extra = []
    if source == "explicit":
        extra = ["--sif", alias]
        environment["SIM_EXAM_SIF"] = str(other)
    elif source == "environment":
        environment["SIM_EXAM_SIF"] = str(alias)
        environment["APPTAINER_CONTAINER"] = str(other)
    elif source == "container":
        environment["APPTAINER_CONTAINER"] = str(alias)
    directory = tmp_path / "evaluation"
    done = run_plan(
        directory,
        "--policy-kind",
        "hold",
        "--policy-id",
        "image-test",
        "--tasks",
        "example",
        "--levels",
        "1",
        "--seeds",
        "1",
        *extra,
        env=environment,
    )
    assert done.returncode == 0, done.stderr
    alias.unlink()
    alias.symlink_to(other)
    assert state.load_spec(directory)["runtime"]["sif"] == (
        None if source == "local" else str(image)
    )


def test_plan_records_the_scenes_generate_scene_draws(tmp_path, run_plan):
    directory = tmp_path / "evals" / "hold-example"
    done = run_plan(
        directory,
        "--policy-kind",
        "hold",
        "--policy-id",
        "hold-baseline",
        "--tasks",
        "example",
        "--levels",
        "1,3",
        "--seeds",
        "3",
        "--description",
        "plan test",
    )
    assert done.returncode == 0, done.stderr
    summary = json.loads(done.stdout.splitlines()[-1])
    assert summary["eval"] == str(directory)
    assert (summary["episodes"], summary["task_levels"], summary["skipped"]) == (
        6,
        2,
        0,
    )
    assert summary["short"] == []

    spec = state.load_spec(directory)
    assert json.loads((directory / "eval.json").read_text(encoding="utf-8")) == spec
    assert (spec["name"], spec["description"]) == ("hold-example", "plan test")
    assert spec["policy"] == {
        "kind": "hold",
        "id": "hold-baseline",
        "name": None,
        "action_type": None,
        "frequency": 10,
        "camera_size": None,
        "preview_period_s": None,
        "depth_calibration": None,
        "timeout_scale": None,
        "start_pose": None,
        "checkpoint": None,
        "server": None,
        "clock": None,
    }
    assert (spec["split"], spec["seeds"]) == ("test", {"first": 1000, "count": 3})
    assert (spec["max_attempts"], spec["wall_limit"]) == (
        2,
        {"base_s": 1800, "per_sim_s": 80},
    )
    assert (spec["references"], spec["skipped"]) == ({}, [])
    runtime = spec["runtime"]
    assert runtime["code"] == str(paths.REPO_ROOT)
    # Frozen code (scripts/freeze-code.sh) says so with this file.
    assert runtime["frozen"] is (paths.REPO_ROOT / "FROZEN.json").is_file()
    assert runtime["python"] == str(run_plan.python)
    repository = provenance.repository(paths.REPO_ROOT)
    assert (runtime["code_commit"], runtime["code_dirty"]) == (
        repository["commit"],
        repository["dirty"],
    )
    assert runtime["xpolicylab"] is None

    assert [(row["level"], row["seed"]) for row in spec["episodes"]] == [
        (level, seed) for level in (1, 3) for seed in (1000, 1001, 1002)
    ]
    for row in spec["episodes"]:
        scene = generate_scene("example", row["level"], row["seed"], split="test")
        assert row["variant"] == scene.selected_goal
        assert row["id"] == f"example-L{row['level']}-s{row['seed']}-v{row['variant']}"
        assert row["timeout_s"] == scene.config["limits"]["timeout_s"]
        assert row["bonus_s"] == scene.config["limits"]["bonus_s"]
        assert row["time_mode"] == scene.config["time_mode"]
        assert row["goal_count"] == len(scene.goals)
        assert set(row) == set(state.PLAN_KEYS)
    # Both goals occur, so the recorded variant is the draw and not a constant.
    assert {
        generate_scene("example", 1, seed, split="test").selected_goal
        for seed in range(1000, 1016)
    } == {0, 1}
    # The plan is usable as it is: every episode can be claimed.
    claimed = state.claim_next(directory, "local-test-1")
    assert claimed["row"] == spec["episodes"][0]
    assert state.eval_status(directory)["counts"]["planned"] == 6

    # A plan is made once.
    before = (directory / "eval.json").read_bytes()
    again = run_plan(
        directory,
        "--policy-kind",
        "hold",
        "--policy-id",
        "x",
        "--tasks",
        "example",
        "--seeds",
        "1",
    )
    assert again.returncode == 2 and "already exists" in again.stderr
    assert (directory / "eval.json").read_bytes() == before


def test_plan_starts_at_the_first_seed_of_the_chosen_split(tmp_path, run_plan):
    directory = tmp_path / "train"
    # The episodes may run from another checkout, e.g. a frozen copy of a commit.
    code = tmp_path / "code"
    (code / "sim_exam").mkdir(parents=True)
    (code / "sim_exam" / "__main__.py").write_text("")
    (code / "FROZEN.json").write_text("{}")
    done = run_plan(
        directory,
        "--policy-kind",
        "hold",
        "--policy-id",
        "hold",
        "--tasks",
        "example",
        "--levels",
        "2",
        "--seeds",
        "2",
        "--first-seed",
        "7",
        "--split",
        "train",
        "--frequency",
        "25",
        "--max-attempts",
        "1",
        "--wall-base",
        "600",
        "--wall-per-sim",
        "12.5",
        "--name",
        "hold train",
        "--code",
        code,
    )
    assert done.returncode == 0, done.stderr
    spec = state.load_spec(directory)
    assert (spec["name"], spec["split"]) == ("hold train", "train")
    assert (spec["runtime"]["code"], spec["runtime"]["frozen"]) == (str(code), True)
    assert spec["seeds"] == {"first": 7, "count": 2}
    assert spec["policy"]["frequency"] == 25
    assert (spec["max_attempts"], spec["wall_limit"]) == (
        1,
        {"base_s": 600, "per_sim_s": 12.5},
    )
    assert [row["seed"] for row in spec["episodes"]] == [7, 8]
    for row in spec["episodes"]:
        scene = generate_scene("example", 2, row["seed"], split="train")
        assert row["variant"] == scene.selected_goal


def test_plan_for_a_served_policy_records_how_to_run_it(tmp_path, run_plan):
    xpolicylab = tmp_path / "XPolicyLab"
    (xpolicylab / "policy" / "Tiny").mkdir(parents=True)
    (xpolicylab / "policy" / "Tiny" / "deploy.py").write_text("")
    renderer = tmp_path / "renderer"
    renderer.mkdir()
    site = tmp_path / "site"
    site.mkdir()
    directory = tmp_path / "evals" / "tiny"
    common = [
        "--policy-kind",
        "xpolicylab",
        "--policy-id",
        "Tiny@untrained",
        "--tasks",
        "example",
        "--levels",
        "1",
        "--seeds",
        "1",
        "--xpolicylab",
        xpolicylab,
        "--renderer",
        renderer,
        "--client-pythonpath",
        site,
    ]
    missing = run_plan(directory, *common, "--policy-name", "Absent")
    assert missing.returncode == 2 and "no XPolicyLab policy Absent" in missing.stderr
    # A size the episode command refuses would fail every attempt of the plan.
    odd = run_plan(
        directory, *common, "--policy-name", "Tiny", "--camera-size", "641x360"
    )
    assert odd.returncode == 2 and "policy.camera_size" in odd.stderr
    slow = run_plan(directory, *common, "--policy-name", "Tiny", "--latency", "-1")
    assert slow.returncode == 2 and "--latency" in slow.stderr
    alone = run_plan(directory, *common, "--policy-name", "Tiny", "--server-gpu", "own")
    assert (
        alone.returncode == 2 and "--server-gpu needs --server-command" in alone.stderr
    )
    for text in ("tokens:50", "tokens:0,2"):
        bad = run_plan(directory, *common, "--policy-name", "Tiny", "--latency", text)
        assert bad.returncode == 2 and "--latency" in bad.stderr
    assert not directory.exists()
    done = run_plan(
        directory,
        *common,
        "--policy-name",
        "Tiny",
        "--action-type",
        "ee",
        "--camera-size",
        "640x360",
        "--depth-calibration",
        "--checkpoint",
        "untrained",
        "--server-command",
        "serve.sh {port} {slot}",
        "--server-gpu",
        "own",
        "--latency",
        "0.25",
        "--timeout-scale",
        "2",
        "--start-pose",
        "ready",
        "--replan-after",
        "20",
        "--inference",
        "remote",
        "--reference",
        f"hold={tmp_path / 'evals' / 'hold'}",
        f"previous={tmp_path / 'elsewhere' / 'previous'}",
    )
    assert done.returncode == 0, done.stderr
    spec = state.load_spec(directory)
    assert spec["policy"] == {
        "kind": "xpolicylab",
        "id": "Tiny@untrained",
        "name": "Tiny",
        "action_type": "ee",
        "frequency": 25,
        "camera_size": "640x360",
        "preview_period_s": 2,
        "depth_calibration": True,
        "timeout_scale": 2,
        "start_pose": "ready",
        "checkpoint": "untrained",
        "server": {
            "command": "serve.sh {port} {slot}",
            "ready_timeout_s": 900,
            "gpu": "own",
        },
        # Asked early, a new chunk skips what was planned for times past.
        "clock": {
            "latency": "fixed",
            "fixed_latency_s": 0.25,
            "replan_after": 20,
            "align": "time",
            "inference": "remote",
            "token_rate": None,
            "call_overhead_s": None,
        },
    }
    assert spec["runtime"]["xpolicylab"] == str(xpolicylab)
    assert spec["runtime"]["renderer"] == str(renderer)
    assert spec["runtime"]["client_pythonpath"] == str(site)
    # Every episode's time limit is doubled, and with it its wall limit.
    (row,) = spec["episodes"]
    scene = generate_scene("example", 1, row["seed"], split="test")
    assert row["timeout_s"] == 2 * scene.config["limits"]["timeout_s"]
    # A sibling is recorded relative to the evaluation directory, so the pair can move.
    assert spec["references"] == {
        "hold": "../hold",
        "previous": str(tmp_path / "elsewhere" / "previous"),
    }
    assert state.reference_path(directory, "../hold") == tmp_path / "evals" / "hold"
    # Neither reference is planned yet: the plan says so instead of failing.
    for label in ("hold", "previous"):
        assert f"reference {label}: " in done.stderr
    assert done.stderr.count("has no eval.json yet") == 2


@pytest.mark.parametrize(
    "arguments,message",
    [
        (["--policy-kind", "hold", "--tasks", "nope"], "--tasks takes all or distinct"),
        (["--policy-kind", "hold", "--tasks", "example,example"], "--tasks takes"),
        (["--policy-kind", "hold", "--tasks", "example", "--levels", "4"], "--levels"),
        (["--policy-kind", "hold", "--tasks", "example", "--seeds", "0"], "--seeds"),
        (
            ["--policy-kind", "hold", "--tasks", "example", "--policy-name", "ACT"],
            "--policy-name apply to --policy-kind xpolicylab only",
        ),
        (
            ["--policy-kind", "hold", "--tasks", "example", "--latency", "wall"],
            "--latency apply to --policy-kind xpolicylab only",
        ),
        (
            ["--policy-kind", "hold", "--tasks", "example", "--inference", "remote"],
            "--inference apply to --policy-kind xpolicylab only",
        ),
        (
            ["--policy-kind", "hold", "--tasks", "example", "--frequency", "7"],
            "--frequency 7: example L1: ",
        ),
        (["--policy-kind", "xpolicylab", "--tasks", "example"], "needs --policy-name"),
        (["--policy-kind", "policy", "--tasks", "example"], "needs --policy-module"),
        (
            ["--policy-kind", "policy", "--tasks", "example"]
            + ["--policy-module", "examples/hold_policy.py"],
            "--policy-module takes a module name",
        ),
        (
            ["--policy-kind", "policy", "--tasks", "example"]
            + ["--policy-module", "examples.hold_policy", "--frequency", "10"],
            "--frequency does not apply",
        ),
        (
            ["--policy-kind", "hold", "--tasks", "example"]
            + ["--policy-module", "examples.hold_policy"],
            "--policy-module applies to --policy-kind policy only",
        ),
        (
            ["--policy-kind", "hold", "--tasks", "example", "--reference", "hold"],
            "--reference takes LABEL=DIR",
        ),
        (
            ["--policy-kind", "hold", "--tasks", "example", "--code", "/nowhere"],
            "--code /nowhere is not a RoboShadow checkout",
        ),
    ],
)
def test_plan_rejects_bad_arguments_before_creating_anything(
    tmp_path, run_plan, arguments, message
):
    directory = tmp_path / "evals" / "bad"
    base = ["--policy-id", "x", "--levels", "1", "--seeds", "1"]
    result = run_plan(directory, *base, *arguments)
    assert result.returncode == 2, result.stdout
    assert message in result.stderr
    assert not (tmp_path / "evals").exists()


def test_all_means_the_benchmark_tasks_and_a_policy_module_runs_every_level(
    tmp_path, run_plan
):
    benchmark = sorted(task.id for task in registry().values() if task.benchmark)
    assert plan.benchmark_tasks() == benchmark
    assert "example" not in benchmark and "example" in registry()

    renderer = tmp_path / "renderer"
    renderer.mkdir()
    directory = tmp_path / "module"
    done = run_plan(
        directory,
        "--policy-kind",
        "policy",
        "--policy-id",
        "hold-module",
        "--policy-module",
        "examples.hold_policy",
        "--camera-size",
        "320x180",
        "--renderer",
        renderer,
        "--tasks",
        "all",
        "--seeds",
        "1",
    )
    assert done.returncode == 0, done.stderr
    spec = state.load_spec(directory)
    # The module sets its own action mode and frequency when it runs.
    assert spec["policy"] == {
        "kind": "policy",
        "id": "hold-module",
        "name": "examples.hold_policy",
        "action_type": None,
        "frequency": None,
        "camera_size": "320x180",
        "preview_period_s": None,
        "depth_calibration": None,
        "timeout_scale": None,
        "start_pose": None,
        "checkpoint": None,
        "server": None,
        "clock": None,
    }
    assert spec["runtime"]["xpolicylab"] is None
    assert spec["runtime"]["renderer"] == str(renderer)
    cells = [(row["task"], row["level"]) for row in spec["episodes"]]
    assert cells == [
        (task, level)
        for task in benchmark
        for level in ((1,) if registry()[task].single_setting else (1, 2, 3))
    ]
    for row in spec["episodes"][::7]:
        scene = generate_scene(row["task"], row["level"], row["seed"], split="test")
        assert row["variant"] == scene.selected_goal
        assert row["timeout_s"] == scene.config["limits"]["timeout_s"]


def test_plan_runs_the_episodes_with_its_own_python_unless_told_otherwise(
    tmp_path, run_plan
):
    directory = tmp_path / "evals" / "hold"
    arguments = [directory, "--policy-kind", "hold", "--policy-id", "hold"]
    arguments += ["--tasks", "example", "--levels", "1", "--seeds", "1"]
    missing = run_plan(*arguments, python=tmp_path / "nowhere" / "python")
    assert missing.returncode == 2 and "--python" in missing.stderr
    assert not (tmp_path / "evals").exists()
    done = run_plan(*arguments, python=None)
    assert done.returncode == 0, done.stderr
    # Not resolved: a virtual environment's python is a symlink out of it.
    assert state.load_spec(directory)["runtime"]["python"] == os.path.abspath(
        sys.executable
    )


def test_a_seed_whose_scene_fails_is_skipped_and_the_scan_goes_on_within_its_bound():
    episodes, skipped, problems = plan.seed_table(
        [("example", 1), ("no-such-task", 1)], first=1000, count=2, split="test"
    )
    assert [row["id"][:-1] for row in episodes] == [
        "example-L1-s1000-v",
        "example-L1-s1001-v",
    ]
    assert problems == {}
    limit = plan.scan_limit(1000, 2)
    assert limit == 1000 + 3 * 2 + 10
    assert skipped == [
        {
            "task": "no-such-task",
            "level": 1,
            "seed": seed,
            "error": "ValueError: Unknown task: no-such-task",
        }
        for seed in range(1000, limit)
    ]
    # The same table comes out of the process pool.
    assert plan.seed_table(
        [("example", 1), ("no-such-task", 1)], first=1000, count=2, split="test", jobs=2
    ) == (episodes, skipped, problems)
