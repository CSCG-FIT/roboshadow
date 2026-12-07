"""Public contracts for an ungraded setting alongside the graded task schema."""

import copy
import json
import os
import shlex
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from scripts.eval import plan, report, state, worker
from sim_exam import __main__ as cli
from sim_exam import docgen, paths, tasks
from sim_exam.episodes import replay, teleop
from sim_exam.review import real_replay as archived_review
from sim_exam.tasks import config, snapshot
from sim_exam.tasks.example import TASK as EXAMPLE
from tests.eval_fixtures import EvalFixture, make_spec

SETTING = {
    "name": "Scattered objects",
    "tolerance_m": 0.003,
    "tolerance_deg": 2,
    "timeout_s": 90,
    "bonus_s": 45.0,
}


def task_file(tmp_path, data):
    (tmp_path / "task.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    return str(tmp_path / "__init__.py")


@pytest.fixture
def single(monkeypatch):
    """A normal public TaskDefinition, independent of any production task ID."""
    data = {
        "id": "single_fixture",
        "name": "Single fixture",
        "capabilities": [],
        "benchmark": False,
        "setting": copy.deepcopy(SETTING),
    }

    def build(cfg, seed, split, rng):
        scene = EXAMPLE.build(cfg, seed, split, rng)
        scene.task = data["id"]
        return scene

    definition = config.definition(data, build=build)
    monkeypatch.setitem(tasks.registry(), definition.id, definition)
    return definition


def test_setting_normalizes_shared_and_local_parameters_without_mutating_yaml(tmp_path):
    data = {
        "id": "fixture",
        "physics": {"profile": "mujoco", "robot_actuation": {"arm_kp": 200}},
        "params": {"nested": {"a": 1, "b": 2}},
        "layout": {"shared": 1, "nested": {"a": 2}},
        "setting": dict(
            SETTING,
            physics={"robot_actuation": {"arm_kd": 40}},
            params={"nested": {"b": 3}},
            layout={"nested": {"b": 4}},
        ),
    }
    loaded = config.load(task_file(tmp_path, data))
    before = copy.deepcopy(loaded)
    levels = config.levels(loaded)
    assert set(levels) == {1}
    assert levels[1].label == SETTING["name"]
    assert levels[1].tolerance_rad == pytest.approx(np.deg2rad(2))
    assert levels[1].params["nested"] == {"a": 1, "b": 3}
    assert levels[1].params["robot_actuation"]["arm_kp"] == 200
    assert levels[1].params["robot_actuation"]["arm_kd"] == 40
    assert config.level_layout(loaded, 1) == {"shared": 1, "nested": {"a": 2, "b": 4}}
    assert loaded == before


@pytest.mark.parametrize(
    "changes,message",
    [
        ({}, "exactly one of setting or levels"),
        ({"setting": SETTING, "levels": {}}, "exactly one of setting or levels"),
        ({"setting": []}, "setting must be a mapping"),
        ({"setting": {**SETTING, "name": " "}}, "name must be a nonempty string"),
        ({"setting": {**SETTING, "name": 7}}, "name must be a nonempty string"),
        ({"setting": {**SETTING, "label": "old"}}, "unknown keys"),
        (
            {"setting": {**SETTING, "tolerance_rad": 0.1}},
            "exactly one of tolerance_deg",
        ),
        ({"levels": {1: {"label": "Only", **SETTING}}}, "levels must be 1, 2 and 3"),
    ],
)
def test_setting_and_levels_are_distinct_validated_schemas(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        config.load(task_file(tmp_path, {"id": "fixture", **changes}))


def test_single_definition_scene_catalog_and_snapshot_have_one_ungraded_setting(single):
    scene = tasks.generate_scene(single.id, seed=2, variant=0)
    assert set(single.levels) == {1} and single.single_setting
    assert scene.config["single_setting"] is True
    assert scene.config["label"] == SETTING["name"]
    for number in (2, 3):
        with pytest.raises(ValueError, match="one setting and no difficulty levels"):
            tasks.generate_scene(single.id, number)
    entry = next(item for item in tasks.task_catalog() if item["id"] == single.id)
    assert "levels" not in entry
    assert entry["setting"]["name"] == SETTING["name"]
    assert snapshot.file_name(scene) == "scene-v0-test.yaml"
    data = snapshot.snapshot(scene)
    assert data["setting"] == SETTING["name"]
    assert "level" not in data and "label" not in data
    assert " L1" not in snapshot.dumps(scene)
    assert "L1" not in docgen.setting_block(single.id)
    with pytest.raises(ValueError, match="generated:setting"):
        docgen.levels_block(single.id)
    graded = tasks.generate_scene("example", variant=0)
    assert "single_setting" not in graded.config
    assert snapshot.file_name(graded) == "L1-v0-test.yaml"


def test_task_listing_and_official_commands_do_not_invent_a_single_task_level(
    single, capsys
):
    cli.main(["tasks", "--json"])
    catalog = json.loads(capsys.readouterr().out)
    entry = next(item for item in catalog if item["id"] == single.id)
    assert "levels" not in entry and entry["single_setting"]
    cli.main(["tasks"])
    lines = capsys.readouterr().out.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(single.id))
    assert "L1" not in "\n".join(lines[start : start + 2])
    # Recorded commands replay only from the recorded first layout
    # (real_replay.recorded_scene), never from a task's sampled setting.
    assert cli.COMMANDS["teleop"] == "sim_exam.episodes.teleop"
    assert "teleop" in cli.REVIEWS


def test_recorded_single_setting_replays_without_a_level(single, tmp_path):
    episode = tmp_path / "episode"
    episode.mkdir()
    scene = tasks.generate_scene(single.id, seed=2, variant=0)
    (episode / "scene.json").write_text(json.dumps(scene.to_dict()), encoding="utf-8")
    restored, changed = replay.replay_scene(episode)
    assert restored.config["single_setting"] and changed == []
    with pytest.raises(ValueError, match="start from the recorded layout"):
        archived_review.compare(episode)
    with pytest.raises(ValueError, match="only from the recorded layout"):
        teleop.replay(SimpleNamespace(scene=scene), tmp_path / "invalid_replay")
    assert not (tmp_path / "invalid_replay").exists()
    recorded = scene.to_dict()
    recorded["selected_goal"] = 999
    (episode / "scene.json").write_text(json.dumps(recorded), encoding="utf-8")
    with pytest.raises(
        ValueError, match=single.id + " no longer has goal variant"
    ) as error:
        replay.replay_scene(episode)
    assert "L1" not in str(error.value)


@pytest.mark.parametrize(
    "name,level,variant",
    [("fixture", None, "0"), ("fixture-v3", None, "3"), ("fixture-L2-v1", "2", "1")],
)
def test_xpolicylab_public_hook_preserves_the_requested_setting(
    tmp_path, name, level, variant
):
    capture = tmp_path / "capture_arguments.py"
    capture.write_text(
        "import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8"
    )
    result = subprocess.run(
        [
            "bash",
            str(paths.REPO_ROOT / "xpolicylab/scripts/eval_policy.sh"),
            "--task_name",
            name,
            "--seed",
            "7",
            "--policy_name",
            "fixture_policy",
            "--port",
            "19000",
        ],
        env={
            **os.environ,
            "PYTHON": f"{sys.executable} {capture}",
            "SIM_EXAM_DATA": str(tmp_path),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    words = json.loads(result.stdout)
    assert words[:4] == ["-m", "sim_exam", "xpolicylab", "fixture"]
    assert words[words.index("--variant") + 1] == variant
    if level is None:
        assert (
            "--level" not in words and "-L1-" not in words[words.index("--output") + 1]
        )
    else:
        assert words[words.index("--level") + 1] == level


def as_single(row, name="Scattered objects"):
    return {
        **row,
        "single_setting": True,
        "setting_name": name,
        "id": "{task}-s{seed}-v{variant}".format(**row),
    }


@pytest.mark.parametrize("with_graded", [False, True])
def test_plan_uses_one_single_setting_even_when_filtering_graded_levels(
    single, tmp_path, capsys, with_graded
):
    directory = tmp_path / "batch"
    python = tmp_path / "python"
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    plan.main(
        [
            str(directory),
            "--policy-kind",
            "hold",
            "--policy-id",
            "fixture",
            "--tasks",
            single.id + (",example" if with_graded else ""),
            "--levels",
            "2,3",
            "--seeds",
            "1",
            "--jobs",
            "1",
            "--python",
            str(python),
            "--max-attempts",
            "1",
        ]
    )
    printed = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert printed["single_setting_tasks"] == [single.id]
    if with_graded:
        assert printed["levels"] == [2, 3]
    else:
        assert "levels" not in printed
    spec = state.load_spec(directory)
    assert [(r["task"], r["level"]) for r in spec["episodes"]] == (
        [(single.id, 1)] + ([("example", 2), ("example", 3)] if with_graded else [])
    )
    row = spec["episodes"][0]
    assert row["single_setting"] and row["setting_name"] == SETTING["name"]
    assert "-L1-" not in row["id"]
    claimed = state.claim_next(directory, "fixture-worker")
    assert claimed["row"] == row
    words = shlex.split(
        worker.episode_command(spec, row, "out", data="data", warp_cache="cache")
    )
    assert "--level" not in words
    assert "--seed" in words
    if not with_graded:
        result = report.build_report(directory)
        assert "L1" not in report.markdown(result)


def test_report_keeps_single_settings_out_of_graded_l1_means_and_references(tmp_path):
    spec = make_spec(
        "mixed", kind="hold", tasks=("single", "graded"), levels=(1,), seeds=1
    )
    spec["episodes"][0] = as_single(spec["episodes"][0])
    reference = make_spec(
        "reference", kind="hold", tasks=("single", "graded"), levels=(1,), seeds=1
    )
    other = EvalFixture(tmp_path / "reference", spec=reference)
    for identity in other.ids():
        other.success(identity)
    spec["references"] = {"baseline": "../reference"}
    fixture = EvalFixture(tmp_path / "mixed", spec=spec)
    fixture.success(fixture.ids("single")[0])
    fixture.failed(fixture.ids("graded")[0])
    result = report.build_report(fixture.directory, now=fixture.now)
    assert len(result["levels"]) == 2
    graded, ungraded = result["levels"]
    assert not graded.get("single_setting", False) and graded["SR"] == 0
    assert ungraded["single_setting"] and ungraded["SR"] == 1
    assert result["total"]["SR"] == 0.5
    cell = next(cell for cell in result["cells"] if cell["task"] == "single")
    assert cell["setting_name"] == SETTING["name"]
    row = next(row for row in result["episodes"] if row["task"] == "single")
    assert row["single_setting"] and "-L1-" not in row["id"]
    ref = result["references"]["baseline"]
    assert ref["task_levels"]["covered"] == 1
    assert ref["task_levels"]["missing"] == [
        {
            "task": "single",
            "level": 1,
            "single_setting": True,
            "setting_name": SETTING["name"],
        },
    ]
    text = report.markdown(result)
    assert "## Single setting" in text and "## L1" in text
    assert "not single-L1" not in text
    assert "not single)" in text
