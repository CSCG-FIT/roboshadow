"""The zero-action baseline: both arms hold the scene's initial command."""

import copy
import json

import numpy as np
import pytest

from sim_exam.__main__ import main
from sim_exam.core.physics import PhysicsEnvironment
from sim_exam.episodes import hold
from tests.scene_cache import generate_scene


def test_hold_keeps_both_arms_at_the_initial_command_until_the_deadline(tmp_path):
    scene = generate_scene("example")
    scene.config["limits"]["timeout_s"] = 0.5
    left, right = scene.robots
    assert [left["id"], right["id"]] == ["left", "right"]
    expected = np.array(
        [
            *(left["joints"][f"joint{number}"] for number in range(1, 7)),
            left["gripper_opening"],
            *(right["joints"][f"joint{number}"] for number in range(1, 7)),
            right["gripper_opening"],
        ]
    )
    np.testing.assert_array_equal(hold.hold_command(scene), expected)
    # A jaw that starts on a commanded opening other than its pose holds that.
    squeezing = copy.deepcopy(scene)
    squeezing.robots[1]["gripper_command_opening"] = 0.05
    np.testing.assert_array_equal(hold.hold_command(squeezing), [*expected[:13], 0.05])

    def observe(**_):
        raise AssertionError("the baseline must not observe")

    with PhysicsEnvironment(scene, device="cpu") as env:
        env.observe = observe
        summary = hold.hold(env, tmp_path, frequency=10)

    assert summary["status"] == "failed" and summary["error"] is None
    assert summary["report"]["termination_reason"] == "timeout"
    assert summary["report"]["policy_id"] == "hold"
    assert summary["action_mode"] == "joint" and summary["action_hz"] == 10
    assert summary["action_count"] == 5
    assert summary["simulation_time_s"] == pytest.approx(0.5)
    # Nothing is asked of a policy, so no time is charged and none waited.
    assert summary["clock"] is None and summary["wait_steps"] == 0

    rows = [json.loads(line) for line in (tmp_path / "trace.jsonl").open()]
    assert len(rows) == 6 and rows[0]["action"] is None
    for row in rows[1:]:
        # The same command on every step, never a measured value fed back.
        assert row["action"] == expected.tolist()
        assert (row["source"], row["chunk"]) == ("policy", None)
        assert row["control"]["mode"] == "joint"
        for index, side in enumerate(["left", "right"]):
            arm = row["control"]["arms"][side]
            target = expected[index * 7 : index * 7 + 7]
            assert arm["accepted"] and not arm["joint_limited"]
            assert not arm["speed_limited"]
            # The controller plans each step from the targets it reads back
            # from the runtime's float32 buffers, so what it commands is the
            # scene's value to float32 resolution (6e-8 at these magnitudes).
            np.testing.assert_allclose(
                arm["commanded_joints"], target[:6], rtol=0, atol=1e-6
            )
            assert arm["gripper_commanded_opening_m"] == pytest.approx(
                target[6], abs=1e-6
            )

    # The episode directory of the other policy commands, without previews;
    # provenance.json is the command's.
    assert {path.name for path in tmp_path.iterdir()} == {
        "scene.json",
        "trace.jsonl",
        "trajectory.json",
        "actions.npz",
        "summary.json",
        "progress.json",
        "progress.jsonl",
    }
    with np.load(tmp_path / "actions.npz") as data:
        assert str(data["action_mode"].item()) == "joint"
        assert int(data["policy_hz"]) == 10
        np.testing.assert_array_equal(
            data["actions"], np.tile(expected.astype(np.float32), (5, 1))
        )
    trajectory = json.loads((tmp_path / "trajectory.json").read_text())
    assert trajectory["sample_rate_hz"] == 10 and len(trajectory["frames"]) == 6
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["policy_id"] == "hold" and progress["action_count"] == 5
    assert progress["finished"] and progress["termination_reason"] == "timeout"
    assert progress["inference_count"] == 0 and progress["latency_median_s"] is None
    assert progress["preview_count"] == 0
    steps = [json.loads(line) for line in (tmp_path / "progress.jsonl").open()]
    np.testing.assert_allclose([step["t"] for step in steps], np.arange(1, 6) * 0.1)
    assert not any(step["wait"] for step in steps)


def test_command_preserves_an_existing_episode(tmp_path, capsys):
    record = tmp_path / "summary.json"
    record.write_text("existing episode")
    with pytest.raises(SystemExit) as end:
        hold.main(["example", "--output", str(tmp_path)])
    assert end.value.code == 2
    assert "new or empty directory" in capsys.readouterr().err
    assert [path.name for path in tmp_path.iterdir()] == ["summary.json"]
    assert record.read_text() == "existing episode"


@pytest.mark.parametrize(
    "options, message",
    [
        (["--device", "cpu"], "CUDA"),
        (["--frequency", "0"], "positive"),
        # One action must be a whole number of 5 ms controller periods.
        (["--frequency", "7"], "whole number"),
    ],
)
def test_command_rejects_what_it_cannot_run_before_anything_is_written(
    tmp_path, capsys, options, message
):
    output = tmp_path / "run"
    with pytest.raises(SystemExit) as end:
        # Through ``python -m sim_exam``, where the command is registered.
        main(["hold", "example", "--output", str(output), *options])
    assert end.value.code == 2
    assert message in capsys.readouterr().err
    assert not output.exists()
