"""Recorded action integrity and precision at the physical replay boundary,
and the scene a replay runs in."""

import json

import numpy as np
import pytest

from sim_exam.episodes.replay import read_actions, replay, replay_scene, settling_action
from tests.scene_cache import generate_scene


def write_source(folder):
    action = [0.00100000001] + [0.0] * 5 + [0.07] + [0.0] * 6 + [0.07]
    np.savez_compressed(
        folder / "actions.npz",
        schema=np.array("sim_exam.actions.v1"),
        actions=np.asarray([action], dtype=np.float32),
        policy_hz=np.array(10),
    )
    (folder / "trace.jsonl").write_text(
        json.dumps({"action": None})
        + "\n"
        + json.dumps({"action": action, "stage": "test:transport"})
        + "\n"
    )
    return action


def test_replay_preserves_recorded_precision_and_exposes_npz_values(tmp_path):
    original = write_source(tmp_path)
    exact, stages = read_actions(tmp_path, "trace")
    packed, _ = read_actions(tmp_path, "npz")
    assert stages == ["test:transport"]
    assert exact[0, 0] == original[0]
    assert exact[0, 0] != float(packed[0, 0])
    np.testing.assert_array_equal(exact.astype(np.float32), packed)


def test_replay_rejects_inconsistent_trace(tmp_path):
    action = write_source(tmp_path)
    action[0] += 0.001
    (tmp_path / "trace.jsonl").write_text(json.dumps({"action": action}) + "\n")
    with pytest.raises(ValueError, match="different actions"):
        read_actions(tmp_path, "trace")


def example_scene():
    return generate_scene("example", 1, 0, split="test", variant=1)


def record_scene(folder, change=None):
    """Write a recorded scene.json: the current example scene altered by ``change``."""
    scene = example_scene()
    if change:
        change(scene)
    (folder / "scene.json").write_text(json.dumps(scene.to_dict()))
    return folder


def old_physics(scene):
    scene.config["params"]["contact_damping"] = 500.0


def old_substep(scene):
    scene.config["limits"]["substep_ms"] *= 2


def old_goal(scene):
    scene.goal["instruction"] = "Put the cube on a pad."


def moved_cube(scene):
    next(b for b in scene.bodies if b["id"] == "cube")["position"][0] += 0.01


@pytest.mark.parametrize(
    "change, changed",
    [(None, []), (old_physics, ["config_hash"]), (old_goal, ["goal_hash"])],
)
def test_replay_runs_in_the_current_scene_of_an_unchanged_physical_scene(
    tmp_path, change, changed
):
    scene, found = replay_scene(record_scene(tmp_path, change))
    assert found == changed
    assert scene.to_dict() == example_scene().to_dict()


def test_replay_refuses_a_source_whose_physical_scene_changed(tmp_path):
    with pytest.raises(ValueError, match="physical scene changed"):
        replay_scene(record_scene(tmp_path, moved_cube))


def test_replay_of_a_changed_config_uses_and_records_the_current_config(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    write_source(source)
    record_scene(source, old_substep)
    (source / "summary.json").write_text(
        json.dumps({"status": "success", "report": {"SR": 1}})
    )
    result = replay(source, tmp_path / "replay", device="cpu", hold_s=0)
    assert result["replayed_source_action_count"] == 1
    substep_ms = example_scene().config["limits"]["substep_ms"]
    assert result["backend"]["substep_ms"] == pytest.approx(substep_ms)
    replayed = json.loads((tmp_path / "replay" / "scene.json").read_text())
    assert replayed["config_hash"] == example_scene().config_hash
    provenance = json.loads((tmp_path / "replay" / "provenance.json").read_text())
    assert provenance["kind"] == "replay"
    assert provenance["source_changed_hashes"] == ["config_hash"]


def test_settling_holds_the_arms_in_every_action_mode():
    last = np.arange(1.0, 15.0)
    for mode in ("joint", "tcp", "joint_sample"):
        np.testing.assert_array_equal(settling_action(last, mode), last)
    held = settling_action(last, "delta_tcp")
    np.testing.assert_array_equal(held[[6, 13]], [7.0, 14.0])
    assert not held[[*range(6), *range(7, 13)]].any()
    assert last[0] == 1.0


def test_sampled_servo_stream_can_be_physically_replayed(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    scene = example_scene()
    target = [
        value
        for robot in scene.robots
        for value in [
            *[robot["joints"][f"joint{i}"] for i in range(1, 7)],
            robot["gripper_opening"],
        ]
    ]
    np.savez_compressed(
        source / "actions.npz",
        schema=np.array("sim_exam.actions.v1"),
        actions=np.array([target]),
        policy_hz=np.array(500),
        sample_hz=np.array(25),
        action_mode=np.array("joint_sample"),
    )
    (source / "trace.jsonl").write_text(json.dumps({"action": target}) + "\n")
    record_scene(source)
    (source / "summary.json").write_text(
        json.dumps({"status": "failed", "report": {"SR": 0}})
    )
    result = replay(source, tmp_path / "replayed", device="cpu", hold_s=0)
    assert result["error"] is None
    assert result["replayed_source_action_count"] == 1
    assert result["action_mode"] == "joint_sample"
    assert result["simulation_time_s"] == pytest.approx(0.002)
