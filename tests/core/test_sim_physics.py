"""PhysicsEnvironment with the real simulator: stepping, snapshots, mechanisms."""

import numpy as np
import pytest

from sim_exam.core.physics import Mechanism, PhysicsEnvironment
from sim_exam.core.reward import RewardEvaluator
from tests.scene_cache import generate_scene


class Recorder(Mechanism):
    name = "recorder"

    def __init__(self):
        self.calls = {"build": 0, "attach": 0, "substeps": 0, "steps": 0}

    def build(self, builder, scene, body_ids):
        assert "cube" in body_ids
        self.calls["build"] += 1

    def attach(self, env):
        self.calls["attach"] += 1

    def before_substep(self, env, time):
        self.calls["substeps"] += 1

    def after_step(self, env, time):
        self.calls["steps"] += 1

    def snapshot(self):
        return dict(self.calls)


def test_passive_steps_settle_the_scene_and_report_measured_state():
    scene = generate_scene("example", 1, 0)
    with PhysicsEnvironment(scene, device="cpu") as env:
        state = env.step(0.4)
    cube = state["bodies"]["cube"]
    assert state["time"] == pytest.approx(0.4)
    assert cube["position"][2] == pytest.approx(
        scene.bodies[-1]["position"][2], abs=0.002
    )
    assert set(state["grippers"]) == {"left", "right"}
    assert state["drop_events"]["count"] == 0
    assert state["contact_incidents"]["count"] == 0
    assert state["metadata"]["solver"] == "xpbd"


def test_mechanism_hooks_run_in_order_and_appear_in_snapshots():
    recorder = Recorder()
    with PhysicsEnvironment(
        generate_scene("example"), device="cpu", mechanisms=[recorder]
    ) as env:
        state = env.step(0.1)
        substeps = round(0.1 / env.dt)
    assert state["mechanisms"]["recorder"] == {
        "build": 1,
        "attach": 1,
        "substeps": substeps,
        "steps": 1,
    }
    assert state["metadata"]["mechanisms"] == ["recorder"]


@pytest.mark.gpu
@pytest.mark.parametrize("task,capacity", [("B2", 2_000_000), ("example", 1_000_000)])
def test_triangle_pair_capacity_reaches_the_allocated_collision_pipeline(
    task, capacity
):
    with PhysicsEnvironment(
        generate_scene(task, 1, 0), device="cuda:0", robots=False
    ) as env:
        env.step(env.dt)
        narrow = env.runtime._world.collision_pipeline.narrow_phase
        assert narrow.max_triangle_pairs == capacity
        if task == "B2":
            assert narrow.triangle_pairs is not None
        if narrow.triangle_pairs is not None:
            assert narrow.triangle_pairs.shape[0] == capacity
            assert narrow.triangle_pairs_count.numpy()[0] <= capacity


@pytest.mark.parametrize("deadline", [0.2551, 0.2559, 0.256])
def test_fractional_deadline_is_scored_at_last_allowed_physical_step(deadline):
    scene = generate_scene("example")
    scene.config["limits"]["timeout_s"] = deadline
    action = np.zeros(14)
    action[[6, 13]] = 0.07
    with PhysicsEnvironment(scene, device="cpu") as env:
        evaluator = RewardEvaluator(scene)
        evaluator.observe(env.snapshot())
        for _ in range(3):
            state = env.step(action=action)
            report = evaluator.observe(state)
        assert deadline - env.dt < state["time"] <= deadline + 1e-12
        assert report["finished"] and report["termination_reason"] == "timeout"
        assert report["SR"] == 0
        assert env.step(action=action)["time"] == state["time"]


def floor_top(scene):
    floor = next(b for b in scene.bodies if b["id"] == "floor")
    return floor["position"][2] + scene.assets["floor"]["size"][2] / 2


def test_a_dropped_object_is_detected_and_lands_on_the_floor():
    scene = generate_scene("example")
    cube = next(b for b in scene.bodies if b["id"] == "cube")
    cube["position"] = [0.3, 0.9, 0.05]  # beyond the table's left edge
    with PhysicsEnvironment(scene, device="cpu") as env:
        evaluator = RewardEvaluator(scene)
        for _ in range(15):
            state = env.step(0.1)
            report = evaluator.observe(state)
    assert [event["body"] for event in report["drop_events"]] == ["cube"]
    assert report["counts"]["drop"] == 1 and report["penalty"] == 0
    size = scene.assets[cube["asset_id"]]["size"][2]
    rest = state["bodies"]["cube"]
    assert rest["position"][2] == pytest.approx(floor_top(scene) + size / 2, abs=0.003)
    assert np.linalg.norm(rest["linear_velocity"]) < 0.05


@pytest.mark.gpu
def test_a_body_off_the_table_rests_on_the_floor_under_mujoco_contacts():
    # Without a floor this piece fell until the solver's divergence check
    # ended an S1 episode with an error 44 s later.
    scene = generate_scene("S1", 1, 0, variant=0)
    piece = next(b for b in scene.bodies if "chess_piece" in b["tags"])
    piece["position"] = [1.1, 0.0, 0.05]  # beyond the table's far edge
    with PhysicsEnvironment(scene, device="cuda:0") as env:
        assert env.metadata["contact_generation"] == "mujoco-native"
        for _ in range(30):
            state = env.step(0.1)
    rest = state["bodies"][piece["id"]]
    # Flat or rolling on its rim, the 44 mm piece stays on the floor.
    assert floor_top(scene) <= rest["position"][2] < floor_top(scene) + 0.025
    assert abs(rest["linear_velocity"][2]) < 0.05
    assert state["drop_events"]["events"][0]["body"] == piece["id"]


@pytest.mark.render
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.gpu
def test_policy_observation_from_physics(device):
    with PhysicsEnvironment(generate_scene("example"), device=device) as env:
        observation = env.observe(include_wrench=True)
    assert {k: v["rgb"].shape for k, v in observation["cameras"].items()} == {
        role: (720, 1280, 3) for role in ["top", "left", "right"]
    }
    assert observation["cameras"]["top"]["depth"].max() > 0.5
    assert observation["proprioception"].shape == (14,)
    np.testing.assert_array_equal(observation["wrench"], 0)
