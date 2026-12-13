"""Completion requires the whole cup to be released and supported on the pad."""

import copy
from collections import deque

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.core.reward import RewardEvaluator
from sim_exam.core.state import initial_state
from sim_exam.tasks.d2 import approach
from sim_exam.tasks.d2.placement import placed_on_pad, placement_valid
from tests.scene_cache import generate_scene


def on_pad(scene, time=0.0):
    state = initial_state(scene)
    state["time"] = time
    target = scene.goal["targets"][0]
    state["bodies"]["toy"]["position"] = target["position"].copy()
    state["bodies"]["toy"]["quaternion"] = target["quaternion"].copy()
    state["contacts"] = [{"a": "toy", "b": "landing", "force": [0, 0, 1.1772, 0, 0, 0]}]
    state["mechanisms"] = {"carrier_pd": {"first_relative_speed_m_s": 0.0}}
    return state


def test_approach_is_relative_to_the_cup_not_the_low_cart_origin():
    scene = generate_scene("D2", 1, 0)
    state = initial_state(scene)
    cup = np.array(state["bodies"]["toy"]["position"])
    tcp = cup + [0, 0.047, 0.043]
    assert np.linalg.norm(tcp - state["bodies"]["carrier"]["position"]) > 0.1
    state["grippers"] = {"left": {"position": tcp.tolist()}}
    assert approach(RewardEvaluator(scene), state)


@pytest.mark.parametrize("level", [1, 2, 3])
def test_every_level_ends_with_released_pad_placement(level):
    scene = generate_scene("D2", level, 0)
    placed = scene.goal["checkpoints"][-1]
    assert placed["id"] == "placed" and placed["terminal_only"]
    assert placed["requires"] == ["grasp", "lift"]
    assert scene.goal["success_conditions"] == [{"predicate": "cup_on_pad"}]
    assert scene.assets["e1_pad"]["size"] == [0.14, 0.14, 0.004]
    assert (
        scene.config["limits"]["timeout_s"]
        == scene.metadata["intercept_timeout_s"] + 75
    )
    ev = RewardEvaluator(scene)
    ev.first_achieved = {key: 0.0 for key in ["approach", "contact", "grasp", "lift"]}
    for t in np.arange(0, 2, 0.1):
        report = ev.observe(on_pad(scene, float(t)))
        assert report["P"] == pytest.approx(0.6)
        assert report["SR"] == 0
    report = ev.observe(on_pad(scene, 2.0))
    assert report["P"] == 1 and report["SR"] == 1


def test_upright_goblet_can_face_any_yaw():
    for yaw in [0, 45, 90, 135]:
        scene = generate_scene("D2", 1, 0)
        state = on_pad(scene)
        state["bodies"]["toy"]["quaternion"] = (
            Rotation.from_euler("z", yaw, degrees=True).as_quat().tolist()
        )
        assert placement_valid(scene, state)


def test_rejects_incomplete_placement():
    for fault in [
        "bowl_overhang",
        "on_table",
        "hovering",
        "tipped",
        "hand_touch",
        "no_support",
    ]:
        scene = generate_scene("D2", 2, 0)
        state = on_pad(scene)
        cup = state["bodies"]["toy"]
        if fault == "bowl_overhang":
            # The 69 mm foot still fits, but the 104 mm bowl overhangs the mat.
            cup["position"][0] += 0.025
        elif fault == "on_table":
            cup["position"][2] -= 0.004
            state["contacts"][0]["b"] = "table"
        elif fault == "hovering":
            cup["position"][2] += 0.01
        elif fault == "tipped":
            cup["quaternion"] = (
                Rotation.from_euler("x", 15, degrees=True).as_quat().tolist()
            )
        elif fault == "hand_touch":
            state["contacts"].append(
                {"a": "left/link7", "b": "toy", "force": [0.1, 0, 0, 0, 0, 0]}
            )
        else:
            state["contacts"] = []
        assert not placement_valid(scene, state)


def test_entire_settling_window_requires_pad_support_and_no_hand_contact():
    scene = generate_scene("D2", 1, 0)
    ev = RewardEvaluator(scene)
    samples = [on_pad(scene, float(t)) for t in np.arange(0, 2.01, 0.1)]
    ev.history = deque(copy.deepcopy(samples))
    assert placed_on_pad(ev, samples[-1])
    ev.history[10]["contacts"] = []
    assert not placed_on_pad(ev, samples[-1])
    ev.history = deque(copy.deepcopy(samples))
    ev.history[10]["contacts"].append(
        {"a": "toy", "b": "left/link8", "force": [0.1, 0, 0, 0, 0, 0]}
    )
    assert not placed_on_pad(ev, samples[-1])


def test_support_sums_manifold_points_in_either_contact_order():
    scene = generate_scene("D2", 1, 0)
    state = on_pad(scene)
    state["contacts"] = [
        {"a": "landing", "b": "toy", "force": [0, 0, -0.03, 0, 0, 0]} for _ in range(40)
    ]
    assert placement_valid(scene, state)
    state["contacts"] = state["contacts"][:1]
    assert not placement_valid(scene, state)


def test_integrated_support_handles_refresh_gaps_and_detects_brief_hand_contact():
    scene = generate_scene("D2", 1, 0)
    state = on_pad(scene)
    state["contacts"] = []
    state["mechanisms"]["pad_support"] = {
        "mean_force_n": 1.1772,
        "sample_duration_s": 0.1,
        "robot_contact_peak_n": 0.0,
    }
    assert placement_valid(scene, state)
    state["mechanisms"]["pad_support"]["robot_contact_peak_n"] = 0.1
    assert not placement_valid(scene, state)
    state["mechanisms"]["pad_support"]["robot_contact_peak_n"] = 0.0
    state["mechanisms"]["pad_support"]["mean_force_n"] = 0.0
    assert not placement_valid(scene, state)


def test_latched_placement_cannot_pass_if_cup_is_later_picked_up():
    scene = generate_scene("D2", 1, 0)
    ev = RewardEvaluator(scene)
    ev.first_achieved = {key: 0.0 for key in ["approach", "contact", "grasp", "lift"]}
    for t in np.arange(0, 2.01, 0.1):
        state = on_pad(scene, float(t))
        state["mechanisms"]["carrier_pd"]["first_relative_speed_m_s"] = 1.0
        report = ev.observe(state)
    assert report["P"] == 1 and report["SR"] == 0
    state = on_pad(scene, 2.1)
    state["bodies"]["toy"]["position"][2] += 0.1
    state["contacts"] = []
    report = ev.observe(state)
    assert report["SR"] == 0
