"""Storage variants and terminal return checks cannot be satisfied by hovering."""

import copy

import numpy as np

from sim_exam.core.reward import RewardEvaluator
from sim_exam.tasks.s2 import brush_returned
from tests.scene_cache import generate_scene


def returned_state(scene, time):
    total = sum(len(c["strokes"]) for c in scene.goal["characters"])
    return {
        "time": time,
        "bodies": {b["id"]: copy.deepcopy(b) for b in scene.bodies},
        "grippers": {},
        "contacts": [
            {"a": "brush", "b": "brush_holder", "force": [0, 0, 0.245, 0, 0, 0]}
        ],
        "mechanisms": {"brush": {"stroke_coverage": [1.0] * total}},
    }


def test_l1_stores_the_brush_on_a_rack_and_l2_l3_in_a_holder():
    for level in [1, 2, 3]:
        scene = generate_scene("S2", level, 0)
        ids = {b["id"] for b in scene.bodies}
        assert "inkstone" not in ids
        assert ("brush_rack" in ids) == (level == 1)
        assert ("brush_holder" in ids) == (level >= 2)


def test_return_requires_writing_support_release_and_full_stability_window():
    scene = generate_scene("S2", 3, 0)
    ev = RewardEvaluator(scene)
    state = returned_state(scene, 0)
    assert not brush_returned(ev, state)
    for time in np.arange(0, 1.01, 0.1):
        state = returned_state(scene, float(time))
        ev.observe(state)
    assert brush_returned(ev, state)
    # Leaning against the wall is a valid natural rest for this narrow handle.
    leaned = copy.deepcopy(state)
    from scipy.spatial.transform import Rotation

    r = Rotation.from_euler("x", 147, degrees=True)
    holder = np.asarray(state["bodies"]["brush_holder"]["position"])
    tail = holder + [0, -0.018, -0.025]
    leaned["bodies"]["brush"].update(
        quaternion=r.as_quat().tolist(), position=(tail - r.apply([0, 0, 0.1])).tolist()
    )
    stable_ev = RewardEvaluator(scene)
    for time in np.arange(0, 1.01, 0.1):
        leaned["time"] = float(time)
        stable_ev.observe(leaned)
    assert brush_returned(stable_ev, leaned)
    for change in [
        "unwritten",
        "held",
        "unsupported",
        "hover",
        "outside",
        "tip_down",
        "moving",
    ]:
        invalid = copy.deepcopy(state)
        if change == "unwritten":
            invalid["mechanisms"]["brush"]["stroke_coverage"] = []
        elif change == "held":
            invalid["contacts"].append(
                {"a": "left/link7", "b": "brush", "force": [1, 0, 0]}
            )
        elif change == "unsupported":
            invalid["contacts"] = []
        elif change == "hover":
            invalid["bodies"]["brush"]["position"][2] += 0.02
        elif change == "outside":
            invalid["bodies"]["brush"]["position"][0] += 0.025
        elif change == "tip_down":
            invalid["bodies"]["brush"]["quaternion"] = [0, 0, 0, 1]
        else:
            invalid["bodies"]["brush"]["position"][0] += 0.003
        assert not brush_returned(ev, invalid), change


def test_initial_holder_pose_does_not_precredit_the_return_checkpoint():
    scene = generate_scene("S2", 3, 0)
    ev = RewardEvaluator(scene)
    for time in np.arange(0, 1.51, 0.1):
        state = returned_state(scene, float(time))
        state["mechanisms"]["brush"]["stroke_coverage"] = []
        ev.observe(state)
    assert "brush_returned" not in ev.first_achieved
    assert scene.goal["success_conditions"] == [{"predicate": "brush_returned"}]


def test_success_rechecks_return_even_after_checkpoint_history_is_complete():
    scene = generate_scene("S2", 3, 0)
    ev = RewardEvaluator(scene)
    state = returned_state(scene, 0)
    state["mechanisms"]["brush"]["char_quality"] = [1] * 4
    for time in np.arange(0, 1.01, 0.1):
        state["time"] = float(time)
        ev.observe(state)
    ev.first_achieved = {c["id"]: 1.0 for c in scene.goal["checkpoints"]}
    assert ev._succeeded(state)
    state["bodies"]["brush"]["position"][0] += 0.1
    assert not ev._succeeded(state)
