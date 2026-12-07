"""T2 and T3 task semantics and evidence boundaries."""

import copy

import numpy as np
import pytest

from sim_exam.core.reward import RewardEvaluator
from sim_exam.core.station import TABLE_TOP_Z
from sim_exam.tasks.t2 import bag_inside, water_level
from sim_exam.tasks.t3 import HandoffEvidence, insertion
from tests.scene_cache import generate_scene


def test_teabag_beside_cup_does_not_count_as_inside():
    scene = generate_scene("T2", 1, variant=0)
    ev = RewardEvaluator(scene)
    bodies = {b["id"]: copy.deepcopy(b) for b in scene.bodies}
    state = {"bodies": bodies, "grippers": {}, "contacts": []}
    bodies["teabag"]["position"] = (
        np.array(bodies["cup"]["position"]) + [0.04, 0, 0]
    ).tolist()
    assert not bag_inside(ev, state)
    bodies["teabag"]["position"] = bodies["cup"]["position"].copy()
    assert not bag_inside(
        ev, state
    )  # A tag or rigid centroid cannot replace FEM evidence.
    state["mechanisms"] = {
        "soft_teabag": {
            "bag_positions": [bodies["cup"]["position"].copy() for _ in range(189)],
            "finite": True,
        }
    }
    assert bag_inside(ev, state)
    state["mechanisms"]["soft_teabag"]["bag_positions"][0][0] += 0.04
    assert not bag_inside(ev, state)


def test_insertion_requires_both_held_above_table():
    scene = generate_scene("T3", 2, variant=0)
    ev = RewardEvaluator(scene)
    bodies = {b["id"]: copy.deepcopy(b) for b in scene.bodies}
    bodies["socket"]["position"] = [0.3, 0, 0.12]
    bodies["plug"]["position"] = [0.315, 0, 0.12]
    assert not insertion(
        ev, {"bodies": bodies, "grippers": {}, "contacts": []}, depth=True
    )


def test_air_handoff_does_not_count_table_supported_contact():
    class Env:
        def snapshot(self):
            return state

    evidence = HandoffEvidence(generate_scene("T3", 1, variant=0))
    contacts = [
        {"a": "bottle", "b": finger, "force": [1, 0, 0, 0, 0, 0]}
        for finger in [
            "left/link7",
            "left/link8",
            "right/link7",
            "right/link8",
            "table",
        ]
    ]
    state = {
        "contacts": contacts,
        "bodies": {
            "bottle": {
                "linear_velocity": [0, 0, 0],
                "position": [0.3, 0, TABLE_TOP_Z + 0.128],
            }
        },
    }
    evidence.before_substep(Env(), 0)
    assert not evidence.snapshot()["dual_finger_contact"]
    state["contacts"] = contacts[:-1]
    evidence.before_substep(Env(), 0.001)
    assert evidence.snapshot()["dual_finger_contact"]
    state["contacts"] = contacts[2:4]
    evidence.before_substep(Env(), 0.002)
    assert evidence.snapshot()["air_handoff"]


def test_water_level_uses_measured_wcsph_volume():
    scene = generate_scene("T2", 3, variant=0)
    ev = RewardEvaluator(scene)
    state = {"bodies": {b["id"]: copy.deepcopy(b) for b in scene.bodies}}
    assert not any(b["id"].startswith("water_") for b in scene.bodies)
    assert scene.config["params"]["physics_solver"] == "mujoco_xpbd_sph"
    # No measurement, or a non-finite one, never counts as filled.
    assert not water_level(ev, state)
    measured = {"cup_ml": 60.0, "spilled_ml": 0.0, "total_ml": 150.0, "finite": True}
    state["mechanisms"] = {"tea_water": {**measured, "finite": False}}
    assert not water_level(ev, state)
    state["mechanisms"] = {"tea_water": measured}
    assert water_level(ev, state)
    state["mechanisms"]["tea_water"]["cup_ml"] = 45.0
    assert not water_level(ev, state)


def test_soft_bag_initially_clears_the_hard_tag_support_columns():
    scene = generate_scene("T2", 1, variant=0)
    origin = np.array(scene.metadata["soft_teabag"]["bag_origin_m"])
    holder = next(b for b in scene.bodies if b["id"] == "teabag_box")
    tag = next(b for b in scene.bodies if b["id"] == "teabag")
    columns = [
        p
        for p in scene.assets[holder["asset_id"]]["collision"]
        if p["shape"] == "box" and p["size"][2] > 0.08
    ]
    assert len(columns) == 2
    for column in columns:
        center = np.add(holder["position"], column["position"])
        low, high = center[0] - column["size"][0] / 2, center[0] + column["size"][0] / 2
        assert high <= origin[0] - 0.003 or low >= origin[0] + 0.024 + 0.003
        tag_half = scene.assets[tag["asset_id"]]["size"][0] / 2
        assert (
            low < tag["position"][0] + tag_half and high > tag["position"][0] - tag_half
        )


def test_soft_string_rest_geometry_does_not_follow_replayed_tag_pose():
    import newton

    from sim_exam.tasks.t2.soft_teabag import SoftTeabag

    original = generate_scene("T2", 1, variant=0)
    replayed = copy.deepcopy(original)
    tag = next(b for b in replayed.bodies if b["id"] == "teabag")
    tag["position"] = np.add(tag["position"], [0.02, -0.1, 0.15]).tolist()
    rest = []
    for scene in [original, replayed]:
        mechanism = SoftTeabag(scene)
        mechanism.build(newton.ModelBuilder(), scene, {"teabag": 0})
        rest.append(mechanism.rope_rest)
    np.testing.assert_array_equal(rest[0], rest[1])
    assert np.linalg.norm(np.diff(rest[1], axis=0), axis=1).sum() == pytest.approx(
        0.052
    )
