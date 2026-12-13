"""T2 L3 success: the settled cup volume and the spill limit decide SR."""

from types import SimpleNamespace

import pytest
from scipy.spatial.transform import Rotation

from sim_exam.tasks.t2 import water_level, water_spill
from tests.scene_cache import generate_scene


def _evaluator():
    scene = generate_scene("T2", 3, 0, variant=0)
    return SimpleNamespace(scene=scene, goal=scene.goal)


def _state(cup_ml, spilled_ml, tilt_deg):
    """The kettle (spout toward +X) tilted about Y, plus measured water."""
    orientation = Rotation.from_euler(
        "y", tilt_deg, degrees=True
    ) * Rotation.from_euler("z", 180, degrees=True)
    return {
        "bodies": {"kettle": {"quaternion": orientation.as_quat().tolist()}},
        "mechanisms": {
            "tea_water": {
                "finite": True,
                "cup_ml": cup_ml,
                "spilled_ml": spilled_ml,
                "total_ml": 300.0,
            }
        },
    }


def test_l3_success_uses_the_settled_volume_and_the_spill_limit():
    goal = generate_scene("T2", 3, 0, variant=0).goal
    predicates = {c["predicate"] for c in goal["success_conditions"]}
    assert {"water_level", "water_spill"} <= predicates
    # SR follows the success conditions (as in D1); spill still scales Q.
    assert goal["quality"] == {"metric": "tea_quality", "pass": 0}
    assert goal["water_spill_limit"] == pytest.approx(0.01)
    assert goal["water_settled_tilt_deg"] == pytest.approx(10.0)
    # L1/L2 keep the default pass: Q is 1 exactly when the cup is served.
    assert "pass" not in generate_scene("T2", 2, 0, variant=0).goal["quality"]


def test_water_level_waits_for_the_vessel_to_stand_upright():
    ev = _evaluator()
    assert water_level(ev, _state(55.5, 0.0, 3.0))
    assert not water_level(ev, _state(55.5, 0.0, 25.0))  # still pouring
    assert not water_level(ev, _state(40.0, 0.0, 3.0))  # outside 60 mL +-15 %


def test_spill_limit_is_one_percent_of_the_water():
    ev = _evaluator()
    # One stray sample (L3 v8) is within the limit; 3 mL is the bound.
    assert water_spill(ev, _state(55.5, 0.028, 3.0))
    assert water_spill(ev, _state(55.5, 3.0, 3.0))
    assert not water_spill(ev, _state(55.5, 3.1, 3.0))
