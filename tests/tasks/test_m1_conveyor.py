"""The prescribed belt must transport free vessels through real contacts."""

import numpy as np
import pytest

from sim_exam.core.physics import PhysicsEnvironment
from tests.scene_cache import generate_scene


@pytest.mark.gpu
def test_conveyor_drives_free_coordinates_and_transports_dynamic_vessels():
    scene = generate_scene("M1", 3, 0)
    assert scene.config["params"]["physics_solver"] == "mujoco"
    vessel = next(b for b in scene.bodies if b["id"] == "vessel_0")
    assert not vessel["static"] and not vessel["kinematic"]
    action = np.zeros(14)
    action[[6, 13]] = 0.07
    with PhysicsEnvironment(scene, device="cuda:0") as env:
        initial = env.snapshot()
        for _ in range(30):
            measured = env.step(action=action)
        travel = scene.mechanisms[0]["speed_m_s"] * measured["time"]
        # A slat mid-run: those beside the near roller wrap to the far end.
        for name in ["belt_22", "vessel_0"]:
            displacement = (
                np.asarray(measured["bodies"][name]["position"])
                - initial["bodies"][name]["position"]
            )
            assert displacement[0] == pytest.approx(-travel, abs=0.001)
            assert abs(displacement[1]) < 0.001
        assert any(
            "vessel_0" in {contact["a"], contact["b"]}
            and (contact["a"].startswith("belt_") or contact["b"].startswith("belt_"))
            for contact in measured["contacts"]
        )
