"""Native joint-limit material values survive the public model-building API."""

import numpy as np
import pytest

from sim_exam.core.physics import build_model, station_label
from tests.scene_cache import generate_scene


@pytest.mark.parametrize("solref", [[0.003, 0.7], [-120000, -55]])
def test_native_joint_limit_material_keeps_raw_units_and_all_impedance_values(solref):
    scene = generate_scene("example", 1, 0)
    scene.bodies = []
    scene.assets = {}
    materials = {
        "left": {
            "joint2": (solref, [0.83, 0.97, 0.0013, 0.4, 3]),
            "joint7": ([0.007, 0.9], [0.72, 0.98, 0.0021, 0.6, 4]),
        },
        "right": {
            "joint1": ([0.009, 1.2], [0.64, 0.94, 0.0009, 0.3, 2]),
        },
    }
    for robot in scene.robots:
        robot["joint_dynamics"] = {
            joint: {
                "armature": 0.02,
                "damping": 0.1,
                "limit_solref": reference,
                "limit_solimp": impedance,
            }
            for joint, (reference, impedance) in materials[robot["id"]].items()
        }

    model, _ = build_model(scene, "cpu", solver="rigid")
    joints = {station_label(label): i for i, label in enumerate(model.joint_label)}
    starts = model.joint_qd_start.numpy()
    references = model.rigid.solreflimit.numpy()
    impedances = model.rigid.solimplimit.numpy()
    modes = model.rigid.solreflimit_mode.numpy()
    for side, values in materials.items():
        for joint, (reference, impedance) in values.items():
            dof = starts[joints[f"{side}/{joint}"]]
            np.testing.assert_allclose(references[dof], reference)
            np.testing.assert_allclose(impedances[dof], impedance)
            assert modes[dof] == 1  # RAW mode: preserve explicit signed solver units.
