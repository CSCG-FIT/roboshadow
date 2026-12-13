"""Capsule assets retain analytic dimensions and frames in native physics."""

from contextlib import closing

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import geometry_mesh
from sim_exam.core.physics import build_model
from sim_exam.core.scene import Scene, add_body, primitive_asset


def capsule_part():
    return {
        "shape": "capsule",
        "size": [0.024, 0.024, 0.144],
        "position": [0.031, -0.023, 0.047],
        "quaternion": Rotation.from_euler("xyz", [0.4, -0.7, 0.2]).as_quat().tolist(),
    }


def test_capsule_preview_uses_centered_full_length_and_local_pose():
    part = capsule_part()
    mesh = geometry_mesh(part)
    local = (
        Rotation.from_quat(part["quaternion"])
        .inv()
        .apply(mesh.vertices - part["position"])
    )
    radius = 0.012
    half_segment = 0.060
    nearest_axis = local.copy()
    nearest_axis[:, :2] = 0
    nearest_axis[:, 2] = np.clip(local[:, 2], -half_segment, half_segment)
    np.testing.assert_allclose(
        np.linalg.norm(local - nearest_axis, axis=1), radius, atol=1e-12
    )
    np.testing.assert_allclose(local.min(axis=0), -np.array(part["size"]) / 2)
    np.testing.assert_allclose(local.max(axis=0), np.array(part["size"]) / 2)
    assert mesh.is_watertight


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_capsule_keeps_native_type_dimensions_and_world_frame(device):
    from simphysica.runtime import (
        PhysicsConfig,
        RigidSimulation,
        RigidSimulationConfig,
    )
    from simphysica.solvers.rigid_kinematics import kinematics
    from simphysica.solvers.rigid_types import GeomType

    scene = Scene("primitive-component", 1, 0, "test", "capsule", {})
    part = capsule_part()
    asset = primitive_asset("capsule", part["size"], "#808080", shape="capsule")
    asset["collision"] = [part]
    body = add_body(
        scene,
        "capsule",
        asset,
        [0.3, -0.2, 0.8],
        quaternion=Rotation.from_euler("xyz", [-0.3, 0.5, 0.8]).as_quat().tolist(),
    )
    model, _ = build_model(scene, device, robots=False, solver="rigid")
    with closing(
        RigidSimulation(
            model,
            config=RigidSimulationConfig(
                physics=PhysicsConfig(
                    solver="rigid",
                    rigid_native_contacts=True,
                    use_cuda_graph=False,
                    rigid_contact_max=32,
                    nconmax=32,
                    njmax=32,
                )
            ),
        )
    ) as simulation:
        backend = simulation.backend_solver
        m = backend.rigid_model
        data = backend.rigid_data
        assert m.ngeom == 1
        assert int(m.geom_type.numpy().ravel()[0]) == int(GeomType.CAPSULE)
        assert int(m.geom_dataid.numpy().ravel()[0]) == -1
        assert m.nmesh == 0
        np.testing.assert_allclose(
            m.geom_size.numpy().reshape(-1, 3)[0, :2], [0.012, 0.060]
        )
        kinematics(m, data)
        position = data.geom_xpos.numpy()[0, 0]
        matrix = data.geom_xmat.numpy()[0, 0].reshape(3, 3)
        rotation = Rotation.from_quat(body["quaternion"])
        expected_position = rotation.apply(part["position"]) + body["position"]
        expected_axis = (rotation * Rotation.from_quat(part["quaternion"])).apply(
            [0, 0, 1]
        )
        endpoints = position + np.array([-0.060, 0.060])[:, None] * matrix[:, 2]
        expected = (
            expected_position + np.array([-0.060, 0.060])[:, None] * expected_axis
        )
        np.testing.assert_allclose(endpoints, expected, atol=2e-7)
        assert simulation.time == 0
