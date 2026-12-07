"""Explicit MuJoCo contact units and actual thin-plate pinch compliance."""

from contextlib import closing

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.core.physics import build_model
from sim_exam.core.scene import Scene, add_body, primitive_asset


def material_scene(**attributes):
    scene = Scene("contact-component", 1, 0, "test", "thin tag pinch", {"params": {}})
    tag = primitive_asset(
        "tag", [0.034, 0.003, 0.018], "#a08040", mass=0.0016524, **attributes
    )
    add_body(scene, "tag", tag, [0, 0, 0.04])
    return scene


@pytest.mark.parametrize("values", [[0.002, 1], [-1e8, -60000]])
def test_raw_solref_is_preserved_without_force_space_reinterpretation(values):
    scene = material_scene(mujoco_solref=values)
    model, _ = build_model(scene, "cpu", robots=False, solver="mujoco")
    np.testing.assert_allclose(model.mujoco.solref.numpy()[0], values)
    assert model.mujoco.solref_mode.numpy()[0] == 1


@pytest.mark.parametrize("impratio", [1.0, 1000.0])
@pytest.mark.gpu
def test_native_raw_material_holds_real_thin_tag_with_submillimeter_penetration(
    record_property,
    impratio,
):
    from solver.runtime import (
        NewtonPhysicsConfig,
        RigidSimulation,
        RigidSimulationConfig,
    )

    mass = 0.0016524
    # Normalize a 3 kN/m reference by tag mass, with critical reference damping.
    # These are acceleration-space gains, not a measured contact stiffness:
    # effective compliance also depends on impedance and the contact manifold.
    scene = material_scene(mujoco_solref=[-3000 / mass, -2 * np.sqrt(3000 / mass)])
    for side, sign in [("left", -1), ("right", 1)]:
        pad = primitive_asset(
            side, [0.020, 0.003, 0.020], "#303030", mass=0.02, friction=0.8
        )
        body = add_body(scene, side, pad, [0, sign * 0.0045, 0.04])
        body["joint"] = dict(
            type="prismatic",
            axis=[0, 1, 0],
            lower=-0.004,
            upper=0.004,
            target_ke=3000,
            target_kd=150,
        )
    model, ids = build_model(scene, "cuda:0", robots=False, solver="mujoco")
    model.gravity.zero_()
    with closing(
        RigidSimulation(
            model,
            config=RigidSimulationConfig(
                physics=NewtonPhysicsConfig(
                    solver="mujoco",
                    mujoco_native_contacts=True,
                    dt=0.0005,
                    iterations=80,
                    mujoco_solver="cg",
                    mujoco_impratio=impratio,
                    use_cuda_graph=True,
                    cuda_graph_host_callbacks=True,
                    contact_forces=True,
                    rigid_contact_max=128,
                    mujoco_nconmax=128,
                    mujoco_njmax=128,
                )
            ),
        )
    ) as sim:
        joint_indices = [
            i
            for i, name in enumerate(model.joint_label)
            if name in {"left_joint", "right_joint"}
        ]
        dofs = model.joint_qd_start.numpy()[joint_indices]
        coords = model.joint_q_start.numpy()[joint_indices]
        # Close through real joint targets; an instantaneous 2 mm target jump
        # launches the lightweight plate before an opposed grasp can settle.
        for position in np.linspace(0, 0.002, 21)[1:]:
            sim.set_joint_targets(dofs, [position, -position], position_ids=coords)
            sim.step(20)
            assert abs(sim.get_body_state().position[0, ids["tag"], 1]) < 0.001, (
                position,
                sim.get_body_state().position,
                sim.get_contacts().force,
            )
        sim.step(400)
        closed = sim.get_body_state()
        assert abs(closed.position[0, ids["left"], 1]) < 0.0035, closed.position
        assert abs(closed.position[0, ids["right"], 1]) < 0.0035, closed.position
        forces = np.zeros((model.body_count, 6), np.float32)
        forces[
            ids["tag"], 2
        ] = -0.1  # True external load, approximately a filled hanging tea bag.

        def load(_):
            sim.state.body_f.assign(forces)

        sim.step(400, before_substep=load)
        state = sim.get_body_state()
        assert abs(state.position[0, ids["tag"], 2] - 0.04) < 0.001
        contacts = sim.get_contacts()
        shape_body = model.shape_body.numpy()
        pairs, penetration = {}, []
        for i, (s0, s1) in enumerate(zip(contacts.shape0, contacts.shape1)):
            a, b = int(shape_body[s0]), int(shape_body[s1])
            if ids["tag"] not in (a, b):
                continue
            other = b if a == ids["tag"] else a
            pairs[other] = pairs.get(other, 0.0) + np.linalg.norm(contacts.force[i, :3])

            def world_point(body, point):
                return (
                    Rotation.from_quat(state.orientation[0, body]).apply(point)
                    + state.position[0, body]
                )

            distance = np.dot(
                world_point(b, contacts.point1[i]) - world_point(a, contacts.point0[i]),
                contacts.normal[i],
            )
            penetration.append(max(0.0, -float(distance)))
        assert pairs[ids["left"]] > 0.5 and pairs[ids["right"]] > 0.5
        # A rigid plate would preload each 3 kN/m drive by ~1.5 N. Measure real
        # compression instead of treating a deeply intersecting pinch as success.
        assert max(penetration) < 0.0001
        record_property("mujoco_impratio", impratio)
        record_property("maximum_penetration_m", max(penetration))
        record_property("left_contact_force_n", float(pairs[ids["left"]]))
        record_property("right_contact_force_n", float(pairs[ids["right"]]))
        record_property(
            "tag_vertical_displacement_m",
            float(abs(state.position[0, ids["tag"], 2] - 0.04)),
        )
