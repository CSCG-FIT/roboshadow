"""Servo references retain feedforward while physical limits remain active."""

import numpy as np
import pytest

from sim_exam.core.control import ArmController
from sim_exam.core.physics import PhysicsEnvironment, station_label
from tests.scene_cache import generate_scene


def _outside_action(scene, model):
    joints = {station_label(label): i for i, label in enumerate(model.joint_label)}
    starts = model.joint_qd_start.numpy()
    lower = model.joint_limit_lower.numpy()
    upper = model.joint_limit_upper.numpy()
    action = []
    driven = []
    for index, robot in enumerate(scene.robots):
        dof = int(starts[joints[f"{robot['id']}/joint1"]])
        target = float(upper[dof] + 0.2 if index == 0 else lower[dof] - 0.2)
        values = [robot["joints"][f"joint{i}"] for i in range(1, 7)]
        values[0] = target
        action.extend([*values, robot["gripper_opening"]])
        driven.append((dof, target))
    return np.asarray(action), driven


def test_joint_sample_keeps_servo_references_and_joint_planning_keeps_limits():
    scene = generate_scene("example", 1, 0)
    with PhysicsEnvironment(scene, device="cpu") as env:
        controller = ArmController(env)
        try:
            action, driven = _outside_action(scene, env.model)
            before = env.runtime.state.body_q.numpy().copy()
            controller.prepare_joint_sample(env, action, env.dt)
            controller.apply(env, 0)
            commanded = env.runtime.joint_position_target_buffer.numpy()
            coordinate_layout = len(commanded) == env.model.joint_coord_count
            indices = controller.coords if coordinate_layout else controller.dofs
            for arm, (_, target) in enumerate(driven):
                assert commanded[indices[arm * 8]] == pytest.approx(target)
            np.testing.assert_array_equal(env.runtime.state.body_q.numpy(), before)
            assert env.runtime.time == 0

            # The default runtime interface and the ordinary joint mode keep
            # their geometric target validation and bounded trajectory.
            with pytest.raises(ValueError, match="joint limit"):
                env.runtime.set_joint_targets([driven[0][0]], [driven[0][1]])
            controller.prepare_joint(env, action, 0.04)
            controller.apply(env, 0.04, finished=True)
            commanded = env.runtime.joint_position_target_buffer.numpy()[indices]
            lower = env.model.joint_limit_lower.numpy()[controller.dofs]
            upper = env.model.joint_limit_upper.numpy()[controller.dofs]
            assert np.all(commanded >= lower - 1e-6)
            assert np.all(commanded <= upper + 1e-6)
        finally:
            controller.close()


def test_servo_jaw_reference_is_not_a_geometric_opening():
    scene = generate_scene("example", 1, 0)
    with PhysicsEnvironment(scene, device="cpu") as env:
        controller = ArmController(env)
        try:
            action = np.array(
                [
                    value
                    for robot in scene.robots
                    for value in (
                        *[robot["joints"][f"joint{j}"] for j in range(1, 7)],
                        robot["gripper_opening"],
                    )
                ]
            )
            action[[6, 13]] = [-0.012, 0.12]
            before = env.runtime.state.body_q.numpy().copy()
            controller.prepare_joint_sample(env, action, env.dt)
            controller.apply(env, 0)
            commanded = env.runtime.joint_position_target_buffer.numpy()
            ids = (
                controller.coords
                if len(commanded) == env.model.joint_coord_count
                else controller.dofs
            )
            np.testing.assert_allclose(
                commanded[ids][[6, 7, 14, 15]], [-0.006, 0.006, 0.06, -0.06]
            )
            np.testing.assert_array_equal(env.runtime.state.body_q.numpy(), before)
            with pytest.raises(ValueError, match="opening within its physical limits"):
                controller.prepare_joint(env, action, 0.04)
            action[[6, 13]] = 0.04
            controller.prepare_joint(env, action, 0.04)
            controller.apply(env, 0, finished=True)
            assert env.runtime.time == 0
        finally:
            controller.close()


@pytest.mark.gpu
def test_native_piper_servo_ctrl_is_not_clipped_and_keeps_joint_effort_limits():
    scene = generate_scene("example", 1, 0)
    scene.config["params"].update(physics_solver="rigid", cuda_graph_per_substep=True)
    with PhysicsEnvironment(scene, device="cuda:0") as env:
        action, driven = _outside_action(scene, env.model)
        env.step(env.dt, action=action, action_mode="joint_sample")
        backend = env.runtime.backend_solver
        native = backend.rigid_model
        trnid = native.actuator_trnid.numpy()
        ctrllimited = native.actuator_ctrllimited.numpy()
        jnt_limited = native.jnt_limited.numpy()
        jnt_range = native.jnt_range.numpy()[0]
        jnt_actfrclimited = native.jnt_actfrclimited.numpy()
        jnt_actfrcrange = native.jnt_actfrcrange.numpy()[0]
        jnt_dofadr = native.jnt_dofadr.numpy()
        native_dofs = backend.rigid_jnt_to_dof.numpy()[0]
        measured_ctrl = backend.rigid_data.ctrl.numpy()[0]
        measured_effort = backend.rigid_data.qfrc_actuator.numpy()[0]
        lower = env.model.joint_limit_lower.numpy()
        upper = env.model.joint_limit_upper.numpy()
        effort = env.model.joint_effort_limit.numpy()
        for dof, target in driven:
            joint = int(np.flatnonzero(native_dofs == dof)[0])
            actuator = int(np.flatnonzero(trnid[:, 0] == joint)[0])
            assert not ctrllimited[actuator]
            assert measured_ctrl[actuator] == pytest.approx(target)
            assert jnt_limited[joint]
            np.testing.assert_allclose(jnt_range[joint], [lower[dof], upper[dof]])
            assert jnt_actfrclimited[joint]
            np.testing.assert_allclose(
                jnt_actfrcrange[joint], [-effort[dof], effort[dof]]
            )
            # The intentionally large PD error saturates at the original
            # actuator effort bound, within float32 conversion roundoff.
            assert abs(measured_effort[jnt_dofadr[joint]]) == pytest.approx(
                float(effort[dof]), rel=1e-6, abs=1e-6
            )


@pytest.mark.gpu
@pytest.mark.parametrize("requested_force", [12.0, 40.0])
def test_jaw_servo_reference_encodes_force_with_original_motor_and_joint_limits(
    requested_force,
):
    scene = generate_scene("R1", 1, 0)
    scene.bodies = []
    scene.assets = {}
    # This motor-only fixture omits the objects and their authored contacts.
    scene.contact_pairs = []
    for index, robot in enumerate(scene.robots):
        position = 0.002 if index == 0 else 0.048
        robot["joints"].update(joint7=position, joint8=-position)
        robot["gripper_opening"] = 2 * position
        robot["joint_velocities"] = dict.fromkeys(robot["joints"], 0.0)
    with PhysicsEnvironment(scene, device="cuda:0") as env:
        action = []
        driven = []
        names = {
            station_label(label): j for j, label in enumerate(env.model.joint_label)
        }
        for index, robot in enumerate(scene.robots):
            drive = robot["joint_actuation"]["joint7"]
            assert drive["kd"] == 0
            force = requested_force * (-1 if index == 0 else 1)
            target = robot["joints"]["joint7"] + force / drive["kp"]
            action.extend(
                [*[robot["joints"][f"joint{j}"] for j in range(1, 7)], 2 * target]
            )
            dof = env.model.joint_qd_start.numpy()[names[f"{robot['id']}/joint7"]]
            driven.append((int(dof), target, force, drive["effort_limit"]))
        assert action[6] < 0 and action[13] > 0.1
        env.step(env.dt, action=action, action_mode="joint_sample")
        backend = env.runtime.backend_solver
        native = backend.rigid_model
        trnid = native.actuator_trnid.numpy()
        ctrllimited = native.actuator_ctrllimited.numpy()
        jnt_limited = native.jnt_limited.numpy()
        jnt_range = native.jnt_range.numpy()[0]
        jnt_actfrcrange = native.jnt_actfrcrange.numpy()[0]
        jnt_dofadr = native.jnt_dofadr.numpy()
        native_dofs = backend.rigid_jnt_to_dof.numpy()[0]
        controls = backend.rigid_data.ctrl.numpy()[0]
        forces = backend.rigid_data.qfrc_actuator.numpy()[0]
        lower = env.model.joint_limit_lower.numpy()
        upper = env.model.joint_limit_upper.numpy()
        for dof, target, request, capacity in driven:
            joint = int(np.flatnonzero(native_dofs == dof)[0])
            actuator = int(np.flatnonzero(trnid[:, 0] == joint)[0])
            assert not ctrllimited[actuator]
            assert controls[actuator] == pytest.approx(target, abs=1e-7)
            assert jnt_limited[joint]
            np.testing.assert_allclose(jnt_range[joint], [lower[dof], upper[dof]])
            np.testing.assert_allclose(jnt_actfrcrange[joint], [-capacity, capacity])
            assert forces[jnt_dofadr[joint]] == pytest.approx(
                np.clip(request, -capacity, capacity), rel=1e-5, abs=1e-5
            )
