"""Policy action control: native IK checked against URDF forward kinematics."""

import copy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation, Slerp

from sim_exam.core.control import ArmController, ArmIK
from sim_exam.core.physics import PhysicsEnvironment
from sim_exam.core.station import robot_link_poses
from tests.scene_cache import generate_scene


def targets(env, controller):
    values = env.runtime.joint_position_target_buffer.numpy()
    return values[
        controller.coords
        if len(values) == env.model.joint_coord_count
        else controller.dofs
    ]


def fk(robot, q):
    robot = copy.deepcopy(robot)
    robot["joints"] = {f"joint{i + 1}": value for i, value in enumerate(q[:6])}
    robot["gripper_opening"] = q[6] - q[7]
    poses = robot_link_poses(robot)
    return np.mean(
        [poses["link7"][:3, 3], poses["link8"][:3, 3]], axis=0
    ), Rotation.from_matrix(poses["link6"][:3, :3])


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("axis", range(3))
def test_ik_leaves_an_already_accurate_pose_at_its_current_joints(side, axis):
    scene = generate_scene("example")
    robot = scene.robots[side]
    arm = ArmIK(robot, scene.config["control"])
    joints = np.r_[[robot["joints"][f"joint{i}"] for i in range(1, 7)], 0.035, -0.035]
    position, rotation = arm.pose(joints)
    direction = np.eye(3)[axis]
    target = position + direction * arm.config["position_tolerance_m"] / 4
    desired = (
        Rotation.from_rotvec(direction * arm.config["rotation_tolerance_rad"] / 4)
        * rotation
    )
    result, diagnostics = arm.solve(joints, target, desired)
    np.testing.assert_array_equal(result, joints)
    assert diagnostics["position_error_m"] <= arm.config["position_tolerance_m"]
    assert diagnostics["rotation_error_rad"] <= arm.config["rotation_tolerance_rad"]


def test_arm_plan_rejects_invalid_inputs_and_holds_every_rejected_knot():
    scene = generate_scene("example")
    robot = scene.robots[0]
    arm = ArmIK(robot, scene.config["control"])
    joints = np.r_[[robot["joints"][f"joint{i}"] for i in range(1, 7)], 0.035, -0.035]
    initial = joints.copy()
    for q, delta in [
        (joints[:7], np.zeros(6)),
        (np.r_[joints[:7], np.nan], np.zeros(6)),
        (joints, np.zeros(5)),
        (joints, np.r_[np.zeros(5), np.inf]),
    ]:
        with pytest.raises(ValueError, match="finite"):
            arm.plan(q, delta)
    points, diagnostics = arm.plan(joints, np.r_[10, np.zeros(5)])
    assert not diagnostics["accepted"]
    np.testing.assert_array_equal(points, np.broadcast_to(joints, (21, 8)))
    np.testing.assert_array_equal(joints, initial)


def test_every_200hz_knot_matches_the_world_cartesian_path_without_moving_physics():
    scene = generate_scene("example")
    # Exercise all axes from an extended posture; the compact reset pose is
    # close to a lateral singularity and correctly rate-limits these commands.
    for robot in scene.robots:
        robot["joints"].update(joint2=1.2, joint3=-1.15, joint5=0.55)
    with PhysicsEnvironment(scene, device="cpu") as env:
        controller = ArmController(env)
        initial = targets(env, controller).copy()
        state = env.runtime.state.snapshot()
        action = np.array(
            [0.003, 0, 0, 0, 0, 0.01, 0.04, 0, -0.002, 0.001, 0, 0.005, 0, 0.05]
        )
        report = controller.prepare(env, action)
        assert all(r["accepted"] for r in report["arms"].values())
        np.testing.assert_allclose(np.diff(controller.times), 0.005, atol=1e-12)
        assert len(controller.points) == 21 and controller.times[-1] == 0.1
        for arm_index, robot in enumerate(scene.robots):
            arm = controller.arms[robot["id"]]
            speeds = (
                np.abs(
                    np.diff(
                        controller.points[:, arm_index * 8 : arm_index * 8 + 6], axis=0
                    )
                )
                * scene.config["control"]["controller_hz"]
            )
            assert np.all(
                speeds
                <= arm.velocity_limits[:6]
                + scene.config["control"]["velocity_limit_tolerance"]
            )
            start, rotation = fk(robot, initial[arm_index * 8 : arm_index * 8 + 8])
            delta = action[arm_index * 7 : arm_index * 7 + 7]
            desired = Rotation.from_euler("xyz", delta[3:6]) * rotation
            orientations = Slerp([0, 1], Rotation.concatenate([rotation, desired]))
            for i, row in enumerate(controller.points):
                position, actual = fk(robot, row[arm_index * 8 : arm_index * 8 + 8])
                np.testing.assert_allclose(
                    position, start + delta[:3] * i / 20, atol=5e-5
                )
                assert (actual.inv() * orientations(i / 20)).magnitude() < 0.001
        np.testing.assert_array_equal(env.runtime.state.body_q.numpy(), state.body_q)
        np.testing.assert_array_equal(targets(env, controller), initial)
        controller.apply(env, 0.007)
        np.testing.assert_allclose(
            targets(env, controller),
            controller.points[1] * 0.6 + controller.points[2] * 0.4,
            atol=1e-7,
        )
        assert env.runtime.time == 0


def test_zero_deltas_hold_commands_and_external_joint_commands_rebase_the_frame():
    scene = generate_scene("example")
    with PhysicsEnvironment(scene, device="cpu") as env:
        controller = ArmController(env)
        initial = targets(env, controller).copy()
        initial[0] = 0.15
        env.runtime.set_joint_targets(
            controller.dofs, initial, position_ids=controller.coords
        )
        action = [0] * 14
        action[6], action[13] = 0.025, 0.035
        result = controller.prepare(env, action)
        np.testing.assert_array_equal(
            controller.points[:, :6], np.broadcast_to(initial[:6], (21, 6))
        )
        np.testing.assert_array_equal(
            controller.points[:, 8:14], np.broadcast_to(initial[8:14], (21, 6))
        )
        point, _ = fk(scene.robots[0], initial[:8])
        np.testing.assert_allclose(
            result["arms"]["left"]["target_position"], point, atol=1e-6
        )
        controller.apply(env, 0.1, finished=True)
        travel = scene.config["control"]["gripper_speed_m_s"] / 10 / 2
        assert targets(env, controller)[6] == pytest.approx(initial[6] - travel)
        assert targets(env, controller)[14] == pytest.approx(initial[14] - travel)


def test_minimum_jerk_profile_preserves_endpoint_and_reduces_boundary_speed():
    scene = generate_scene("example")
    scene.config["control"]["interpolation"] = "minimum_jerk"
    for robot in scene.robots:
        robot["joints"].update(joint2=1.2, joint3=-1.15, joint5=0.55)
    with PhysicsEnvironment(scene, device="cpu") as env:
        controller = ArmController(env)
        report = controller.prepare(
            env, [0.005, 0, 0, 0, 0, 0, 0.04] + [0] * 6 + [0.07]
        )
        assert report["arms"]["left"]["accepted"]
        positions = np.array(
            [fk(scene.robots[0], row[:8])[0] for row in controller.points]
        )
        np.testing.assert_allclose(
            positions[-1] - positions[0], [0.005, 0, 0], atol=5e-5
        )
        speeds = np.linalg.norm(np.diff(positions, axis=0), axis=1) / 0.005
        assert max(speeds[0], speeds[-1]) < speeds[10] * 0.1
        assert speeds[10] < 2 * 0.005 / 0.1
        assert env.runtime.time == 0


def test_unreachable_arm_holds_while_the_other_arm_and_clock_continue():
    scene = generate_scene("example")
    with PhysicsEnvironment(scene, device="cpu") as env:
        controller = ArmController(env)
        before = targets(env, controller).copy()
        state = env.step(action=[10, 0, 0, 0, 0, 0, 0.03, 0.002, 0, 0, 0, 0, 0, 0.07])
        assert state["time"] == pytest.approx(0.1)
        assert not state["control"]["arms"]["left"]["accepted"]
        assert state["control"]["arms"]["right"]["accepted"]
        after = targets(env, controller)
        np.testing.assert_array_equal(after[:6], before[:6])
        assert after[6] == pytest.approx(
            before[6] - scene.config["control"]["gripper_speed_m_s"] / 20
        )
        assert np.linalg.norm(after[8:14] - before[8:14]) > 1e-4
        recovered = env.step(
            action=[0.002, 0, 0, 0, 0, 0, 0.03] + [0, 0, 0, 0, 0, 0, 0.07]
        )
        assert recovered["control"]["arms"]["left"]["accepted"]
        assert recovered["time"] == pytest.approx(0.2)
        np.testing.assert_array_equal(
            env.runtime.state.snapshot().joint_target_velocity[controller.dofs], 0
        )


def test_malformed_actions_do_not_advance_or_change_targets():
    with PhysicsEnvironment(generate_scene("example"), device="cpu") as env:
        initial = env.runtime.joint_position_target_buffer.numpy().copy()
        before = env.runtime.state.body_q.numpy().copy()
        for action in [[0] * 13, [float("nan")] * 14, [0] * 6 + [0.2] + [0] * 7]:
            with pytest.raises(ValueError):
                env.step(action=action)
            assert env.runtime.time == 0
            np.testing.assert_array_equal(
                env.runtime.joint_position_target_buffer.numpy(), initial
            )
            np.testing.assert_array_equal(env.runtime.state.body_q.numpy(), before)
        with pytest.raises(ValueError, match="0.1-second"):
            env.step(0.2, action=[0] * 14)
        with pytest.raises(ValueError, match="action_mode"):
            env.step(action=[0] * 14, action_mode="ee")
        # A joint action lasts whole controller periods (5 ms).
        with pytest.raises(ValueError, match="controller periods"):
            env.step(0.004, action=[0] * 14, action_mode="joint")
        assert env.runtime.time == 0
        np.testing.assert_array_equal(
            env.runtime.joint_position_target_buffer.numpy(), initial
        )


def test_joint_position_and_velocity_limits_are_enforced():
    scene = generate_scene("example")
    for robot in scene.robots:
        robot["joints"].update(joint2=1.2, joint3=-1.15, joint5=0.55)
    with PhysicsEnvironment(scene, device="cpu") as env:
        controller = ArmController(env)
        for side, arm in controller.arms.items():
            joints = controller.joint_indices[side]
            dofs = env.model.joint_qd_start.numpy()[joints]
            np.testing.assert_allclose(
                arm.lower, env.model.joint_limit_lower.numpy()[dofs]
            )
            np.testing.assert_allclose(
                arm.upper, env.model.joint_limit_upper.numpy()[dofs]
            )
        # A physically reachable distant target can still exceed actuator speed.
        report = controller.prepare(env, [0, 0, 0, 0, 0, 1.5, 0.07] * 2)
        assert all(not r["accepted"] for r in report["arms"].values())
        assert all(
            r["reason"] == "joint_velocity_limits" for r in report["arms"].values()
        )


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_pose_commands_move_the_actual_arm_relative_to_the_passive_baseline(device):
    scene = generate_scene("example")
    with PhysicsEnvironment(scene, device=device) as baseline:
        reference = baseline.step(0.1)
    with PhysicsEnvironment(scene, device=device) as controlled:
        result = controlled.step(
            action=[0.006, 0, 0, 0, 0, 0, 0.07] + [0, 0, 0, 0, 0, 0, 0.07]
        )
        assert result["control"]["arms"]["left"]["accepted"]
        assert (
            result["grippers"]["left"]["position"][0]
            - reference["grippers"]["left"]["position"][0]
            > 0.001
        )
        np.testing.assert_allclose(
            result["grippers"]["right"]["position"],
            reference["grippers"]["right"]["position"],
            atol=0.0001,
        )


def test_policy_step_respects_the_episode_deadline():
    scene = generate_scene("example")
    scene.config["limits"]["timeout_s"] = 0.15
    with PhysicsEnvironment(scene, device="cpu") as env:
        action = [0, 0, 0, 0, 0, 0, 0.07] * 2
        assert env.step(action=action)["time"] == pytest.approx(0.1)
        assert env.step(action=action)["time"] == pytest.approx(0.15)
        assert env.step(action=action)["time"] == pytest.approx(0.15)


@pytest.mark.parametrize("profile", ["linear", "minimum_jerk"])
def test_large_gripper_goals_continue_at_bounded_speed_across_actions(profile):
    scene = generate_scene("example")
    scene.config["control"]["interpolation"] = profile
    with PhysicsEnvironment(scene, device="cpu") as env:
        controller = ArmController(env)
        speed = scene.config["control"]["gripper_speed_m_s"]
        for goal in [0.0] * 8 + [0.07] * 8 + [0.068] * 2:
            initial = targets(env, controller).copy()
            controller.prepare(env, [0] * 6 + [goal] + [0] * 6 + [goal])
            for offset in (0, 8):
                openings = (
                    controller.points[:, offset + 6] - controller.points[:, offset + 7]
                )
                assert (
                    np.max(np.abs(np.diff(openings)) / np.diff(controller.times))
                    <= speed + 1e-8
                )
                assert openings.min() >= min(openings[0], goal) - 1e-8
                assert openings.max() <= max(openings[0], goal) + 1e-8
                expected = openings[0] + np.clip(
                    goal - openings[0], -speed / 10, speed / 10
                )
                assert openings[-1] == pytest.approx(expected)
                np.testing.assert_array_equal(
                    controller.points[:, offset : offset + 6],
                    np.broadcast_to(initial[offset : offset + 6], (21, 6)),
                )
            controller.apply(env, 0.1, finished=True)
        assert targets(env, controller)[6] * 2 == pytest.approx(0.068)
        assert env.runtime.time == 0


def joint_action(arm_targets, openings=(0.07, 0.07)):
    return np.r_[arm_targets[:6], openings[0], arm_targets[8:14], openings[1]]


def test_joint_targets_are_clipped_to_limits_and_approached_at_bounded_speed():
    scene = generate_scene("example")
    with PhysicsEnvironment(scene, device="cpu") as env:
        controller = ArmController(env)
        before = targets(env, controller).copy()
        goal = before.copy()
        goal[:6] += [0.006, -0.005, 0.004, 0, 0.002, -0.003]
        goal[8] = controller.arms["right"].upper[0] + 1
        report = controller.prepare_joint(env, joint_action(goal), 0.04)
        assert report["mode"] == "joint" and report["duration_s"] == 0.04
        assert len(controller.points) == 9 and controller.times[-1] == 0.04
        left, right = report["arms"]["left"], report["arms"]["right"]
        assert left["accepted"] and right["accepted"]
        assert not left["joint_limited"] and not left["speed_limited"]
        assert not left["accel_limited"]
        np.testing.assert_allclose(controller.points[-1, :6], goal[:6])
        assert right["joint_limited"] and right["speed_limited"]
        assert right["accel_limited"]
        for index, arm in enumerate(controller.arms.values()):
            path = controller.points[:, index * 8 : index * 8 + 6]
            speeds = np.abs(np.diff(path, axis=0)) / 0.005
            assert np.all(speeds <= arm.velocity_limits[:6] + 1e-9)
            # A straight joint-space line: every knot is the same fraction along.
            np.testing.assert_allclose(
                path, path[0] + np.outer(controller.times / 0.04, path[-1] - path[0])
            )
        # From rest, one action may change a joint speed by 0.5 rad/s.
        assert controller.points[-1, 8] - before[8] == pytest.approx(0.5 * 0.04)
        np.testing.assert_array_equal(controller.points[-1, 9:14], before[9:14])
        assert env.runtime.time == 0


def test_repeated_joint_steps_reach_a_distant_target_and_modes_can_alternate():
    scene = generate_scene("example")
    with PhysicsEnvironment(scene, device="cpu") as env:
        controller = ArmController(env)
        goal = targets(env, controller).copy()
        start = env.arm_joint_positions()
        goal[0] += 0.3
        goal[8] -= 0.3
        action = joint_action(goal, openings=(0.03, 0.07))
        for index in range(1, 26):
            state = env.step(0.04, action=action, action_mode="joint")
            assert state["time"] == pytest.approx(0.04 * index)
            assert state["control"]["mode"] == "joint"
        np.testing.assert_allclose(targets(env, env._controller)[:6], goal[:6])
        np.testing.assert_allclose(targets(env, env._controller)[8:14], goal[8:14])
        assert targets(env, env._controller)[6] * 2 == pytest.approx(0.03)
        moved = env.arm_joint_positions() - start
        assert moved[0] > 0.25 and moved[6] < -0.25
        state = env.step(action=[0, 0, 0.002, 0, 0, 0, 0.03] + [0] * 6 + [0.07])
        assert state["time"] == pytest.approx(1.1)
        assert state["control"]["mode"] == "delta_tcp"
        assert state["control"]["arms"]["left"]["accepted"]
        assert len(env._controller.points) == 21


def commanded_poses(env, controller):
    joints = targets(env, controller)
    return [
        arm.pose(joints[index * 8 : index * 8 + 8])
        for index, arm in enumerate(controller.arms.values())
    ]


def tcp_action(poses, openings=(0.07, 0.07)):
    return np.concatenate(
        [
            [*position, *rotation.as_euler("xyz"), opening]
            for (position, rotation), opening in zip(poses, openings)
        ]
    )


def test_tcp_poses_become_speed_limited_joint_lines_or_hold_the_arm():
    scene = generate_scene("example")
    with PhysicsEnvironment(scene, device="cpu") as env:
        controller = ArmController(env)
        before = targets(env, controller).copy()
        (left_p, left_r), (right_p, right_r) = commanded_poses(env, controller)
        position_tolerance = controller.config["position_tolerance_m"]
        rotation_tolerance = controller.config["rotation_tolerance_rad"]

        # The left pose is within one step; nothing solves 100 m above the right.
        near = left_p + [0.001, 0, 0.0005]
        action = tcp_action(
            [(near, left_r), (right_p + [0, 0, 100.0], right_r)], openings=(0.03, 0.07)
        )
        report = controller.prepare_tcp(env, action, 0.04)
        assert report["mode"] == "tcp" and report["duration_s"] == 0.04
        assert len(controller.points) == 9 and controller.times[-1] == 0.04
        left, right = report["arms"]["left"], report["arms"]["right"]
        assert left["accepted"] and left["target_fraction"] == 1
        assert not left["speed_limited"]
        position, rotation = controller.arms["left"].pose(controller.points[-1, :8])
        np.testing.assert_allclose(position, near, atol=position_tolerance)
        assert (rotation.inv() * left_r).magnitude() <= rotation_tolerance
        path = controller.points[:, :6]
        np.testing.assert_allclose(
            path, path[0] + np.outer(controller.times / 0.04, path[-1] - path[0])
        )
        assert left["gripper_commanded_opening_m"] == pytest.approx(0.066)
        assert not right["accepted"] and right["target_fraction"] == 0
        assert right["reason"] in {"joint_limits", "unreachable_pose"}
        np.testing.assert_array_equal(
            controller.points[:, 8:14], np.broadcast_to(before[8:14], (9, 6))
        )

        # The commanded pose itself: no joint moves.
        report = controller.prepare_tcp(
            env, tcp_action([(left_p, left_r), (right_p, right_r)]), 0.04
        )
        assert all(
            arm["accepted"] and arm["target_fraction"] == 1 and not arm["speed_limited"]
            for arm in report["arms"].values()
        )
        arms = np.r_[0:6, 8:14]
        np.testing.assert_array_equal(
            controller.points[:, arms], np.broadcast_to(before[arms], (9, 12))
        )

        # One metre ahead is out of reach: the arms head for part of the way,
        # within the speed limits and, from rest, a change of 0.5 rad/s.
        far = tcp_action(
            [(left_p + [1.0, 0, 0], left_r), (right_p + [1.0, 0, 0], right_r)]
        )
        report = controller.prepare_tcp(env, far, 0.04)
        for index, (arm, diagnostics) in enumerate(
            zip(controller.arms.values(), report["arms"].values())
        ):
            assert diagnostics["accepted"] and diagnostics["speed_limited"]
            assert 0 < diagnostics["target_fraction"] < 1
            path = controller.points[:, index * 8 : index * 8 + 6]
            speeds = np.abs(np.diff(path, axis=0)) / 0.005
            assert np.all(speeds <= arm.velocity_limits[:6] + 1e-9)
            assert diagnostics["accel_limited"]
            assert np.max(speeds) == pytest.approx(0.5)

        with pytest.raises(ValueError, match="controller periods"):
            controller.prepare_tcp(env, far, 0.004)
        assert env.runtime.time == 0


def test_repeated_tcp_steps_reach_a_distant_pose():
    scene = generate_scene("example")
    with PhysicsEnvironment(scene, device="cpu") as env:
        controller = ArmController(env)
        start = commanded_poses(env, controller)
        goal = [(position + [0.2, 0, 0], rotation) for position, rotation in start]
        action = tcp_action(goal, openings=(0.03, 0.07))
        state = env.step(0.04, action=action, action_mode="tcp")
        assert state["control"]["mode"] == "tcp"
        assert all(
            arm["accepted"] and arm["target_fraction"] == 1 and arm["speed_limited"]
            for arm in state["control"]["arms"].values()
        )
        for _ in range(59):
            state = env.step(0.04, action=action, action_mode="tcp")
        assert state["time"] == pytest.approx(2.4)
        assert not any(
            arm["speed_limited"] or arm["accel_limited"]
            for arm in state["control"]["arms"].values()
        )
        for (position, rotation), (target, wanted) in zip(
            commanded_poses(env, env._controller), goal
        ):
            np.testing.assert_allclose(
                position, target, atol=controller.config["position_tolerance_m"]
            )
            assert (rotation.inv() * wanted).magnitude() <= controller.config[
                "rotation_tolerance_rad"
            ]
        assert targets(env, env._controller)[6] * 2 == pytest.approx(0.03)
        for (position, _), side in zip(start, ["left", "right"]):
            assert state["grippers"][side]["position"][0] - position[0] > 0.1


def test_absolute_actions_hold_the_joint_acceleration_bound():
    scene = generate_scene("example")
    with PhysicsEnvironment(scene, device="cpu") as env:
        controller = ArmController(env)
        goal = targets(env, controller).copy()
        goal[1] += 0.4
        action = joint_action(goal)
        commanded = []
        for _ in range(25):
            env.step(0.04, action=action, action_mode="joint")
            commanded.append(targets(env, env._controller)[1])
        steps = np.diff(commanded)
        assert np.abs(np.diff(steps)).max() <= 0.02 + 1e-6
        assert np.abs(steps[4:] - steps[:-4]).max() <= 4 * 0.008 + 1e-6
        assert env._controller.increments

        env.step(0.1, action=np.zeros(14), action_mode="delta_tcp")
        assert not env._controller.increments
