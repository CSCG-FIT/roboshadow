"""Policy actions for the two Piper arms, in one of four 14-D modes.

``delta_tcp``: delta end-effector commands. Each 0.1 s action is interpolated
into 200 Hz joint targets with device-local IK on geometry-free arm chains
(cuRobo on CUDA, solver ChainIK on CPU).

``joint``: absolute joint targets, six angles and the jaw opening per arm,
approached in a straight joint-space line over a caller-chosen number of
200 Hz controller periods.

``tcp``: absolute end-effector poses laid out like the proprioception: TCP
position, wrist xyz Euler angles and the jaw opening per arm. Each pose is
solved with the same IK and its solution approached like a ``joint`` target.

``joint_sample``: servo references (six joint angles and the jaw reference per
arm) held for whole physics steps, without interpolation or slew limits.

Settings live in ``sim_exam/core/task-control.json`` and can be overridden per
task level.
"""

import copy
import json
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from sim_exam.core.physics import station_label
from sim_exam.paths import asset_root


@lru_cache(maxsize=1)
def _control_defaults():
    return json.loads(Path(__file__).with_name("task-control.json").read_text())


def control_defaults():
    """Default controller settings (a fresh copy)."""
    return copy.deepcopy(_control_defaults())


# An absolute pose whose IK fails is approached along the straight line toward
# it: the step is halved, at most this many times, until it solves.
TCP_BACKOFF_HALVINGS = 5
# Rejections that another IK solution of the same knots can avoid.
IK_MISSES = {"joint_velocity_limits", "joint_limits", "unreachable_pose"}


class ArmIK:
    """A geometry-free copy of the physical arm's URDF kinematic chain."""

    def __init__(self, robot, config, *, device="cpu"):
        import newton
        import warp as wp

        from simphysica.solvers.chain_ik import ChainIK
        from simphysica.solvers.kinematics import prepare_chain_fk

        self.config = config
        self.robot = robot
        self.device = str(device)
        self.gpu_ik = None
        self.plan_cache = None
        document = ET.parse(asset_root() / robot["urdf"]).getroot()
        for link in document.findall("link"):
            for node in [*link.findall("visual"), *link.findall("collision")]:
                link.remove(node)
        builder = newton.ModelBuilder()
        builder.add_urdf(
            ET.tostring(document, encoding="unicode"),
            floating=False,
            xform=wp.transform(robot["position"], robot["quaternion"]),
            collapse_fixed_joints=True,
        )
        for index, label in enumerate(builder.joint_label):
            name = label.rsplit("/", 1)[-1]
            if name in robot.get("joint_limits", {}):
                dof = builder.joint_qd_start[index]
                builder.joint_limit_lower[dof], builder.joint_limit_upper[dof] = robot[
                    "joint_limits"
                ][name]
        self.model = builder.finalize(device="cpu")
        self.chain_fk = prepare_chain_fk(self.model)
        self.indices = [
            next(
                i
                for i, name in enumerate(self.model.joint_label)
                if name.rsplit("/", 1)[-1] == f"joint{number}"
            )
            for number in range(1, 9)
        ]
        self.coords = self.model.joint_q_start.numpy()[self.indices]
        self.dofs = self.model.joint_qd_start.numpy()[self.indices]
        self.lower = self.model.joint_limit_lower.numpy()[self.dofs]
        self.upper = self.model.joint_limit_upper.numpy()[self.dofs]
        # Newton's URDF importer currently leaves velocity limits at defaults.
        # Read the actuator limits from the same authoritative source directly.
        self.velocity_limits = np.array(
            [
                float(
                    document.find(f"joint[@name='joint{number}']/limit").get("velocity")
                )
                for number in range(1, 9)
            ]
        )
        self.link = next(
            i
            for i, name in enumerate(self.model.body_label)
            if name.rsplit("/", 1)[-1] == "link6"
        )
        self.state = self.model.state()
        self.fk_q = wp.empty(
            self.model.joint_coord_count, dtype=wp.float32, device="cpu"
        )
        self.chain_ik = ChainIK(
            self.model,
            self.link,
            config["tcp_offset_m"],
            position_weight=config["ik_position_weight"],
            rotation_weight=config["ik_rotation_weight"],
        )

    def _update_link_state(self, joints):
        q = self.model.joint_q.numpy().copy()
        q[self.coords] = joints
        self.fk_q.assign(q)
        self.chain_fk.eval(self.fk_q, self.model.joint_qd, self.state)

    def pose(self, joints):
        self._update_link_state(joints)
        transform = self.state.body_q.numpy()[self.link]
        rotation = Rotation.from_quat(transform[3:])
        return transform[:3] + rotation.apply(self.config["tcp_offset_m"]), rotation

    def link_transforms(self, joints):
        """World 4 x 4 transforms of ``link1`` .. ``link8`` at the eight joint values."""
        self._update_link_state(joints)
        out = {}
        for index, label in enumerate(self.model.body_label):
            transform = self.state.body_q.numpy()[index]
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_quat(transform[3:]).as_matrix()
            matrix[:3, 3] = transform[:3]
            out[label.rsplit("/", 1)[-1]] = matrix
        return out

    def _qualify_pose(self, joints, position, rotation):
        finite = bool(np.isfinite(joints).all())
        limited = finite and bool(
            np.all(joints >= self.lower - self.config["joint_limit_tolerance_rad"])
            and np.all(joints <= self.upper + self.config["joint_limit_tolerance_rad"])
        )
        if not limited:
            invalid = np.flatnonzero(
                (joints < self.lower - self.config["joint_limit_tolerance_rad"])
                | (joints > self.upper + self.config["joint_limit_tolerance_rad"])
            )
            return None, {
                "reason": "joint_limits" if finite else "nonfinite_ik",
                "joint_limit_violations": [
                    {
                        "joint": f"joint{index + 1}",
                        "position_rad": float(joints[index]),
                        "lower_rad": float(self.lower[index]),
                        "upper_rad": float(self.upper[index]),
                    }
                    for index in invalid
                ],
            }
        solution = np.clip(joints, self.lower, self.upper)
        actual_position, actual_rotation = self.pose(solution)
        error = float(np.linalg.norm(actual_position - position))
        angle = float((actual_rotation.inv() * rotation).magnitude())
        diagnostics = {"position_error_m": error, "rotation_error_rad": angle}
        if (
            not np.isfinite(error + angle)
            or error > self.config["position_tolerance_m"]
            or angle > self.config["rotation_tolerance_rad"]
        ):
            return None, {**diagnostics, "reason": "unreachable_pose"}
        return solution, diagnostics

    def _solve_iterations(self, joints, position, rotation, iterations):
        q = self.model.joint_q.numpy().copy()
        q[self.coords] = joints
        # Each budget starts from the supplied seed with fresh damping.
        solved_q = self.chain_ik.solve(q, position, rotation.as_quat(), iterations)
        solution = solved_q[self.coords].astype(float)
        # Finger coordinates are independent of the wrist objectives.
        solution[6:] = joints[6:]
        return self._qualify_pose(solution, position, rotation)

    def solve(self, joints, position, rotation):
        """Meet the configured pose accuracy without unnecessary joint motion."""
        initial = np.asarray(joints, float)
        current, diagnostics = self._qualify_pose(initial, position, rotation)
        if current is not None:
            return current, diagnostics
        if self.device.startswith("cuda"):
            solution = self._cuda_solver().solve(
                np.asarray(position)[None], rotation, initial[None, :6]
            )[0]
            solved = self._qualify_pose(
                np.r_[solution, initial[6:]], position, rotation
            )
            if solved[0] is not None:
                return solved
        return self._solve_iterations(
            initial, position, rotation, self.config["ik_iterations"]
        )

    def _cuda_solver(self):
        if self.gpu_ik is None:
            from sim_exam.core.curobo import CuroboIK

            self.gpu_ik = CuroboIK(self.robot, self.config, self.device)
        return self.gpu_ik

    def _plan_cuda(self, initial, origin, orientation, delta, times, interpolation):
        fractions = times[1:] * self.config["policy_hz"]
        if interpolation == "minimum_jerk":
            fractions = fractions**3 * (10 - 15 * fractions + 6 * fractions**2)
        desired = Rotation.from_euler("xyz", delta[3:]) * orientation
        rotations = Slerp([0, 1], Rotation.concatenate([orientation, desired]))(
            fractions
        )
        targets = origin + fractions[:, None] * delta[:3]
        points = np.broadcast_to(initial, (len(times), len(initial))).copy()
        diagnostics = {
            "accepted": True,
            "ik_backend": "curobo",
            "target_position": (origin + delta[:3]).tolist(),
            "target_quaternion": desired.as_quat().tolist(),
            "position_error_m": 0.0,
            "rotation_error_rad": 0.0,
        }
        # A small Cartesian correction can still require substantial joint
        # travel near a singular configuration. Solve it to the optimizer's
        # tighter accuracy instead of treating the existing pose as its goal.
        proposal = self._cuda_solver().solve(
            targets[-1:], rotations[-1:], initial[None, :6]
        )[0]
        endpoint, residual = self._qualify_pose(
            np.r_[proposal, initial[6:]], targets[-1], rotations[-1]
        )
        if endpoint is None:
            return points, {
                **diagnostics,
                **residual,
                "accepted": False,
                "ik_candidates": self._cuda_solver().last_candidates,
                "initial_joints": initial.tolist(),
            }
        seeds = initial[:6] + fractions[:, None] * (endpoint[:6] - initial[:6])

        def qualify(solutions):
            previous = initial
            for index, (joints, position, rotation) in enumerate(
                zip(solutions, targets, rotations), 1
            ):
                current, residual = self._qualify_pose(
                    np.r_[joints, initial[6:]], position, rotation
                )
                if current is None:
                    return {**residual, "failed_sample": index}
                speed = (
                    np.abs(current[:6] - previous[:6]) * self.config["controller_hz"]
                )
                if np.any(
                    speed
                    > self.velocity_limits[:6] + self.config["velocity_limit_tolerance"]
                ):
                    limiting = int(np.argmax(speed / self.velocity_limits[:6]))
                    return {
                        "reason": "joint_velocity_limits",
                        "failed_sample": index,
                        "joint": f"joint{limiting + 1}",
                        "requested_joint_speed_rad_s": float(speed[limiting]),
                        "joint_speed_limit_rad_s": float(
                            self.velocity_limits[limiting]
                        ),
                    }
                diagnostics["position_error_m"] = max(
                    diagnostics["position_error_m"], residual["position_error_m"]
                )
                diagnostics["rotation_error_rad"] = max(
                    diagnostics["rotation_error_rad"], residual["rotation_error_rad"]
                )
                points[index] = current
                previous = current
            return None

        # A joint interpolation is usable only when every original Cartesian
        # knot meets the unchanged pose and actuator limits. Otherwise solve
        # all twenty Cartesian knots together, on the same endpoint branch.
        if qualify(seeds) is None:
            return points, diagnostics
        solutions = self._cuda_solver().solve(
            targets, rotations, seeds, near_seeds=True
        )
        diagnostics["position_error_m"] = 0.0
        diagnostics["rotation_error_rad"] = 0.0
        failure = qualify(solutions)
        if failure is not None:
            return np.broadcast_to(initial, points.shape).copy(), {
                **diagnostics,
                **failure,
                "accepted": False,
                "ik_candidates": (
                    self._cuda_solver().last_candidates[failure["failed_sample"] - 1]
                    if len(self._cuda_solver().last_candidates)
                    >= failure["failed_sample"]
                    else []
                ),
                "initial_joints": initial.tolist(),
                "endpoint_joints": endpoint.tolist(),
            }
        return points, diagnostics

    def close(self):
        self.plan_cache = None
        if self.gpu_ik is not None:
            self.gpu_ik.close()
            self.gpu_ik = None

    def _solve_guided(self, joints, position, rotation):
        initial = np.asarray(joints, float)
        current, diagnostics = self._qualify_pose(initial, position, rotation)
        if current is not None:
            return current, diagnostics
        # Only the alternative path needs the first adequate solution near
        # its endpoint branch. Keep ordinary solves at their full budget.
        for budget in range(1, self.config["ik_iterations"] + 1):
            solution, diagnostics = self._solve_iterations(
                initial, position, rotation, budget
            )
            if solution is not None:
                return solution, diagnostics
        return None, diagnostics

    def approach(self, joints, position, rotation, reach):
        """Joint goal for an absolute pose, or for the nearest part of the way to it.

        The pose is solved from ``joints``. If that fails, the largest of 1/2,
        1/4, ... of the straight line toward it that solves is taken instead,
        halving at most ``TCP_BACKOFF_HALVINGS`` times; from there the goal is
        doubled back toward the pose while the arm could still get that far
        in one action (``reach``, the joint travel available to it). Returns
        the goal (``None`` when nothing solved), the fraction of the way it
        covers and the IK diagnostics.
        """
        initial = np.asarray(joints, float)
        origin, orientation = self.pose(initial)
        rotations = Slerp([0, 1], Rotation.concatenate([orientation, rotation]))

        def solve(seed, fraction):
            return self.solve(
                seed, origin + fraction * (position - origin), rotations(fraction)
            )

        fraction = 1.0
        for _ in range(TCP_BACKOFF_HALVINGS + 1):
            goal, diagnostics = solve(initial, fraction)
            if goal is not None:
                break
            fraction /= 2
        else:
            return None, 0.0, diagnostics
        while fraction < 1 and np.all(np.abs(goal[:6] - initial[:6]) < reach):
            farther, residual = solve(goal, 2 * fraction)
            if farther is None:
                break
            goal, diagnostics, fraction = farther, residual, 2 * fraction
        return goal, fraction, diagnostics

    def plan(self, joints, delta, *, interpolation="linear"):
        """Predict one policy command's controller knots without stepping physics.

        Every knot retains the configured pose accuracy, joint limits and
        actuator speeds. A failed local-IK path may use the reachable endpoint
        branch to seed its knots, but that whole path must meet the same checks.
        """
        delta = np.asarray(delta, float)
        if delta.shape != (6,) or not np.isfinite(delta).all():
            raise ValueError("Arm prediction needs six finite Cartesian deltas")
        if interpolation not in {"linear", "minimum_jerk"}:
            raise ValueError("Control interpolation must be linear or minimum_jerk")
        initial = np.asarray(joints, float)
        if initial.shape != (8,) or not np.isfinite(initial).all():
            raise ValueError("Arm prediction needs eight finite joint coordinates")
        origin, orientation = self.pose(initial)
        times = (
            np.arange(
                round(self.config["controller_hz"] / self.config["policy_hz"]) + 1,
                dtype=float,
            )
            / self.config["controller_hz"]
        )

        if self.device.startswith("cuda") and np.any(delta):
            key = (initial[:6].tobytes(), delta.tobytes(), interpolation)
            fingers_valid = bool(
                np.all(initial[6:] >= self.lower[6:])
                and np.all(initial[6:] <= self.upper[6:])
            )
            if fingers_valid and self.plan_cache is not None:
                cached_key, points, diagnostics = self.plan_cache
                if key == cached_key:
                    points = points.copy()
                    points[:, 6:] = initial[6:]
                    return points, copy.deepcopy(diagnostics)
            points, diagnostics = self._plan_cuda(
                initial, origin, orientation, delta, times, interpolation
            )
            if not diagnostics["accepted"] and diagnostics.get("reason") in IK_MISSES:
                # cuRobo's few seeds can miss a pose that the local LM
                # chain still reaches from the current joints; both answers
                # pass the same accuracy, limit and speed checks. When only
                # the knots failed, the chain must end at the endpoint already
                # solved: a free chain across a straight wrist can end 0.1 rad
                # off in J4/J6, and the next step's solution returns in one
                # step.
                fallback, rescue = self._plan_chain_ik(
                    initial,
                    origin,
                    orientation,
                    delta,
                    times,
                    interpolation,
                    guided=False,
                    endpoint=diagnostics.get("endpoint_joints"),
                )
                if rescue["accepted"]:
                    points, diagnostics = fallback, {**rescue, "ik_backend": "chain_ik"}
            if fingers_valid:
                self.plan_cache = (key, points.copy(), copy.deepcopy(diagnostics))
            return points, diagnostics
        return self._plan_chain_ik(
            initial, origin, orientation, delta, times, interpolation
        )

    def _plan_chain_ik(
        self,
        initial,
        origin,
        orientation,
        delta,
        times,
        interpolation,
        guided=True,
        endpoint=None,
    ):
        """Local LM knots; ``guided`` also retries along endpoint-branch seeds.

        A given ``endpoint`` (8 joints solving the target) is the only one
        tried: knots are seeded along the joint line toward it.
        """
        target = origin + np.asarray(delta[:3])
        desired = Rotation.from_euler("xyz", delta[3:6]) * orientation
        rotations = Slerp([0, 1], Rotation.concatenate([orientation, desired]))

        def trace(endpoint=None):
            points = np.broadcast_to(initial, (len(times), len(initial))).copy()
            previous = initial.copy()
            diagnostics = {
                "accepted": True,
                "target_position": target.tolist(),
                "target_quaternion": desired.as_quat().tolist(),
                "position_error_m": 0.0,
                "rotation_error_rad": 0.0,
            }
            for step, time in enumerate(times[1:], 1):
                fraction = time * self.config["policy_hz"]
                if interpolation == "minimum_jerk":
                    fraction = fraction**3 * (10 - 15 * fraction + 6 * fraction**2)
                seed = (
                    previous
                    if endpoint is None
                    else initial + (endpoint - initial) * fraction
                )
                if np.any(delta[:6]):
                    if endpoint is None:
                        # Preserve the established smooth local-IK trajectory
                        # for commands it can already execute. Early acceptance
                        # at each tiny knot introduces hold-and-jump motion.
                        current, residual = self._solve_iterations(
                            seed,
                            origin + fraction * delta[:3],
                            rotations(fraction),
                            self.config["ik_iterations"],
                        )
                    else:
                        current, residual = self._solve_guided(
                            seed, origin + fraction * delta[:3], rotations(fraction)
                        )
                    diagnostics.update(residual)
                    if current is None:
                        diagnostics.update(accepted=False, failed_sample=step)
                        return points, diagnostics
                else:
                    current = previous.copy()
                velocity = (
                    np.abs(current[:6] - previous[:6]) * self.config["controller_hz"]
                )
                if np.any(
                    velocity
                    > self.velocity_limits[:6] + self.config["velocity_limit_tolerance"]
                ):
                    limiting = int(np.argmax(velocity / self.velocity_limits[:6]))
                    diagnostics.update(
                        accepted=False,
                        reason="joint_velocity_limits",
                        failed_sample=step,
                        joint=f"joint{limiting + 1}",
                        requested_joint_speed_rad_s=float(velocity[limiting]),
                        joint_speed_limit_rad_s=float(self.velocity_limits[limiting]),
                    )
                    return points, diagnostics
                points[step, :6] = current[:6]
                previous = current
            return points, diagnostics

        if endpoint is not None:
            points, diagnostics = trace(np.asarray(endpoint, float))
            if diagnostics["accepted"]:
                diagnostics["ik_path"] = "guided"
                return points, diagnostics
            return np.broadcast_to(initial, points.shape).copy(), diagnostics
        current, residual = self._qualify_pose(initial, target, desired)
        if current is not None:
            points, diagnostics = trace(current)
            return (
                points
                if diagnostics["accepted"]
                else np.broadcast_to(initial, points.shape).copy()
            ), diagnostics
        points, diagnostics = trace()
        if diagnostics["accepted"]:
            return points, diagnostics
        if not guided or diagnostics.get("reason") not in IK_MISSES:
            return np.broadcast_to(initial, points.shape).copy(), diagnostics
        rejected = diagnostics
        for budget in range(1, self.config["ik_iterations"] + 1):
            endpoint, _ = self._solve_iterations(initial, target, desired, budget)
            if endpoint is None:
                continue
            points, diagnostics = trace(endpoint)
            if diagnostics["accepted"]:
                diagnostics["ik_path"] = "guided"
                return points, diagnostics
        return np.broadcast_to(initial, points.shape).copy(), rejected


# Commanded joint acceleration of absolute joint and end-effector actions
# (rad/s²), the upper limit of the Piper firmware's ``max_joint_acc``, held over
# a window so that it means the same at every action rate: 10 Hz actions change
# speed once per window (docs/robot.md).
JOINT_ACCEL_LIMIT = 5.0
JOINT_ACCEL_WINDOW_S = 0.1
# Earlier increments the window bound looks back on.
JOINT_ACCEL_HISTORY = 25


def braking_increment(travel, ramp):
    """Largest increment from which a joint can stop within ``travel`` (rad).

    ``travel`` includes this step. The joint then slows by at most ``ramp``
    per step, and its last increment before stopping is at most ``ramp``.
    """
    best, slowing = 0.0, 0
    while slowing * ramp < travel:
        # This increment, then ``slowing`` steps each ``ramp`` shorter.
        increment = min(
            (slowing + 1) * ramp, travel / (slowing + 1) + ramp * slowing / 2
        )
        if increment > slowing * ramp:
            best = max(best, increment)
        slowing += 1
    return best


def accel_limited_increment(wanted, history, ramp, jump, reach):
    """Per joint, the increment toward ``wanted`` within the window bound of ``history``.

    ``history`` holds earlier increments, latest last. ``k`` steps back the
    increment may differ by ``max(jump, k * ramp)``: one step may change it by
    ``jump``, and over a longer time it changes by ``ramp`` per step on
    average. It also stays where the joint can still stop at the target. The
    bound wins when the target comes too late to stop for: the joint then
    overshoots and comes back, and its acceleration stays bounded.
    """
    wanted = np.asarray(wanted, float)
    braking = np.array([braking_increment(abs(value), ramp) for value in wanted])
    bounded = np.sign(wanted) * np.minimum(np.abs(wanted), braking)
    low, high = np.full(6, -np.inf), np.full(6, np.inf)
    for back, earlier in enumerate(reversed(history), 1):
        allowed = max(jump, back * ramp)
        low = np.maximum(low, earlier - allowed)
        high = np.minimum(high, earlier + allowed)
    return np.clip(np.clip(bounded, low, high), -reach, reach)


class ArmController:
    def __init__(self, env):
        self.increments = {}  # side: earlier joint increments of absolute actions
        self.config = copy.deepcopy(env.scene.config.get("control", control_defaults()))
        if (
            self.config["schema"] != "sim_exam.task-control.v1"
            or self.config["delta_frame"] != "world"
            or self.config["delta_reference"] != "commanded_tcp"
            or self.config["policy_hz"] != 10
            or self.config["controller_hz"] != 200
        ):
            raise ValueError(
                "Task control requires world deltas at 10 Hz and 200 Hz interpolation"
            )
        if (
            not isinstance(self.config["ik_iterations"], int)
            or self.config["ik_iterations"] <= 0
        ):
            raise ValueError("IK iteration count must be a positive integer")
        for key in [
            "position_tolerance_m",
            "rotation_tolerance_rad",
            "joint_limit_tolerance_rad",
            "velocity_limit_tolerance",
            "ik_position_weight",
            "ik_rotation_weight",
            "gripper_speed_m_s",
        ]:
            if not np.isfinite(self.config[key]) or self.config[key] <= 0:
                raise ValueError(f"Control setting {key} must be finite and positive")
        self.arms = {}
        self.interpolation = self.config.get("interpolation", "linear")
        if self.interpolation not in {"linear", "minimum_jerk"}:
            raise ValueError("Control interpolation must be linear or minimum_jerk")
        self.joint_indices = {}
        for side in ["left", "right"]:
            names = {
                station_label(label): i for i, label in enumerate(env.model.joint_label)
            }
            if any(f"{side}/joint{number}" not in names for number in range(1, 9)):
                raise ValueError("Cartesian actions require both physical Piper arms")
            self.joint_indices[side] = [names[f"{side}/joint{n}"] for n in range(1, 9)]
            self.arms[side] = ArmIK(
                next(r for r in env.scene.robots if r["id"] == side),
                self.config,
                device=str(env.model.device),
            )
        indices = [i for side in ["left", "right"] for i in self.joint_indices[side]]
        self.dofs = env.model.joint_qd_start.numpy()[indices]
        self.coords = env.model.joint_q_start.numpy()[indices]
        self.policy_times = (
            np.arange(
                round(self.config["controller_hz"] / self.config["policy_hz"]) + 1,
                dtype=float,
            )
            / self.config["controller_hz"]
        )
        # Knot times of the action being executed (either mode).
        self.times = self.policy_times
        self.points = None
        self.last = None
        # The real station's arm-separation gate (``core.arm_gate``), for policies
        # driven through XPolicyLab; None leaves every target as it is.
        self.gate = None

    def _action(self, action, *, servo=False):
        values = np.asarray(action, dtype=float)
        if values.shape != (14,) or not np.isfinite(values).all():
            raise ValueError("Action must contain fourteen finite values")
        if servo:
            if np.any(np.abs(values) > np.finfo(np.float32).max):
                raise ValueError("Servo references must fit finite float32 values")
        else:
            for index, arm in enumerate(self.arms.values()):
                opening = values[index * 7 + 6]
                if opening < 0 or opening / 2 > min(arm.upper[6], -arm.lower[7]) + 1e-8:
                    raise ValueError(
                        "Gripper command must be an opening within its physical limits"
                    )
        return values

    def _commanded(self, env):
        if self.last is not None and self.last["mode"] == "joint_sample":
            # Servo references can contain feedforward or force offsets and
            # do not describe a geometric configuration. Start the next
            # interpolated action from the measured, physically bounded pose.
            positions = env.runtime.get_joint_state(
                self.dofs, position_ids=self.coords
            ).position[0]
            return np.concatenate(
                [
                    np.clip(positions[index * 8 : index * 8 + 8], arm.lower, arm.upper)
                    for index, arm in enumerate(self.arms.values())
                ]
            ).astype(float)
        targets = env.runtime.joint_position_target_buffer.numpy()
        return targets[
            self.coords if len(targets) == env.model.joint_coord_count else self.dofs
        ].astype(float)

    def close(self):
        for arm in self.arms.values():
            arm.close()

    def _ramp_gripper(self, points, index, initial, goal, times, diagnostics):
        # Opening is an absolute goal, not a requirement to traverse the
        # entire jaw stroke in one policy sample. Continue toward it at a
        # bounded opening speed on every controller knot, independently
        # of the arm's interpolation profile.
        initial_opening = initial[6] - initial[7]
        distance = goal - initial_opening
        max_travel = self.config["gripper_speed_m_s"] * times[-1]
        travel = np.clip(distance, -max_travel, max_travel)
        # Small pressure corrections still use the whole ramp; rushing a
        # 0.1 mm correction at free-space speed causes impacts.
        opening = initial_opening + travel * times / times[-1]
        diagnostics["gripper_target_opening_m"] = float(goal)
        diagnostics["gripper_commanded_opening_m"] = float(opening[-1])
        points[:, index * 8 + 6] = opening / 2
        points[:, index * 8 + 7] = -opening / 2

    def prepare(self, env, action):
        """Plan one 0.1 s delta end-effector action for both arms."""
        values = self._action(action)
        times = self.policy_times
        start = self._commanded(env)
        points = np.broadcast_to(start, (len(times), 16)).copy()
        result = {
            "time": float(env.runtime.time),
            "duration_s": 1 / self.config["policy_hz"],
            "mode": "delta_tcp",
            "arms": {},
        }
        for index, (side, arm) in enumerate(self.arms.items()):
            command = values[index * 7 : index * 7 + 7]
            initial = start[index * 8 : index * 8 + 8]
            arm_points, diagnostics = arm.plan(
                initial, command[:6], interpolation=self.interpolation
            )
            points[:, index * 8 : index * 8 + 6] = arm_points[:, :6]
            if not diagnostics["accepted"]:
                points[:, index * 8 : index * 8 + 6] = initial[:6]
            self._ramp_gripper(points, index, initial, command[6], times, diagnostics)
            result["arms"][side] = diagnostics
        self.times, self.points, self.last = times, points, result
        return copy.deepcopy(result)

    def _absolute(self, env, action, duration, mode):
        """Start one absolute-target action: its knot times, start and report."""
        values = self._action(action)
        count = round(duration * self.config["controller_hz"])
        if count < 1 or not np.isclose(
            count / self.config["controller_hz"], duration, rtol=0, atol=1e-9
        ):
            raise ValueError(
                f"A {mode} action must last a whole number of "
                f"{self.config['controller_hz']} Hz controller periods"
            )
        times = np.arange(count + 1, dtype=float) / self.config["controller_hz"]
        start = self._commanded(env)
        points = np.broadcast_to(start, (len(times), 16)).copy()
        result = {
            "time": float(env.runtime.time),
            "duration_s": float(times[-1]),
            "mode": mode,
            "arms": {},
        }
        return values, times, start, points, result

    @staticmethod
    def _joint_line(arm, initial, goal, times):
        """Knots of the straight joint-space line toward ``goal``.

        One factor slows the whole arm so that no joint exceeds its actuator
        speed. Returns the knots and whether that shortened this action.
        """
        travel = goal - initial[:6]
        reach = arm.velocity_limits[:6] * times[-1]
        scale = min(1.0, float(np.min(reach / np.maximum(np.abs(travel), 1e-12))))
        return initial[:6] + np.outer(times / times[-1], travel * scale), scale < 1

    def _accel_limited(self, side, arm, initial, goal, duration, *, commit=True):
        """The joint target of this action: ``goal`` as far as the acceleration
        bound lets the arm go, kept for the bound of the next action (unless
        ``commit`` is false)."""
        history = self.increments.get(side, [np.zeros(6)])
        increment = accel_limited_increment(
            goal - initial[:6],
            history,
            JOINT_ACCEL_LIMIT * duration**2,
            JOINT_ACCEL_LIMIT * JOINT_ACCEL_WINDOW_S * duration,
            arm.velocity_limits[:6] * duration,
        )
        shaped = np.clip(initial[:6] + increment, arm.lower[:6], arm.upper[:6])
        if commit:
            self.increments[side] = [*history, shaped - initial[:6]][
                -JOINT_ACCEL_HISTORY:
            ]
        return shaped

    def _gated(self, side, arm, initial, goal, duration, commanded):
        """The acceleration-limited target toward ``goal``, or toward holding the
        last command where the gate refuses it; ``commanded`` holds each arm's eight
        commanded joint values (the other arm's as decided this action).  Returns the
        target and the gate's reason, None when it admits the target."""
        reason = None
        if self.gate is not None:
            shaped = self._accel_limited(
                side, arm, initial, goal, duration, commit=False
            )
            other = commanded["right" if side == "left" else "left"]
            # Where the arm would come to rest if held right after this target: each
            # joint keeps its increment and slows by the acceleration bound per step.
            ramp = JOINT_ACCEL_LIMIT * duration**2
            increment = np.abs(shaped - initial[:6])
            steps = np.floor(increment / ramp)
            travel = steps * increment - ramp * steps * (steps + 1) / 2
            stop = np.clip(
                shaped + np.sign(shaped - initial[:6]) * travel,
                arm.lower[:6],
                arm.upper[:6],
            )
            reason = self.gate.refusal(
                side,
                np.r_[shaped, initial[6:8]],
                initial[:8],
                other,
                stop=np.r_[stop, initial[6:8]],
            )
            if reason is not None:
                goal = initial[:6]
        shaped = self._accel_limited(side, arm, initial, goal, duration)
        commanded[side] = np.r_[shaped, initial[6:8]]
        return shaped, reason

    def prepare_joint(self, env, action, duration):
        """Plan one absolute joint-target action lasting ``duration`` seconds.

        Per arm: six joint angles (rad) and the jaw opening (m). A target is
        never rejected, because an absolute target that is rejected stays out
        of reach on every later step. It is clipped to the joint limits and
        approached along a straight joint-space line within the actuator speed
        limits and the joint acceleration bound, so a distant target takes
        several steps.
        """
        values, times, start, points, result = self._absolute(
            env, action, duration, "joint"
        )
        commanded = {
            side: start[index * 8 : index * 8 + 8].copy()
            for index, side in enumerate(self.arms)
        }
        for index, (side, arm) in enumerate(self.arms.items()):
            command = values[index * 7 : index * 7 + 7]
            initial = start[index * 8 : index * 8 + 8]
            goal = np.clip(command[:6], arm.lower[:6], arm.upper[:6])
            _, speed_limited = self._joint_line(arm, initial, goal, times)
            shaped, held = self._gated(side, arm, initial, goal, times[-1], commanded)
            path, _ = self._joint_line(arm, initial, shaped, times)
            points[:, index * 8 : index * 8 + 6] = path
            diagnostics = {
                "accepted": True,
                "target_joints": command[:6].tolist(),
                "commanded_joints": path[-1].tolist(),
                "joint_limited": bool(np.any(goal != command[:6])),
                "speed_limited": speed_limited,
                "accel_limited": not np.allclose(shaped, goal, rtol=0, atol=1e-9),
            }
            if held is not None:
                diagnostics["held"] = held
            self._ramp_gripper(points, index, initial, command[6], times, diagnostics)
            result["arms"][side] = diagnostics
        self.times, self.points, self.last = times, points, result
        return copy.deepcopy(result)

    def prepare_tcp(self, env, action, duration):
        """Plan one absolute end-effector action lasting ``duration`` seconds.

        Per arm: the TCP position (m) and the wrist's xyz Euler angles (rad) in
        the world frame, laid out like the measured proprioception, and the jaw
        opening (m). The pose is solved from the commanded joints and the
        solution approached like a joint target, so a distant pose takes
        several steps. A pose that does not solve is not simply rejected,
        because it would fail again on every later step: the arm aims at the
        farthest part of the straight line toward it that does solve
        (``ArmIK.approach``) and brakes to a stop only when none does. The
        joint acceleration bound holds as for a joint target.
        """
        values, times, start, points, result = self._absolute(
            env, action, duration, "tcp"
        )
        commanded = {
            side: start[index * 8 : index * 8 + 8].copy()
            for index, side in enumerate(self.arms)
        }
        for index, (side, arm) in enumerate(self.arms.items()):
            command = values[index * 7 : index * 7 + 7]
            initial = start[index * 8 : index * 8 + 8]
            desired = Rotation.from_euler("xyz", command[3:6])
            goal, fraction, residual = arm.approach(
                initial, command[:3], desired, arm.velocity_limits[:6] * times[-1]
            )
            diagnostics = {
                "accepted": goal is not None,
                "target_position": command[:3].tolist(),
                "target_quaternion": desired.as_quat().tolist(),
                # How much of the way to the target the joint goal covers.
                "target_fraction": fraction,
                **residual,
            }
            target = goal[:6] if goal is not None else initial[:6]
            shaped, held = self._gated(side, arm, initial, target, times[-1], commanded)
            path, _ = self._joint_line(arm, initial, shaped, times)
            points[:, index * 8 : index * 8 + 6] = path
            if held is not None:
                diagnostics["held"] = held
            if goal is not None:
                _, speed_limited = self._joint_line(arm, initial, target, times)
                diagnostics.update(
                    commanded_joints=path[-1].tolist(),
                    speed_limited=speed_limited,
                    accel_limited=not np.allclose(shaped, target, rtol=0, atol=1e-9),
                )
            self._ramp_gripper(points, index, initial, command[6], times, diagnostics)
            result["arms"][side] = diagnostics
        self.times, self.points, self.last = times, points, result
        return copy.deepcopy(result)

    def prepare_joint_sample(self, env, action, duration):
        """Hold one 14-D servo reference with zero target velocity.

        Unlike ``joint`` trajectory planning, a servo reference is applied at
        the physics clock without interpolation or target slew limiting. A
        reference may lie outside its position range: velocity feedforward
        can be encoded as ``q + kd / kp * v``; a jaw force reference can be
        encoded as ``2 * (q7 + desired_force / kp)`` when jaw damping is zero.
        A servo jaw reference is not a measured physical opening and can be
        negative. Physical joint constraints and actuator effort limits remain
        in the solver. This mode has no extra control channel: the recorded
        fourteen values fully specify its input.
        """
        values = self._action(action, servo=True)
        steps = round(duration / env.dt)
        if steps < 1 or not np.isclose(steps * env.dt, duration, rtol=0, atol=1e-9):
            raise ValueError("A joint_sample action must span whole physics steps")
        point = np.empty(16)
        result = {
            "time": float(env.runtime.time),
            "duration_s": float(duration),
            "mode": "joint_sample",
            "arms": {},
        }
        for index, side in enumerate(self.arms):
            command = values[index * 7 : index * 7 + 7]
            point[index * 8 : index * 8 + 6] = command[:6]
            point[index * 8 + 6 : index * 8 + 8] = (
                command[6] / 2,
                -command[6] / 2,
            )
            result["arms"][side] = {
                "accepted": True,
                "servo_target_joints": command[:6].tolist(),
                "gripper_servo_reference_m": float(command[6]),
            }
        self.times = np.array([0.0, duration])
        self.points = np.broadcast_to(point, (2, 16)).copy()
        self.last = result
        return copy.deepcopy(result)

    def apply(self, env, elapsed, *, finished=False):
        if self.points is None:
            return
        if self.last["mode"] == "joint_sample":
            position = self.points[0]
            velocity = np.zeros_like(position)
        else:
            time = float(np.clip(elapsed, 0, self.times[-1]))
            index = min(int(time * self.config["controller_hz"]), len(self.times) - 2)
            fraction = (time - self.times[index]) * self.config["controller_hz"]
            position = (
                self.points[index] * (1 - fraction) + self.points[index + 1] * fraction
            )
            velocity = (self.points[index + 1] - self.points[index]) * self.config[
                "controller_hz"
            ]
        if finished:
            velocity[:] = 0
            self.last["elapsed_s"] = float(elapsed)
        env.runtime.set_joint_targets(
            self.dofs,
            position,
            velocity,
            position_ids=self.coords,
            enforce_limits=self.last["mode"] != "joint_sample",
        )

    def snapshot(self):
        return copy.deepcopy(self.last) if self.last is not None else {}
