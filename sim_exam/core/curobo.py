"""GPU inverse kinematics of the physical arm controller (cuRobo).

The controller's IK has no collision geometry, just as its CPU chain does.
Imports and CUDA allocation are delayed until a GPU solve is requested.
"""

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.io import atomic_bytes
from sim_exam.paths import asset_path, motion_urdf_cache

# Gauss-Newton continuation of every IK candidate in float64, with pose
# errors in units of the controller tolerance (error / tolerance, per radian
# of joint motion). A candidate stops once its error is below
# CONTINUATION_SCORE (KNOT_SCORE for knots solved near their seeds); float32
# actions resolve about 2e-4. The damping only holds back directions whose
# sensitivity is below it: the wrist within about 0.0005 rad of its exact
# J4/J6 alignment, where the pose leaves the split open.
CONTINUATION_ITERATIONS = 8
CONTINUATION_SCORE = 0.001
KNOT_SCORE = 0.5
CONTINUATION_DAMPING = 0.01
CONTINUATION_STEP_RAD = 0.1


def urdf_chain(document, names):
    """``(origin, axis)`` of each named revolute joint, in chain order."""
    chain = []
    for name in names:
        joint = document.find(f"joint[@name='{name}']")
        origin = joint.find("origin")
        transform = np.eye(4)
        if origin is not None:
            transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            transform[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            ).as_matrix()
        axis = joint.find("axis")
        axis = (
            np.fromstring(axis.get("xyz"), sep=" ") if axis is not None else [1, 0, 0]
        )
        chain.append((transform, np.asarray(axis, float) / np.linalg.norm(axis)))
    return chain


def chain_kinematics(chain, tcp_offset, joints):
    """Float64 TCP positions, rotation matrices and spatial Jacobians.

    ``joints`` is (n, 6); the Jacobian rows are the TCP's linear and angular
    velocity in the chain's base frame.
    """
    count = len(joints)
    transform = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
    axes, origins = [], []
    for (origin, axis), angle in zip(chain, np.asarray(joints, float).T):
        transform = transform @ origin
        axes.append(transform[:, :3, :3] @ axis)
        origins.append(transform[:, :3, 3].copy())
        turn = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
        turn[:, :3, :3] = Rotation.from_rotvec(angle[:, None] * axis).as_matrix()
        transform = transform @ turn
    rotation = transform[:, :3, :3]
    position = transform[:, :3, 3] + rotation @ np.asarray(tcp_offset, float)
    jacobian = np.zeros((count, 6, 6))
    for index, (axis, origin) in enumerate(zip(axes, origins)):
        jacobian[:, :3, index] = np.cross(axis, position - origin)
        jacobian[:, 3:, index] = axis
    return position, rotation, jacobian


def robot_config(robot, tcp_offset):
    """Build the actual arm chain, including its task-specific joint limits."""
    document = ET.parse(asset_path(robot["urdf"])).getroot()
    for link in document.findall("link"):
        for node in [*link.findall("visual"), *link.findall("collision")]:
            link.remove(node)
    for name, (lower, upper) in robot.get("joint_limits", {}).items():
        limit = document.find(f"joint[@name='{name}']/limit")
        if limit is not None:
            limit.set("lower", str(lower))
            limit.set("upper", str(upper))
    data = ET.tostring(document, encoding="utf-8")
    path = motion_urdf_cache(hashlib.sha256(data).hexdigest())
    if not path.exists():
        atomic_bytes(path, data)
    names = [f"joint{i}" for i in range(1, 7)]
    return {
        "robot_cfg": {
            "kinematics": {
                "urdf_path": str(path),
                "base_link": "base_link",
                "tool_frames": ["sim_exam_tcp"],
                "collision_link_names": [],
                "extra_links": {
                    "sim_exam_tcp": {
                        "parent_link_name": "link6",
                        "joint_name": "sim_exam_tcp_fixed",
                        "joint_type": "FIXED",
                        "link_name": "sim_exam_tcp",
                        "fixed_transform": [*tcp_offset, 1, 0, 0, 0],
                    }
                },
                "cspace": {
                    "joint_names": names,
                    "default_joint_position": [robot["joints"][n] for n in names],
                    "cspace_distance_weight": [1.0] * 6,
                    "null_space_weight": [1.0] * 6,
                    "max_acceleration": 10.0,
                    "max_jerk": 500.0,
                },
            }
        }
    }


class CuroboIK:
    """Solve a complete controller interval as one fixed-capacity GPU batch."""

    def __init__(self, robot, config, device):
        import torch
        import yaml
        from curobo.content import get_task_configs_path
        from curobo.inverse_kinematics import (
            InverseKinematics,
            InverseKinematicsCfg,
        )
        from curobo.kinematics import Kinematics
        from curobo.types import DeviceCfg

        self.device = torch.device(device)
        self.base_position = np.asarray(robot["position"])
        self.base_rotation = Rotation.from_quat(robot["quaternion"])
        self.names = [f"joint{i}" for i in range(1, 7)]
        self.position_tolerance = config["position_tolerance_m"]
        self.rotation_tolerance = config["rotation_tolerance_rad"]
        self.tcp_offset = np.asarray(config["tcp_offset_m"], float)
        self.batch_size = round(config["controller_hz"] / config["policy_hz"])
        self.last_candidates = []
        with torch.cuda.device(self.device):
            configuration = robot_config(robot, config["tcp_offset_m"])
            document = ET.parse(
                configuration["robot_cfg"]["kinematics"]["urdf_path"]
            ).getroot()
            self.chain = urdf_chain(document, self.names)
            limits = [
                document.find(f"joint[@name='{name}']/limit") for name in self.names
            ]
            lower = np.asarray([float(limit.get("lower")) for limit in limits])
            upper = np.asarray([float(limit.get("upper")) for limit in limits])
            # Round inward: a float32 bound must not lie outside the authored
            # double-precision URDF limit, even by one representation step.
            lower32, upper32 = lower.astype(np.float32), upper.astype(np.float32)
            lower32 = np.where(
                lower32.astype(float) < lower,
                np.nextafter(lower32, np.float32(np.inf)),
                lower32,
            )
            upper32 = np.where(
                upper32.astype(float) > upper,
                np.nextafter(upper32, np.float32(-np.inf)),
                upper32,
            )
            self.lower = torch.as_tensor(lower32, device=self.device)
            self.upper = torch.as_tensor(upper32, device=self.device)
            optimizer = yaml.safe_load(
                (Path(get_task_configs_path()) / "ik/lbfgs_ik.yml").read_text()
            )
            # The benchmark already owns the authored URDF joint limits.
            # cuRobo's extra soft 0.01 rad inset makes valid boundary poses
            # unreachable; keep its penalty at the physical limit itself.
            optimizer["rollout"]["cost_cfg"]["cspace_cfg"]["activation_distance"] = [
                0.0,
                0.0,
            ]
            # Newton weights scale residuals, while cuRobo weights scale
            # squared costs. Preserve the authored position/rotation objective
            # ratio, especially when a hard joint bound prevents an exact pose.
            optimizer["rollout"]["cost_cfg"]["tool_pose_cfg"]["weight"] = [
                10000.0,
                10000.0
                * (config["ik_rotation_weight"] / config["ik_position_weight"]) ** 2,
            ]
            settings = InverseKinematicsCfg.create(
                robot=configuration,
                device_cfg=DeviceCfg(device=self.device),
                num_seeds=4,
                seed_solver_num_seeds=32,
                max_batch_size=self.batch_size,
                position_tolerance=config["position_tolerance_m"] * 0.01,
                orientation_tolerance=config["rotation_tolerance_rad"] * 0.01,
                self_collision_check=False,
                load_collision_spheres=False,
                optimizer_configs=[optimizer],
            )
            self.solver = InverseKinematics(settings)
            # Independent FK buffers must not resize a captured solver graph.
            self.qualification = Kinematics(
                self.solver.kinematics.config, compute_jacobian=True
            )

    def _continue(self, joints, positions, quaternions, score):
        """Continue projected candidates to within ``score`` of their pose.

        cuRobo's optimizer stops at 1 % of the tolerance or its iteration
        budget, in float32. Near a straight wrist, though, the joints that
        meet the pose within the tolerance span about ±0.2 rad of J4/J6
        counter-rotation at joint5 = 0.2 and over ±1 rad at 0.04 (near home
        also with joint1), and the optimizer often stops anywhere in that
        valley. The commanded joints then drift from the solution in J4/J6,
        and a later step whose candidate is accurate returns in one 0.1 s
        step: 0.1-0.3 rad jumps, 10-30 rad/s² against the Piper's 5
        (docs/robot.md, R4 pregrasps). Damped Gauss-Newton steps on the
        float64 URDF chain take every candidate to within ``score`` of the
        pose nearby instead, with the joint limits as active constraints.
        Starting from the commanded joints, that is the solution continued
        from them: a joint plan's TCP target, which still distinguishes the
        split where float32 cannot, is solved back onto the plan.
        ``positions`` (rows, 3) and ``quaternions`` (rows, 4, wxyz) are the
        goals in the base frame.
        """
        import torch

        rows, count = joints.shape[:2]
        q = joints.reshape(-1, 6).double().cpu().numpy()
        goal_position = np.repeat(positions, count, axis=0)
        goal_rotation = np.repeat(
            Rotation.from_quat(quaternions[:, [1, 2, 3, 0]]).as_matrix(), count, axis=0
        )
        scale = np.array(
            [1 / self.position_tolerance] * 3 + [1 / self.rotation_tolerance] * 3
        )
        lower, upper = self.lower.cpu().numpy(), self.upper.cpu().numpy()
        damping = CONTINUATION_DAMPING**2 * np.eye(6)
        for _ in range(CONTINUATION_ITERATIONS):
            position, rotation, jacobian = chain_kinematics(
                self.chain, self.tcp_offset, q
            )
            error = (
                np.concatenate(
                    [
                        goal_position - position,
                        Rotation.from_matrix(
                            goal_rotation @ rotation.transpose(0, 2, 1)
                        ).as_rotvec(),
                    ],
                    axis=1,
                )
                * scale
            )
            moving = np.linalg.norm(error, axis=1) > score
            if not moving.any():
                break
            jacobian = jacobian * scale[None, :, None]
            gradient = np.einsum("nij,ni->nj", jacobian, error)
            active = ((q <= lower + 1e-7) & (gradient < 0)) | (
                (q >= upper - 1e-7) & (gradient > 0)
            )
            jacobian = jacobian * ~active[:, None, :]
            transpose = jacobian.transpose(0, 2, 1)
            delta = np.linalg.solve(
                transpose @ jacobian + damping, (transpose @ error[..., None])
            )[..., 0]
            # Shorten the whole step rather than single joints, keeping its
            # direction; candidates that already meet the pose stay put.
            largest = np.abs(delta).max(axis=1, keepdims=True)
            delta *= np.minimum(1, CONTINUATION_STEP_RAD / np.maximum(largest, 1e-12))
            q = np.clip(q + delta * moving[:, None], lower, upper)
        current = torch.as_tensor(q, device=self.device, dtype=joints.dtype)
        # Rounding to float32 must not step outside the hard limits.
        current = torch.maximum(torch.minimum(current, self.upper), self.lower)
        return current.reshape(rows, count, 6)

    def solve(self, positions, rotations, seeds, *, near_seeds=False):
        """Return joint proposals; callers still verify their original limits.

        By default each proposal is the accurate solution nearest its seed.
        ``near_seeds`` is for seeds already on the wanted branch, such as the
        joint interpolation toward a solved endpoint: each proposal is then
        the valid solution nearest its seed, corrected only as far as
        KNOT_SCORE. Near a straight wrist an exact solution of every knot
        of the straight TCP line can turn J4/J6 faster than the actuators.
        """
        import torch
        from curobo.types import GoalToolPose, JointState, Pose

        positions = np.atleast_2d(positions)
        self.last_candidates = []
        seeds = np.atleast_2d(seeds)
        count = len(positions)
        if not 0 < count <= self.batch_size or seeds.shape != (count, 6):
            raise ValueError("IK queries must fit one controller interval")
        local_position = self.base_rotation.inv().apply(positions - self.base_position)
        local_rotation = self.base_rotation.inv() * rotations
        quaternion = np.atleast_2d(local_rotation.as_quat())[:, [3, 0, 1, 2]]
        quaternion = np.broadcast_to(quaternion, (count, 4)).copy()
        if count < self.batch_size:
            pad = self.batch_size - count
            local_position = np.concatenate(
                [local_position, np.repeat(local_position[:1], pad, axis=0)]
            )
            quaternion = np.concatenate(
                [quaternion, np.repeat(quaternion[:1], pad, axis=0)]
            )
            seeds = np.concatenate([seeds, np.repeat(seeds[:1], pad, axis=0)])
        with torch.cuda.device(self.device):
            seed = torch.as_tensor(seeds, device=self.device, dtype=torch.float32)
            targets = GoalToolPose.from_poses(
                {
                    "sim_exam_tcp": Pose(
                        position=torch.as_tensor(
                            local_position, device=self.device, dtype=torch.float32
                        ),
                        quaternion=torch.as_tensor(
                            quaternion, device=self.device, dtype=torch.float32
                        ),
                    )
                },
                num_goalset=1,
            )
            self.solver.reset_seed()
            result = self.solver.solve_pose(
                targets,
                current_state=JointState.from_position(seed, joint_names=self.names),
                seed_config=seed[:, None, :],
                return_seeds=4,
            )
            if result.js_solution is None:
                return np.full((count, 6), np.nan)
            joints = result.js_solution
            order = [joints.joint_names.index(name) for name in self.names]
            # The seed itself is a fifth candidate: continued to the pose, it
            # stays nearest the seed even when all optimizer seeds settle
            # elsewhere along a near-singular wrist valley.
            candidates = torch.cat(
                [
                    joints.position.reshape(self.batch_size, 4, 6)[..., order],
                    seed[:, None, :],
                ],
                dim=1,
            )
            # The optimizer's bound cost is soft. Project each candidate onto
            # the actual hard limits, then recompute FK before ranking it.
            # Projection alone never makes an inaccurate pose acceptable.
            bounded = torch.maximum(torch.minimum(candidates, self.upper), self.lower)
            goal_position = torch.as_tensor(
                local_position, device=self.device, dtype=torch.float32
            )
            goal_quaternion = torch.as_tensor(
                quaternion, device=self.device, dtype=torch.float32
            )

            def assess(candidate):
                pose = self.qualification.compute_kinematics(
                    JointState.from_position(
                        candidate.reshape(-1, 6), joint_names=self.names
                    )
                ).tool_poses.get_link_pose("sim_exam_tcp")
                p = pose.position.reshape(self.batch_size, -1, 3)
                quat = pose.quaternion.reshape(self.batch_size, -1, 4)
                dot = (quat * goal_quaternion[:, None]).sum(-1, keepdim=True)
                # Quaternion chord length avoids float32 acos rounding near 1.
                chord = quat - torch.where(
                    dot < 0, -goal_quaternion[:, None], goal_quaternion[:, None]
                )
                score = torch.maximum(
                    torch.linalg.vector_norm(p - goal_position[:, None], dim=-1)
                    / self.position_tolerance,
                    2
                    * torch.linalg.vector_norm(chord, dim=-1)
                    / self.rotation_tolerance,
                )
                return pose, score

            _, score = assess(bounded)
            refined = self._continue(
                bounded,
                local_position,
                quaternion,
                KNOT_SCORE if near_seeds else CONTINUATION_SCORE,
            )
            _, refined_score = assess(refined)
            improved = refined_score < score
            bounded = torch.where(improved[..., None], refined, bounded)
            evaluated, _ = assess(bounded)
            proposals = bounded.detach().cpu().numpy()[:count]
            continued = improved.detach().cpu().numpy()[:count]
            actual_position = (
                evaluated.position.detach()
                .cpu()
                .numpy()
                .reshape(self.batch_size, -1, 3)[:count]
            )
            actual_quaternion = (
                evaluated.quaternion.detach()
                .cpu()
                .numpy()
                .reshape(self.batch_size, -1, 4)[:count, :, [1, 2, 3, 0]]
            )
            position_error = np.linalg.norm(
                actual_position.astype(float) - local_position[:count, None], axis=-1
            )
            finite = np.isfinite(actual_quaternion).all(axis=-1) & (
                np.linalg.norm(actual_quaternion, axis=-1) > 0
            )
            rotation_error = np.full(position_error.shape, np.inf)
            desired = np.broadcast_to(
                quaternion[:count, None, [1, 2, 3, 0]], actual_quaternion.shape
            )
            rotation_error[finite] = (
                Rotation.from_quat(actual_quaternion[finite]).inv()
                * Rotation.from_quat(desired[finite])
            ).magnitude()
            # Float32 quaternion angle metrics can round a near-half-turn
            # pose above its true error. Qualify FK in double precision, then
            # the caller independently checks the original physical chain.
            valid = (position_error <= self.position_tolerance) & (
                rotation_error <= self.rotation_tolerance
            )
            accurate = (
                valid
                & (position_error <= self.position_tolerance * 0.01)
                & (rotation_error <= self.rotation_tolerance * 0.01)
            )
            # A coarse but motionless solution must not win over an accurate
            # small correction merely because it is closest to the seed. The
            # continued seed (the last candidate) is neither: it has moved as
            # far as every well-constrained direction asks, and what error it
            # keeps lies along the J4/J6 split of a nearly straight wrist,
            # where an accurate candidate elsewhere in the valley would only
            # trade it for a jump (S4 pregrasp crossing joint5 = 0). A seed
            # continued onto a joint limit is not: its error comes from the
            # limit, and each later step would only add to it while an
            # accurate solution off the limit is at hand, until the pose is
            # out of reach (R5, R6 pressing with joint5 at its upper limit).
            lower = self.lower.cpu().numpy().astype(float)
            upper = self.upper.cpu().numpy().astype(float)
            seed_joints = proposals[:, -1].astype(float)
            pinned = (
                (seed_joints <= lower + 1e-7) | (seed_joints >= upper - 1e-7)
            ).any(axis=1)
            continuation = np.zeros_like(valid)
            continuation[:, -1] = valid[:, -1] & continued[:, -1] & ~pinned
            preferred = (
                valid
                if near_seeds
                else np.where(
                    accurate.any(axis=1)[:, None], accurate | continuation, valid
                )
            )
            distance = np.linalg.norm(proposals - seeds[:count, None, :], axis=-1)
            distance[~preferred] = np.inf
            # Preserve the best finite failed proposal for caller diagnostics;
            # it must still pass the original FK checks before any motion.
            failed = ~valid.any(axis=1)
            distance[failed] = np.nan_to_num(
                position_error[failed] / self.position_tolerance
                + rotation_error[failed] / self.rotation_tolerance,
                nan=np.inf,
            )
            indices = np.argmin(distance, axis=1)
            self.last_candidates = [
                {
                    "selected": int(indices[row]),
                    "joints": proposals[row].tolist(),
                    "position_error_m": position_error[row].tolist(),
                    "rotation_error_rad": rotation_error[row].tolist(),
                }
                for row in range(count)
            ]
            selected = proposals[np.arange(count), indices]
            return selected

    def close(self):
        import torch

        with torch.cuda.device(self.device):
            self.solver.destroy()
            self.qualification = None
