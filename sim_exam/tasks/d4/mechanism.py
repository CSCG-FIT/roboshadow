"""Script drives only the turntable; bowls follow contact and food can detach."""

from copy import deepcopy

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from sim_exam.core.physics import Mechanism
from sim_exam.core.reward import RewardEvaluator


@wp.kernel
def rotate(
    q: wp.array(dtype=wp.transform),
    qd: wp.array(dtype=wp.spatial_vector),
    i: int,
    angle: float,
    omega: float,
    joint_q: wp.array(dtype=float),
    joint_qd: wp.array(dtype=float),
    q_start: int,
    qd_start: int,
):
    p = wp.transform_get_translation(q[i])
    q[i] = wp.transform(p, wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), angle))
    qd[i] = wp.spatial_vector(wp.vec3(), wp.vec3(0.0, 0.0, omega))
    for j in range(7):
        joint_q[q_start + j] = q[i][j]
    for j in range(6):
        joint_qd[qd_start + j] = qd[i][j]


@wp.kernel
def card_pose(
    q: wp.array(dtype=wp.transform),
    qd: wp.array(dtype=wp.spatial_vector),
    joint_q: wp.array(dtype=float),
    joint_qd: wp.array(dtype=float),
    i: int,
    q_start: int,
    qd_start: int,
    pose: wp.transform,
    velocity: wp.spatial_vector,
):
    # A motorized information display; never a bowl, food or robot body.
    q[i] = pose
    qd[i] = velocity
    for j in range(7):
        joint_q[q_start + j] = pose[j]
    for j in range(6):
        joint_qd[qd_start + j] = velocity[j]


@wp.kernel
def adhesion(
    q: wp.array(dtype=wp.transform),
    qd: wp.array(dtype=wp.spatial_vector),
    f: wp.array(dtype=wp.spatial_vector),
    a: int,
    b: int,
    alive: wp.array(dtype=int),
    index: int,
    rest_offset: float,
):
    if alive[index] == 0:
        return
    desired = wp.transform_point(q[a], wp.vec3(0.0, 0.0, rest_offset))
    error = desired - wp.transform_get_translation(q[b])
    relative = wp.spatial_top(qd[b]) - wp.spatial_top(qd[a])
    force = 10.0 * error - 0.03 * relative
    normal = wp.quat_rotate(wp.transform_get_rotation(q[a]), wp.vec3(0.0, 0.0, 1.0))
    axial = wp.dot(force, normal)
    tangent = force - axial * normal
    if (
        wp.length(error) > 0.018
        or normal[2] < 0.0
        or wp.length(tangent) > 0.036
        or axial > 0.09
    ):
        alive[index] = 0
    else:
        f[b] = f[b] + wp.spatial_vector(force, wp.vec3())
        f[a] = f[a] - wp.spatial_vector(force, wp.vec3())


class Dining(Mechanism):
    name = "rotating_dining"
    solver = None

    def __init__(self, scene):
        self.scene = scene
        self.settings = deepcopy(
            next(m for m in scene.mechanisms if m["type"] == self.name)
        )
        self.angle = 0.0
        self.omega = 0.0
        self.order_phase = "initial"
        self.change_start = None
        self.monitor = RewardEvaluator(scene) if scene.level == 3 else None
        self.cards = []
        self.times = np.asarray(self.settings["speed_times_s"])
        self.rpms = np.asarray(self.settings["speed_rpms"])

    def attach(self, env):
        self.count = sum(b["id"].startswith("bowl_") for b in self.scene.bodies)
        bodies = {b["id"]: b for b in self.scene.bodies}
        self.food_offsets = [
            bodies[f"food_{i}"]["position"][2] - bodies[f"bowl_{i}"]["position"][2]
            for i in range(self.count)
        ]
        self.alive = wp.ones(self.count, dtype=int, device=env.model.device)
        joint = int(
            np.flatnonzero(env.model.joint_child.numpy() == env.body_ids["turntable"])[
                0
            ]
        )
        self.q_start = int(env.model.joint_q_start.numpy()[joint])
        self.qd_start = int(env.model.joint_qd_start.numpy()[joint])
        self.marker_joint = None
        if "empty_slot_marker" in env.body_ids:
            marker = int(
                np.flatnonzero(
                    env.model.joint_child.numpy() == env.body_ids["empty_slot_marker"]
                )[0]
            )
            self.marker_joint = (
                int(env.model.joint_q_start.numpy()[marker]),
                int(env.model.joint_qd_start.numpy()[marker]),
            )
        if self.scene.level == 3:
            for name in ("order_card", "replacement_order_card"):
                body = bodies[name]
                i = env.body_ids[name]
                joint = int(np.flatnonzero(env.model.joint_child.numpy() == i)[0])
                self.cards.append(
                    (
                        i,
                        int(env.model.joint_q_start.numpy()[joint]),
                        int(env.model.joint_qd_start.numpy()[joint]),
                        np.asarray(body["position"]),
                        Rotation.from_quat(body["quaternion"]),
                    )
                )
            self.card_center = (self.cards[0][3] + self.cards[1][3]) / 2
            self.card_axis = self.cards[0][4].apply([1, 0, 0])

    def after_step(self, env, time):
        if self.monitor is None or self.change_start is not None:
            return
        # Use precisely the public released/stable delivery predicates. Defer
        # the flip until the next step so the external scorer sees the final
        # initial-order checkpoint before its window closes.
        state = env.snapshot()
        report = self.monitor.observe(state)
        initial = [c for c in report["checkpoints"] if c["id"].startswith("initial_")]
        if initial and all(self.monitor.predicate(c, state) for c in initial):
            self.change_start = time + 0.1

    def before_substep(self, env, time):
        rpm = (
            self.settings["rpm"]
            if self.scene.level < 3
            else self.rpms[
                min(
                    np.searchsorted(self.times, time, side="right") - 1,
                    len(self.rpms) - 1,
                )
            ]
        )
        self.omega = float(rpm * np.pi / 30)
        s = env.runtime.state
        if self.change_start is not None and time >= self.change_start:
            fraction = float(
                np.clip(
                    (time - self.change_start) / self.settings["order_card_flip_s"],
                    0,
                    1,
                )
            )
            self.order_phase = "replacement" if fraction >= 1 else "changing"
            rotation = Rotation.from_rotvec(self.card_axis * np.pi * fraction)
            angular = self.card_axis * (
                np.pi / self.settings["order_card_flip_s"] if fraction < 1 else 0
            )
            for i, q_start, qd_start, position, orientation in self.cards:
                relative = rotation.apply(position - self.card_center)
                pose = [
                    *(self.card_center + relative),
                    *(rotation * orientation).as_quat(),
                ]
                wp.launch(
                    card_pose,
                    dim=1,
                    inputs=[
                        s.body_q,
                        s.body_qd,
                        s.joint_q,
                        s.joint_qd,
                        i,
                        q_start,
                        qd_start,
                        wp.transform(*pose),
                        wp.spatial_vector(*np.cross(angular, relative), *angular),
                    ],
                    device=env.model.device,
                )
        wp.launch(
            rotate,
            dim=1,
            inputs=[
                s.body_q,
                s.body_qd,
                env.body_ids["turntable"],
                self.angle,
                self.omega,
                s.joint_q,
                s.joint_qd,
                self.q_start,
                self.qd_start,
            ],
            device=env.model.device,
        )
        if self.marker_joint is not None:
            wp.launch(
                rotate,
                dim=1,
                inputs=[
                    s.body_q,
                    s.body_qd,
                    env.body_ids["empty_slot_marker"],
                    self.angle,
                    self.omega,
                    s.joint_q,
                    s.joint_qd,
                    *self.marker_joint,
                ],
                device=env.model.device,
            )
        self.angle += self.omega * env.dt
        for i in range(self.count):
            wp.launch(
                adhesion,
                dim=1,
                inputs=[
                    s.body_q,
                    s.body_qd,
                    s.body_f,
                    env.body_ids[f"bowl_{i}"],
                    env.body_ids[f"food_{i}"],
                    self.alive,
                    i,
                    self.food_offsets[i],
                ],
                device=env.model.device,
            )

    def snapshot(self):
        return {
            "angle_rad": self.angle,
            "omega_rad_s": self.omega,
            "attached": self.alive.numpy().tolist() if hasattr(self, "alive") else [],
            "drive": "prescribed turntable; dynamic bowls/food",
            "order_phase": self.order_phase,
            "order_change_start_s": self.change_start,
        }
