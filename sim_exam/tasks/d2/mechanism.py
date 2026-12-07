"""A genuine bounded external force; only the carrier receives actuation."""

from copy import deepcopy

import warp as wp

from sim_exam.core.physics import Mechanism

from .trajectory import DAMPING_N_S_M, FORCE_LIMIT_N, STIFFNESS_N_M, CarrierPath


@wp.kernel
def grasp_contact_speed(
    q: wp.array(dtype=wp.transform),
    qd: wp.array(dtype=wp.spatial_vector),
    com: wp.array(dtype=wp.vec3),
    shape_body: wp.array(dtype=int),
    count: wp.array(dtype=int),
    shape0: wp.array(dtype=int),
    shape1: wp.array(dtype=int),
    force: wp.array(dtype=wp.spatial_vector),
    toy: int,
    left: int,
    right: int,
    fingers: wp.array(dtype=int),
    previous: wp.array(dtype=float),
    result: wp.array(dtype=float),
    time: float,
):
    if result[0] >= 0.0:
        return
    for c in range(count[0]):
        a = int(-1)
        b = int(-1)
        if shape0[c] >= 0:
            a = shape_body[shape0[c]]
        if shape1[c] >= 0:
            b = shape_body[shape1[c]]
        other = int(-1)
        if a == toy:
            other = b
        if b == toy:
            other = a
        if wp.length(wp.spatial_top(force[c])) > 0.000001:
            for side in range(2):
                if other == fingers[side * 2] or other == fingers[side * 2 + 1]:
                    result[0] = previous[side]
                    result[1] = time
                    return
    # Cache velocities before the next solve/contact, at the TCP rather than
    # the finger-body origin. The metric excludes unrelated arm-link impacts.
    for side in range(2):
        wrist = left
        if side == 1:
            wrist = right
        offset = wp.quat_rotate(
            wp.transform_get_rotation(q[wrist]), wp.vec3(0.0, 0.0, 0.1358) - com[wrist]
        )
        velocity = wp.spatial_top(qd[wrist]) + wp.cross(
            wp.spatial_bottom(qd[wrist]), offset
        )
        previous[side] = wp.length(wp.spatial_top(qd[toy]) - velocity)


@wp.kernel
def pd(
    q: wp.array(dtype=wp.transform),
    qd: wp.array(dtype=wp.spatial_vector),
    f: wp.array(dtype=wp.spatial_vector),
    i: int,
    target: wp.vec3,
    velocity: wp.vec3,
    resistance: float,
    transition: float,
    yaw_damping: float,
    measured: wp.array(dtype=wp.vec3),
):
    force = wp.static(STIFFNESS_N_M) * (
        target - wp.transform_get_translation(q[i])
    ) + wp.static(DAMPING_N_S_M) * (velocity - wp.spatial_top(qd[i]))
    force = wp.vec3(force[0], force[1], 0.0)
    norm = wp.length(force)
    if norm > wp.static(FORCE_LIMIT_N):
        force = force * (wp.static(FORCE_LIMIT_N) / norm)
    v = wp.spatial_top(qd[i])
    planar_v = wp.vec3(v[0], v[1], 0.0)
    # Passive drag is bounded and tends continuously to zero at rest. The
    # independently bounded 5 N actuator remains blockable by physical contact.
    drag = -resistance * planar_v / wp.max(wp.length(planar_v), transition)
    torque = wp.vec3(0.0, 0.0, -yaw_damping * wp.spatial_bottom(qd[i])[2])
    f[i] = wp.spatial_vector(force + drag, torque)
    measured[0] = force
    measured[1] = drag
    measured[2] = torque


class Carrier(Mechanism):
    name = "carrier_pd"
    solver = None

    def __init__(self, scene):
        self.scene = scene
        settings = deepcopy(next(m for m in scene.mechanisms if m["id"] == self.name))
        self.reference = CarrierPath(
            scene.level,
            scene.seed,
            parameters=settings["path"],
        )
        self.last_target = None
        self.first_relative_speed = None
        self.support = settings["support"]
        self.forces = [[0.0] * 3 for _ in range(3)]

    def build(self, builder, scene, body_ids):
        body = next(b for b in scene.bodies if b["id"] == "carrier")
        if body.get("joint") != {
            "type": "d6",
            "linear_axes": [[1, 0, 0], [0, 1, 0]],
            "angular_axes": [[0, 0, 1]],
        }:
            raise ValueError("Planar rolling support requires the XY/yaw joint")
        carrier = [
            i for i, b in enumerate(builder.shape_body) if b == body_ids["carrier"]
        ]
        table = [i for i, b in enumerate(builder.shape_body) if b == body_ids["table"]]
        # Z/roll/pitch already have a support constraint. Fixed caster hulls
        # touching the table at that exact Z add degenerate, redundant contacts.
        # All cup/tray, arm/cart and other obstacle contacts remain enabled.
        for a in carrier:
            for b in table:
                builder.add_shape_collision_filter_pair(a, b)

    def attach(self, env):
        self.measured_forces = wp.zeros(3, dtype=wp.vec3, device=env.model.device)
        self.metric = wp.array([-1.0, -1.0], dtype=float, device=env.model.device)
        self.previous_speed = wp.zeros(2, dtype=float, device=env.model.device)
        labels = env.body_labels
        self.wrists = (
            [labels.index(f"{side}/link6") for side in ["left", "right"]]
            if "left/link6" in labels
            else []
        )
        self.fingers = (
            wp.array(
                [
                    labels.index(f"{side}/link{i}")
                    for side in ["left", "right"]
                    for i in [7, 8]
                ],
                dtype=int,
                device=env.model.device,
            )
            if self.wrists
            else None
        )

    def path(self, t):
        return self.reference.position(t)

    def before_substep(self, env, time):
        if self.wrists:
            s, c = env.runtime.state, env.runtime.contacts
            wp.launch(
                grasp_contact_speed,
                1,
                inputs=[
                    s.body_q,
                    s.body_qd,
                    env.model.body_com,
                    env.model.shape_body,
                    c.rigid_contact_count,
                    c.rigid_contact_shape0,
                    c.rigid_contact_shape1,
                    c.force,
                    env.body_ids["toy"],
                    *self.wrists,
                    self.fingers,
                    self.previous_speed,
                    self.metric,
                    time,
                ],
                device=env.model.device,
            )
        xy = self.path(time)
        vel = (self.path(time + 0.001) - xy) / 0.001
        self.last_target = xy.tolist()
        state = env.runtime.state
        wp.launch(
            pd,
            dim=1,
            inputs=[
                state.body_q,
                state.body_qd,
                state.body_f,
                env.body_ids["carrier"],
                wp.vec3(*xy, 0),
                wp.vec3(*vel, 0),
                self.support["rolling_resistance_n"],
                self.support["rolling_transition_m_s"],
                self.support["yaw_damping_nm_s"],
                self.measured_forces,
            ],
            device=env.model.device,
        )

    def after_step(self, env, time):
        value = float(self.metric.numpy()[0])
        self.first_relative_speed = value if value >= 0 else None
        self.forces = self.measured_forces.numpy().tolist()

    def snapshot(self):
        return {
            "target_xy": self.last_target,
            "first_relative_speed_m_s": self.first_relative_speed,
            "force_limit_n": FORCE_LIMIT_N,
            "drive": "bounded PD force, planar joint",
            "support_model": self.support["model"],
            "actuator_force_n": self.forces[0],
            "rolling_force_n": self.forces[1],
            "passive_torque_nm": self.forces[2],
        }
