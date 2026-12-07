"""Integrate pad support over physics substeps, including contact refresh gaps."""

import warp as wp

from sim_exam.core.physics import Mechanism


@wp.kernel
def sample_support(
    q: wp.array(dtype=wp.transform),
    shape_body: wp.array(dtype=int),
    robots: wp.array(dtype=int),
    count: wp.array(dtype=int),
    shape0: wp.array(dtype=int),
    shape1: wp.array(dtype=int),
    forces: wp.array(dtype=wp.spatial_vector),
    cup: int,
    pad: int,
    dt: float,
    total: wp.array(dtype=float),
):
    up = wp.quat_rotate(wp.transform_get_rotation(q[pad]), wp.vec3(0.0, 0.0, 1.0))
    load = float(0.0)
    robot_peak = float(0.0)
    for i in range(count[0]):
        a, b = int(-1), int(-1)
        if shape0[i] >= 0:
            a = shape_body[shape0[i]]
        if shape1[i] >= 0:
            b = shape_body[shape1[i]]
        force = wp.spatial_top(forces[i])
        if a == cup and b == pad:
            load += wp.dot(force, up)
        elif b == cup and a == pad:
            load -= wp.dot(force, up)
        other = int(-1)
        if a == cup:
            other = b
        elif b == cup:
            other = a
        if other >= 0:
            if robots[other] != 0:
                robot_peak = wp.max(robot_peak, wp.length(force))
    total[0] += wp.max(0.0, load) * dt
    total[1] += dt
    total[2] = wp.max(total[2], robot_peak)


class PadSupport(Mechanism):
    name = "pad_support"

    def attach(self, env):
        self.enabled = {"toy", "landing"}.issubset(env.body_ids)
        self.total = wp.zeros(3, dtype=float, device=env.model.device)
        self.robots = wp.array(
            [int(label.startswith(("left/", "right/"))) for label in env.body_labels],
            dtype=int,
            device=env.model.device,
        )
        self.observation = {
            "mean_force_n": 0.0,
            "sample_duration_s": 0.0,
            "robot_contact_peak_n": 0.0,
        }

    def before_substep(self, env, time):
        if not self.enabled:
            return
        c = env.runtime.contacts
        wp.launch(
            sample_support,
            1,
            inputs=[
                env.runtime.state.body_q,
                env.model.shape_body,
                self.robots,
                c.rigid_contact_count,
                c.rigid_contact_shape0,
                c.rigid_contact_shape1,
                c.force,
                env.body_ids["toy"],
                env.body_ids["landing"],
                env.dt,
                self.total,
            ],
            device=env.model.device,
        )

    def after_step(self, env, time):
        impulse, duration, robot_peak = map(float, self.total.numpy())
        self.observation = {
            "mean_force_n": impulse / duration if duration > 0 else 0.0,
            "sample_duration_s": duration,
            "robot_contact_peak_n": robot_peak,
        }
        self.total.zero_()

    def snapshot(self):
        return dict(self.observation)
