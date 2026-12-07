"""Passive tea-cabinet latch: bounded closing torque, measured angle history."""

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from sim_exam.core.physics import Mechanism


@wp.kernel
def latch(
    q: wp.array(dtype=wp.transform),
    forces: wp.array(dtype=wp.spatial_vector),
    body: int,
    closed: wp.quat,
):
    r = wp.quat_inverse(closed) * wp.transform_get_rotation(q[body])
    # Opening angle about the -Z hinge axis; the magnet pulls back toward 0.
    a = -2.0 * wp.atan2(r[2], r[3])
    if a > 0.0 and a < 0.0872665:
        forces[body] = forces[body] + wp.spatial_vector(
            wp.vec3(), wp.quat_rotate(closed, wp.vec3(0.0, 0.0, 0.15))
        )


class TeaCabinet(Mechanism):
    name = "tea_cabinet"

    def __init__(self, scene):
        self.angle = 0.0
        self.maximum = 0.0
        self.closed = Rotation.from_quat(
            next(b["quaternion"] for b in scene.bodies if b["id"] == "tea_door")
        )

    def before_substep(self, env, time):
        wp.launch(
            latch,
            1,
            inputs=[
                env.runtime.state.body_q,
                env.runtime.state.body_f,
                env.body_ids["tea_door"],
                wp.quat(*self.closed.as_quat()),
            ],
            device=env.model.device,
        )

    def after_step(self, env, time):
        q = env.runtime.get_body_state().orientation[0, env.body_ids["tea_door"]]
        # Positive when opened outward (rotation about the -Z hinge axis).
        self.angle = float(
            -(self.closed.inv() * Rotation.from_quat(q)).as_euler("xyz")[2]
            * 180
            / np.pi
        )
        self.maximum = max(self.maximum, self.angle)

    def snapshot(self):
        return {"angle_deg": self.angle, "max_angle_deg": self.maximum}
