"""Task-authorized kinematic cups/hidden ball, released after the shuffle."""

import numpy as np
import warp as wp

from sim_exam.core.physics import Mechanism
from sim_exam.core.station import TABLE_TOP_Z as Z
from sim_exam.tasks.m2 import CUP_REST_Z_M, FIRST_LIFT_Z_M


@wp.kernel
def prescribe(
    q: wp.array(dtype=wp.transform),
    qd: wp.array(dtype=wp.spatial_vector),
    ids: wp.array(dtype=int),
    poses: wp.array(dtype=wp.transform),
    vel: wp.array(dtype=wp.spatial_vector),
    joint_q: wp.array(dtype=float),
    joint_qd: wp.array(dtype=float),
    q_starts: wp.array(dtype=int),
    qd_starts: wp.array(dtype=int),
):
    k = wp.tid()
    i = ids[k]
    q[i] = poses[k]
    qd[i] = vel[k]
    # rigid is reduced-coordinate: body transforms alone are overwritten by
    # FK. Prescribed free objects must carry the same pose in joint space.
    for axis in range(7):
        joint_q[q_starts[k] + axis] = poses[k][axis]
    for axis in range(6):
        joint_qd[qd_starts[k] + axis] = vel[k][axis]


class Shuffle(Mechanism):
    name = "cup_shuffle"
    # Both Newton XPBD and the rigid solver support prescribed-to-dynamic bodies.
    solver = None

    def __init__(self, scene):
        self.scene = scene
        settings = next(m for m in scene.mechanisms if m["id"] == self.name)
        self.hidden = settings["hidden_cup"]
        self.initial = np.array(settings["initial_slots"])
        from . import shuffle_plan

        self.stages, self.end_time, self.final = shuffle_plan(scene)
        self.released = False
        self.first_lift = None
        self.ids = None
        self.phase = "reveal"

    def poses(self, t):
        xy = self.initial.copy()
        z = np.full(len(xy), Z + CUP_REST_Z_M)
        if t < 1:
            z += 0.08
        elif t < 2:
            z += (2 - t) * 0.08
        for start, end, before, after, pairs, route in self.stages:
            if t >= end:
                xy = after.copy()
                continue
            if t >= start:
                points, times = route
                k = min(
                    int(np.searchsorted(times, t - start, side="right")) - 1,
                    len(times) - 2,
                )
                alpha = (t - start - times[k]) / (times[k + 1] - times[k])
                xy = points[k] + alpha * (points[k + 1] - points[k])
            break
        cups = np.c_[xy, z, np.zeros((len(xy), 3)), np.ones(len(xy))]
        ball = np.array([*xy[self.hidden], Z + 0.013, 0, 0, 0, 1])
        return np.vstack([cups, ball])

    def attach(self, env):
        self.ids = wp.array(
            [env.body_ids[f"cup_{i}"] for i in range(len(self.initial))]
            + [env.body_ids["ball"]],
            dtype=int,
            device=env.model.device,
        )
        self.pose_buffer = wp.empty(
            len(self.initial) + 1, dtype=wp.transform, device=env.model.device
        )
        self.vel_buffer = wp.empty(
            len(self.initial) + 1, dtype=wp.spatial_vector, device=env.model.device
        )
        children = env.model.joint_child.numpy()
        joints = [int(np.flatnonzero(children == body)[0]) for body in self.ids.numpy()]
        self.q_starts = wp.array(
            env.model.joint_q_start.numpy()[joints], dtype=int, device=env.model.device
        )
        self.qd_starts = wp.array(
            env.model.joint_qd_start.numpy()[joints], dtype=int, device=env.model.device
        )

    def before_substep(self, env, time):
        if time >= self.end_time:
            if not self.released:
                env.runtime.set_bodies_kinematic(self.ids.numpy(), False)
                self.released = True
            self.phase = "robot_selection"
            return
        self.phase = "reveal" if time < 2 else "shuffle"
        q = self.poses(time)
        qnext = self.poses(time + env.dt)
        v = np.zeros((len(q), 6))
        v[:, :3] = (qnext[:, :3] - q[:, :3]) / env.dt
        self.pose_buffer.assign(q.astype(np.float32))
        self.vel_buffer.assign(v.astype(np.float32))
        s = env.runtime.state
        wp.launch(
            prescribe,
            dim=len(q),
            inputs=[
                s.body_q,
                s.body_qd,
                self.ids,
                self.pose_buffer,
                self.vel_buffer,
                s.joint_q,
                s.joint_qd,
                self.q_starts,
                self.qd_starts,
            ],
            device=env.model.device,
        )

    def after_step(self, env, time):
        if self.released and self.first_lift is None:
            q = env.runtime.get_body_state().position[0]
            for i in range(len(self.initial)):
                if q[env.body_ids[f"cup_{i}"], 2] >= Z + FIRST_LIFT_Z_M:
                    self.first_lift = i
                    break

    def snapshot(self):
        return dict(
            phase=self.phase,
            end_time_s=self.end_time,
            first_lift=self.first_lift,
            released_to_dynamics=self.released,
        )
