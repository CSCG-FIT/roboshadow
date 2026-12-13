"""Door measurements and passive magnetic latch torque; never prescribe door pose."""

from collections import deque

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from sim_exam.core.physics import Mechanism

from .cabinet import DOOR_CRASH_FORCE_N, DOOR_CRASH_WINDOW_S


@wp.kernel
def latch_torque(
    q: wp.array(dtype=wp.transform),
    forces: wp.array(dtype=wp.spatial_vector),
    ids: wp.array(dtype=wp.int32),
    signs: wp.array(dtype=float),
    torques: wp.array(dtype=float),
):
    i = wp.tid()
    body = ids[i]
    rot = wp.transform_get_rotation(q[body])
    angle = signs[i] * 2.0 * wp.atan2(rot[2], rot[3])
    # The latch holds a door that is open less than 5 degrees.
    if angle > 0.0 and angle < 0.0872665:
        forces[body] = forces[body] + wp.spatial_vector(
            wp.vec3(), wp.vec3(0.0, 0.0, -signs[i] * torques[i])
        )


class Cabinet(Mechanism):
    name = "cabinet"

    def __init__(self, scene):
        self.doors = scene.mechanisms
        self.angles = {}
        self.max_angles = {}
        self.crashes = 0
        self.crash_events = []
        self.active_crashes = set()
        self.peak_door_force_n = 0.0
        self.peak_door_mean_force_n = 0.0
        self.window = deque()

    def attach(self, env):
        self.ids = wp.array(
            [env.body_ids[d["body"]] for d in self.doors],
            dtype=wp.int32,
            device=env.model.device,
        )
        self.signs = wp.array(
            [float(d["sign"]) for d in self.doors],
            dtype=wp.float32,
            device=env.model.device,
        )
        self.torques = wp.array(
            [float(d["magnet_torque_nm"]) for d in self.doors],
            dtype=wp.float32,
            device=env.model.device,
        )
        self.latched = any(d["magnet_torque_nm"] > 0 for d in self.doors)

    def before_substep(self, env, time):
        doors = {d["body"] for d in self.doors}
        forces = {}
        for contact in env._contact_pairs():
            pair = tuple(sorted((contact["a"], contact["b"])))
            if not doors.intersection(pair):
                continue
            force = float(np.linalg.norm(contact["force"][:3]))
            if force > 1e-6:
                forces[pair] = forces.get(pair, 0.0) + force
        # A crash is judged on the force averaged over the last
        # DOOR_CRASH_WINDOW_S of substeps (substeps without contact count as
        # 0 N): one solver substep of impact spike is not a press.
        self.window.append((time, forces))
        while self.window and self.window[0][0] <= time - DOOR_CRASH_WINDOW_S:
            self.window.popleft()
        mean = {}
        for _, step in self.window:
            for pair, force in step.items():
                mean[pair] = mean.get(pair, 0.0) + force / len(self.window)
        self.active_crashes.intersection_update(mean)
        active = {pair for pair, force in mean.items() if force > DOOR_CRASH_FORCE_N}
        for pair in active - self.active_crashes:
            self.crashes += 1
            self.crash_events.append(
                {"time_s": time, "pair": list(pair), "force_n": mean[pair]}
            )
        self.active_crashes.update(active)
        self.peak_door_force_n = max(
            self.peak_door_force_n, max(forces.values(), default=0.0)
        )
        self.peak_door_mean_force_n = max(
            self.peak_door_mean_force_n, max(mean.values(), default=0.0)
        )
        if self.latched:
            wp.launch(
                latch_torque,
                len(self.doors),
                inputs=[
                    env.runtime.state.body_q,
                    env.runtime.state.body_f,
                    self.ids,
                    self.signs,
                    self.torques,
                ],
                device=env.model.device,
            )

    def after_step(self, env, time):
        poses = env.runtime.get_body_state().orientation[0]
        for door in self.doors:
            angle = (
                door["sign"]
                * Rotation.from_quat(poses[env.body_ids[door["body"]]]).as_euler("xyz")[
                    2
                ]
                * 180
                / np.pi
            )
            self.angles[door["body"]] = float(angle)
            self.max_angles[door["body"]] = max(
                self.max_angles.get(door["body"], 0), float(angle)
            )

    def snapshot(self):
        return {
            "angles_deg": dict(self.angles),
            "max_angles_deg": dict(self.max_angles),
            "door_crashes": self.crashes,
            "door_crash_events": self.crash_events,
            "peak_door_force_n": self.peak_door_force_n,
            "peak_door_mean_force_n": self.peak_door_mean_force_n,
        }
