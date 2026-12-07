"""Externally driven conveyor slats; target objects remain unconstrained dynamics."""

import warp as wp

from sim_exam.core.physics import Mechanism


@wp.kernel
def advance_belt(
    q: wp.array(dtype=wp.transform),
    qd: wp.array(dtype=wp.spatial_vector),
    ids: wp.array(dtype=wp.int32),
    joint_q: wp.array(dtype=float),
    joint_qd: wp.array(dtype=float),
    q_starts: wp.array(dtype=wp.int32),
    qd_starts: wp.array(dtype=wp.int32),
    time: float,
    speed: float,
    z: float,
    start: float,
    pitch: float,
    length: float,
):
    i = wp.tid()
    body = ids[i]
    phase = float(i) * pitch - speed * time
    x = start + phase - wp.floor(phase / length) * length
    q[body] = wp.transform(wp.vec3(x, 0.0, z), wp.quat_identity())
    qd[body] = wp.spatial_vector(wp.vec3(-speed, 0.0, 0.0), wp.vec3())
    # MuJoCo consumes generalized coordinates; body transforms alone are
    # overwritten by FK. Drive only these prescribed conveyor free joints.
    qs, ds = q_starts[i], qd_starts[i]
    joint_q[qs] = x
    joint_q[qs + 1] = 0.0
    joint_q[qs + 2] = z
    joint_q[qs + 3] = 0.0
    joint_q[qs + 4] = 0.0
    joint_q[qs + 5] = 0.0
    joint_q[qs + 6] = 1.0
    joint_qd[ds] = -speed
    for k in range(1, 6):
        joint_qd[ds + k] = 0.0


class Conveyor(Mechanism):
    name = "conveyor"

    def __init__(self, scene):
        spec = scene.mechanisms[0]
        self.speed = spec["speed_m_s"]
        self.slats = spec["slats"]
        self.layout = (spec["start_x"], spec["pitch_m"], spec["length_m"])
        self.time = 0.0
        self.items = {b["id"] for b in scene.bodies if "item" in b["tags"]}
        self.bin = scene.regions["catch_bin"]
        self.missed = {}
        self.discharged = {}

    def attach(self, env):
        import numpy as np
        from newton import JointType

        body_ids = [env.body_ids[f"belt_{k}"] for k in range(self.slats)]
        self.ids = wp.array(
            body_ids,
            dtype=wp.int32,
            device=env.model.device,
        )
        children = env.model.joint_child.numpy()
        joints = [int(np.flatnonzero(children == body)[0]) for body in body_ids]
        if any(
            env.model.joint_type.numpy()[joint] != JointType.FREE for joint in joints
        ):
            raise ValueError("Conveyor slats must have prescribed free joints")
        self.q_starts = wp.array(
            env.model.joint_q_start.numpy()[joints],
            dtype=wp.int32,
            device=env.model.device,
        )
        self.qd_starts = wp.array(
            env.model.joint_qd_start.numpy()[joints],
            dtype=wp.int32,
            device=env.model.device,
        )
        self.z = next(b["position"][2] for b in env.scene.bodies if b["id"] == "belt_0")

    def before_substep(self, env, time):
        wp.launch(
            advance_belt,
            self.slats,
            inputs=[
                env.runtime.state.body_q,
                env.runtime.state.body_qd,
                self.ids,
                env.runtime.state.joint_q,
                env.runtime.state.joint_qd,
                self.q_starts,
                self.qd_starts,
                time,
                self.speed,
                self.z,
                *self.layout,
            ],
            device=env.model.device,
        )

    def after_step(self, env, time):
        import numpy as np

        from sim_exam.core.contacts import held_by

        self.time = time
        state = env.snapshot()
        belt_contacts = set()
        for contact in state["contacts"]:
            if contact["a"].startswith("belt_"):
                belt_contacts.add(contact["b"])
            if contact["b"].startswith("belt_"):
                belt_contacts.add(contact["a"])
        for name in self.items:
            x = state["bodies"][name]["position"][0]
            if (
                name not in self.missed
                and x < 0.20
                and name in belt_contacts
                and held_by(name, state) is None
            ):
                self.missed[name] = time
            offset = np.subtract(state["bodies"][name]["position"], self.bin["center"])
            if name not in self.discharged and np.all(
                np.abs(offset) <= self.bin["half_size"]
            ):
                self.discharged[name] = time

    def snapshot(self):
        return {
            "speed_m_s": self.speed,
            "time_s": self.time,
            "drive": "kinematic slats with native friction",
            "missed": dict(self.missed),
            "discharged": dict(self.discharged),
        }


class InspectionHistory(Mechanism):
    """Measure actual lifting and horizontal-axis reorientation for L2/L3 reports."""

    name = "inspection"

    def __init__(self, scene):
        self.initial = {b["id"]: b for b in scene.bodies if "item" in b["tags"]}
        self.lifted = set()
        self.inspected = set()

    def after_step(self, env, time):
        import numpy as np
        from scipy.spatial.transform import Rotation

        from sim_exam.core.contacts import held_by

        poses = env.runtime.get_body_state()
        state = env.snapshot()
        for name, source in self.initial.items():
            index = env.body_ids[name]
            if poses.position[0, index, 2] > source["position"][2] + 0.015 and held_by(
                name, state
            ):
                self.lifted.add(name)
            axis = Rotation.from_quat(poses.orientation[0, index]).apply([0, 0, 1])
            if name in self.lifted and np.arccos(np.clip(axis[2], -1, 1)) >= np.pi / 3:
                self.inspected.add(name)

    def snapshot(self):
        return {
            "lifted": sorted(self.lifted),
            "inspected": sorted(self.inspected),
            "flip_inspection_rate": len(self.inspected) / len(self.initial),
        }
