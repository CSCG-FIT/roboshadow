"""Compact, read-only substep observations for the handoff evidence rules.

The GPU reduces contacts to maximum force per body pair. The evidence uses only
force thresholds and pair membership, so positions/normals and duplicate shape
contacts need not cross the PCIe bus. Poses, COM velocities and live commanded
finger targets are copied in the same pinned transfer. COM offsets and finger
origin velocities are calculated in double precision on the GPU, matching the
full snapshot's normalized-quaternion convention. Sampling is unchanged.
"""

import weakref

import numpy as np
import warp as wp

from sim_exam.core.physics import station_label


@wp.kernel
def _poses(
    ids: wp.array[int],
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
    local_com: wp.array[wp.vec3],
    values: wp.array[wp.float64],
):
    i = wp.tid()
    q, v = poses[ids[i]], velocities[ids[i]]
    for k in range(7):
        values[19 * i + k] = wp.float64(q[k])
    for k in range(6):
        values[19 * i + 7 + k] = wp.float64(v[k])
    rotation = wp.normalize(
        wp.quatd(wp.float64(q[3]), wp.float64(q[4]), wp.float64(q[5]), wp.float64(q[6]))
    )
    offset = wp.quat_rotate(rotation, wp.vec3d(local_com[ids[i]]))
    position = wp.vec3d(wp.float64(q[0]), wp.float64(q[1]), wp.float64(q[2]))
    linear = wp.vec3d(wp.float64(v[0]), wp.float64(v[1]), wp.float64(v[2]))
    angular = wp.vec3d(wp.float64(v[3]), wp.float64(v[4]), wp.float64(v[5]))
    center = position + offset
    origin_velocity = linear - wp.cross(angular, offset)
    for k in range(3):
        values[19 * i + 13 + k] = center[k]
        values[19 * i + 16 + k] = origin_velocity[k]


@wp.kernel
def _grippers(
    ids: wp.array2d[int],
    targets: wp.array[float],
    finger_start: int,
    offset: int,
    values: wp.array[wp.float64],
):
    i = wp.tid()
    values[offset + 7 * i] = wp.abs(wp.float64(targets[ids[i, 0]])) + wp.abs(
        wp.float64(targets[ids[i, 1]])
    )
    left = 19 * (finger_start + 2 * i)
    right = left + 19
    for k in range(3):
        values[offset + 7 * i + 1 + k] = (
            values[left + k] + values[right + k]
        ) * wp.float64(0.5)
        values[offset + 7 * i + 4 + k] = (
            values[left + 16 + k] + values[right + 16 + k]
        ) * wp.float64(0.5)


@wp.kernel
def _pairs(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    force: wp.array[wp.spatial_vector],
    shape_body: wp.array[int],
    nbody: int,
    offset: int,
    values: wp.array[wp.float64],
):
    i = wp.tid()
    if i >= count[0]:
        return
    a, b = int(nbody), int(nbody)
    if shape0[i] >= 0:
        a = shape_body[shape0[i]]
    if shape1[i] >= 0:
        b = shape_body[shape1[i]]
    if a < 0:
        a = nbody
    if b < 0:
        b = nbody
    if a == b:
        return
    f = force[i]
    # Python snapshot converts float32 entries to double before np.linalg.norm.
    x, y, z = wp.float64(f[0]), wp.float64(f[1]), wp.float64(f[2])
    magnitude = wp.sqrt(x * x + y * y + z * z)
    wp.atomic_max(values, offset + wp.min(a, b) * (nbody + 1) + wp.max(a, b), magnitude)


class HandoffObservation:
    def __init__(self, env, level):
        self.env = weakref.proxy(env)
        wanted = (
            ["bottle"] if level == 1 else ["ball"] if level == 3 else ["plug", "socket"]
        )
        self.sides = [robot["id"] for robot in env.scene.robots]
        self.labels = wanted + [
            f"{side}/link{k}" for side in self.sides for k in (7, 8)
        ]
        self.indices = [env.body_labels.index(label) for label in self.labels]
        self.has_com = [index in env.nonzero_com for index in self.indices]
        self.finger_start = len(wanted)
        self.finger_labels = [[f"{side}/link7", f"{side}/link8"] for side in self.sides]
        self.pair_labels = [*env.body_labels, "world"]
        self.ids = wp.array(self.indices, dtype=int, device=env.model.device)
        starts = env.model.joint_q_start.numpy()
        targets = env.runtime.joint_position_target_buffer
        if len(targets) != env.model.joint_coord_count:
            starts = env.model.joint_qd_start.numpy()
        joints = {
            station_label(label): int(starts[i])
            for i, label in enumerate(env.model.joint_label)
        }
        self.target_ids = wp.array(
            [[joints[f"{s}/joint7"], joints[f"{s}/joint8"]] for s in self.sides],
            dtype=int,
            device=env.model.device,
        )
        # The full snapshot's rule (core/physics.py): a gripper is closed when
        # its commanded opening is 5 mm short of the model's largest.
        dofs = env.model.joint_qd_start.numpy()
        lower = env.model.joint_limit_lower.numpy()
        upper = env.model.joint_limit_upper.numpy()
        index = {
            station_label(label): i for i, label in enumerate(env.model.joint_label)
        }
        self.closed_below = [
            sum(
                max(
                    abs(float(lower[dofs[index[f"{s}/{j}"]]])),
                    abs(float(upper[dofs[index[f"{s}/{j}"]]])),
                )
                for j in ("joint7", "joint8")
            )
            - 0.005
            for s in self.sides
        ]
        self.gripper_offset = 19 * len(self.labels)
        self.pair_offset = self.gripper_offset + 7 * len(self.sides)
        self.nbody = len(env.body_labels)
        self.values = wp.zeros(
            self.pair_offset + (self.nbody + 1) ** 2,
            dtype=wp.float64,
            device=env.model.device,
        )
        self.host = wp.empty_like(self.values, device="cpu", pinned=True)
        self.host_values = self.host.numpy()
        self.graphs = {}

    def _capture(self):
        env = self.env
        self.values.zero_()
        wp.launch(
            _poses,
            len(self.labels),
            inputs=[
                self.ids,
                env.runtime.state.body_q,
                env.runtime.state.body_qd,
                env.model.body_com,
                self.values,
            ],
            device=env.model.device,
        )
        wp.launch(
            _grippers,
            len(self.sides),
            inputs=[
                self.target_ids,
                env.runtime.joint_position_target_buffer,
                self.finger_start,
                self.gripper_offset,
                self.values,
            ],
            device=env.model.device,
        )
        c = env.runtime.get_contact_buffers()
        wp.launch(
            _pairs,
            c.capacity,
            inputs=[
                c.count,
                c.shape0,
                c.shape1,
                c.force,
                env.model.shape_body,
                self.nbody,
                self.pair_offset,
                self.values,
            ],
            device=env.model.device,
        )
        wp.copy(self.host, self.values)

    def snapshot(self):
        env = self.env
        c = env.runtime.get_contact_buffers()
        key = (
            env.runtime.state.body_q.ptr,
            env.runtime.state.body_qd.ptr,
            env.runtime.joint_position_target_buffer.ptr,
            env.model.body_com.ptr,
            c.count.ptr,
            c.shape0.ptr,
            c.shape1.ptr,
            c.force.ptr,
        )
        if key not in self.graphs:
            with wp.ScopedCapture(device=env.model.device) as capture:
                self._capture()
            self.graphs[key] = capture.graph
        wp.capture_launch(self.graphs[key])
        wp.synchronize_stream(wp.get_stream(env.model.device))
        values = self.host_values
        bodies = {}
        for i, label in enumerate(self.labels):
            row = values[19 * i : 19 * (i + 1)]
            body = dict(
                position=row[:3].tolist(),
                quaternion=row[3:7].tolist(),
                linear_velocity=row[7:10].tolist(),
                angular_velocity=row[10:13].tolist(),
            )
            if self.has_com[i]:
                body["center_of_mass_position"] = row[13:16].tolist()
            bodies[label] = body
        grippers = {}
        for i, side in enumerate(self.sides):
            start = self.gripper_offset + 7 * i
            row = values[start : start + 7]
            grippers[side] = dict(
                finger_bodies=list(self.finger_labels[i]),
                closed=bool(row[0] < self.closed_below[i]),
                position=row[1:4].tolist(),
                linear_velocity=row[4:7].tolist(),
            )
        matrix = values[self.pair_offset :].reshape(self.nbody + 1, self.nbody + 1)
        pairs = [
            {
                "a": self.pair_labels[a],
                "b": self.pair_labels[b],
                "force": [float(matrix[a, b]), 0.0, 0.0, 0.0, 0.0, 0.0],
            }
            for a, b in zip(*np.nonzero(matrix))
        ]
        return {"bodies": bodies, "grippers": grippers, "contacts": pairs}
