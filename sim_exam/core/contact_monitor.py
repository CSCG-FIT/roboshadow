"""GPU substep contact reductions, with one graph-captured pinned readback.

Only measured solver buffers are read. Incident timing and drop/grasp rules stay
in contacts/drops; a height prefilter avoids downloading poses for ordinary steps.
"""

import numpy as np
import warp as wp

from sim_exam.core.contacts import robot_side
from sim_exam.core.drops import DROP_HEIGHT_M


@wp.kernel
def _initialize(values: wp.array(dtype=wp.float64), pair_count: int, sentinel: int):
    i = wp.tid()
    values[i] = wp.float64(0.0)
    if i >= 4 + pair_count:
        values[i] = wp.float64(sentinel)


@wp.kernel
def _contacts(
    count: wp.array(dtype=wp.int32),
    shape0: wp.array(dtype=wp.int32),
    shape1: wp.array(dtype=wp.int32),
    force: wp.array(dtype=wp.spatial_vector),
    shape_body: wp.array(dtype=wp.int32),
    pairs: wp.array2d(dtype=wp.int32),
    pair_count: int,
    body_count: int,
    capacity: int,
    values: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    if i == 0 and count[0] > capacity:
        values[3] = wp.float64(count[0])
    if i >= wp.min(count[0], capacity):
        return
    f = force[i]
    for axis in range(6):
        if not wp.isfinite(f[axis]):
            wp.atomic_max(values, 1, wp.float64(1.0))
            return
    magnitude = wp.sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2])
    wp.atomic_max(values, 0, wp.float64(magnitude))
    a = body_count
    b = body_count
    if shape0[i] >= 0:
        a = shape_body[shape0[i]]
        if a < 0:
            a = body_count
    if shape1[i] >= 0:
        b = shape_body[shape1[i]]
        if b < 0:
            b = body_count
    pair = pairs[a, b]
    if pair >= 0 and magnitude > 1.0e-6:
        wp.atomic_add(values, 4 + pair, wp.float64(magnitude))
        wp.atomic_min(values, 4 + pair_count + pair, wp.float64(i))


@wp.kernel
def _coupling(
    wrenches: wp.array(dtype=wp.spatial_vector),
    pairs: wp.array2d(dtype=wp.int32),
    pair_count: int,
    capacity: int,
    values: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    f = wrenches[i]
    for axis in range(6):
        if not wp.isfinite(f[axis]):
            wp.atomic_max(values, 1, wp.float64(2.0))
            return
    magnitude = wp.sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2])
    wp.atomic_max(values, 0, wp.float64(magnitude))
    pair = pairs[i, wrenches.shape[0] + 1]
    if pair >= 0 and magnitude > 1.0e-6:
        values[4 + pair] = wp.float64(magnitude)
        values[4 + pair_count + pair] = wp.float64(capacity + i)


@wp.kernel
def _drop_candidates(
    body_ids: wp.array(dtype=wp.int32),
    poses: wp.array(dtype=wp.transform),
    height: float,
    values: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    if wp.transform_get_translation(poses[body_ids[i]])[2] < height:
        wp.atomic_max(values, 2, wp.float64(1.0))


class ContactMonitor:
    """Reduce each solved substep before any host mechanism clears contacts."""

    def __init__(self, env):
        self.runtime = env.runtime
        self.model = env.model
        self.labels = [*env.body_labels, "world", "deformable_material"]
        self.pairs = []
        mapping = np.full((len(self.labels), len(self.labels)), -1, dtype=np.int32)
        for a, first in enumerate(self.labels):
            for b in range(a + 1, len(self.labels)):
                second = self.labels[b]
                if robot_side(first) or robot_side(second):
                    mapping[a, b] = mapping[b, a] = len(self.pairs)
                    self.pairs.append(tuple(sorted((first, second))))
        self.mapping = wp.array(mapping, dtype=wp.int32, device=self.model.device)
        self.body_ids = wp.array(
            env.drop_capture.indices, dtype=wp.int32, device=self.model.device
        )
        self.values = wp.zeros(
            4 + 2 * len(self.pairs), dtype=wp.float64, device=self.model.device
        )
        self.host = wp.empty_like(self.values, device="cpu", pinned=True)
        self.coupling = self.runtime.get_coupling_wrench_buffer()

    def capture(self, _index=0):
        """Enqueue fixed-shape reductions and an asynchronous pinned host copy."""
        contacts = self.runtime.get_contact_buffers()
        n = len(self.pairs)
        wp.launch(
            _initialize,
            self.values.size,
            inputs=[self.values, n, contacts.capacity + self.model.body_count + 1],
            device=self.model.device,
        )
        wp.launch(
            _contacts,
            contacts.capacity,
            inputs=[
                contacts.count,
                contacts.shape0,
                contacts.shape1,
                contacts.force,
                self.model.shape_body,
                self.mapping,
                n,
                self.model.body_count,
                contacts.capacity,
                self.values,
            ],
            device=self.model.device,
        )
        if self.coupling is not None:
            wp.launch(
                _coupling,
                self.model.body_count,
                inputs=[self.coupling, self.mapping, n, contacts.capacity, self.values],
                device=self.model.device,
            )
        if len(self.body_ids):
            wp.launch(
                _drop_candidates,
                len(self.body_ids),
                inputs=[
                    self.body_ids,
                    self.runtime.state.body_q,
                    DROP_HEIGHT_M,
                    self.values,
                ],
                device=self.model.device,
            )
        wp.copy(self.host, self.values)

    def observe(self, env, time):
        # Synchronize only this stream. The GPU->CPU copy is already a graph
        # node; no array allocation, full contact readback or copy launch here.
        wp.synchronize_stream(wp.get_stream(self.model.device))
        values = self.host.numpy()
        if values[1]:
            kind = "soft-coupling" if values[1] == 2 else "contact"
            raise RuntimeError(f"Physics produced a nonfinite {kind} wrench")
        if values[3]:
            raise RuntimeError("Physics exceeded rigid contact capacity")
        env.peak_force = max(env.peak_force, float(values[0]))
        n = len(self.pairs)
        forces = values[4 : 4 + n]
        selected = np.flatnonzero(forces > 0)
        # Keep first-contact order: simultaneous events retain their original IDs.
        selected = selected[np.argsort(values[4 + n + selected], kind="stable")]
        env.contact_capture.tracker.observe_pairs(
            time, {self.pairs[i]: float(forces[i]) for i in selected}
        )
        if self.coupling is not None:
            env.metadata["soft_force_model"] = (
                "net per-body material coupling load, world N/Nm"
            )
        if values[2]:
            contacts = self.runtime.get_contacts()
            magnitudes = np.linalg.norm(contacts.force[:, :3], axis=1)
            env.drop_capture.observe(env, time, contacts, magnitudes)
        else:
            env.drop_capture.history.last_time = float(time)
