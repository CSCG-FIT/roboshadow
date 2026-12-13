"""Graph reductions must preserve the existing per-substep safety decisions."""

from types import SimpleNamespace

import numpy as np
import pytest

from sim_exam.core.contacts import ContactCapture, ContactIncidents
from sim_exam.core.drops import DropCapture
from sim_exam.core.physics import PhysicsEnvironment
from tests.scene_cache import generate_scene


@pytest.mark.gpu
def test_graph_monitor_matches_full_readback_at_every_substep():
    scene = generate_scene("S1", 1, 0)
    # Put a scene object beyond the table to exercise the exact drop path too.
    source = next(body for body in scene.bodies if not body["static"])
    source["position"] = [0.3, 1.1, 0.05]
    with PhysicsEnvironment(scene) as env:
        reference = SimpleNamespace(
            runtime=env.runtime,
            model=env.model,
            body_labels=env.body_labels,
            inactive_bodies=env.inactive_bodies,
            _contact_monitor=None,
            peak_force=0.0,
            metadata={},
            contact_capture=ContactCapture(scene, env.model, env.body_labels),
            drop_capture=DropCapture(scene, env.model, env.body_ids, env.body_labels),
        )
        observe = env._contact_monitor.observe
        samples = []

        def compare(current, time):
            observe(current, time)
            PhysicsEnvironment._measure_contacts(reference, time)
            assert current.peak_force == pytest.approx(
                reference.peak_force, rel=2e-6, abs=1e-6
            )
            assert current.contact_capture.snapshot(
                time
            ) == reference.contact_capture.snapshot(time)
            assert current.drop_capture.snapshot(
                time
            ) == reference.drop_capture.snapshot(time)
            samples.append(time)

        env._contact_monitor.observe = compare
        for _ in range(6):
            state = env.step()
        assert len(samples) == 6 * (round(0.1 / env.dt) + 1)
        assert any(e["body"] == source["id"] for e in state["drop_events"]["events"])


def test_reduced_pairs_preserve_spikes_sustained_forces_and_contact_release():
    full = ContactIncidents()
    reduced = ContactIncidents()
    for i in range(350):
        time = i * 0.002
        magnitude = 30.0 if i == 1 or 20 <= i < 25 else 0.2
        contacts = (
            [
                {"a": "left/link5", "b": "cube", "force": [magnitude, 0, 0, 0, 0, 0]},
                {"a": "cube", "b": "left/link5", "force": [-magnitude, 0, 0, 0, 0, 0]},
                {"a": "left/link3", "b": "wall", "force": [0, 1, 0, 0, 0, 0]},
            ]
            if i < 300
            else []
        )
        full.observe(time, contacts)
        reduced.observe_pairs(
            time,
            {("cube", "left/link5"): 2 * magnitude, ("left/link3", "wall"): 1.0}
            if contacts
            else {},
        )
        assert reduced.snapshot() == full.snapshot()
    assert [e["kind"] for e in full.events] == ["protective_stop", "contact"]


@pytest.mark.gpu
@pytest.mark.parametrize("invalid", ["rigid", "soft", "overflow"])
def test_monitor_rejects_nonfinite_wrenches_and_overflow(invalid):
    import warp as wp

    from sim_exam.core.contact_monitor import ContactMonitor
    from simphysica.runtime import DeviceContactBuffers

    device = "cuda:0"
    force = np.zeros((2, 6), dtype=np.float32)
    if invalid == "rigid":
        force[0, 5] = np.nan  # Invalid torque must fail even with zero force.
    coupling = np.zeros((2, 6), dtype=np.float32)
    if invalid == "soft":
        coupling[0, 4] = np.inf
    contacts = DeviceContactBuffers(
        count=wp.array(
            [3 if invalid == "overflow" else 1], dtype=wp.int32, device=device
        ),
        shape0=wp.array([0, 0], dtype=wp.int32, device=device),
        shape1=wp.array([-1, -1], dtype=wp.int32, device=device),
        force=wp.array(force, dtype=wp.spatial_vector, device=device),
        capacity=2,
    )
    env = SimpleNamespace(
        model=SimpleNamespace(
            device=wp.get_device(device),
            body_count=2,
            shape_body=wp.array([0], dtype=wp.int32, device=device),
        ),
        runtime=SimpleNamespace(
            get_contact_buffers=lambda: contacts,
            get_coupling_wrench_buffer=lambda: wp.array(
                coupling, dtype=wp.spatial_vector, device=device
            ),
        ),
        body_labels=["left/link7", "cube"],
        drop_capture=SimpleNamespace(indices=np.array([], dtype=np.int32)),
    )
    monitor = ContactMonitor(env)
    with wp.ScopedCapture(device=device) as capture:
        monitor.capture()
    wp.capture_launch(capture.graph)
    with pytest.raises(
        RuntimeError, match="capacity" if invalid == "overflow" else "nonfinite"
    ):
        monitor.observe(env, 0.0)


@pytest.mark.gpu
def test_graph_reduces_manifolds_world_pairs_and_soft_loads_without_stale_tail():
    import warp as wp

    from sim_exam.core.contact_monitor import ContactMonitor
    from simphysica.runtime import DeviceContactBuffers

    device = "cuda:0"
    force = wp.array(
        [
            [1, 0, 0, 0, 0, 0],
            [30, 0, 0, 0, 0, 0],
            [-40, 0, 0, 0, 0, 0],
            [80, 0, 0, 0, 0, 0],
            [100, 0, 0, 0, 0, 0],
        ],
        dtype=wp.spatial_vector,
        device=device,
    )
    count = wp.zeros(1, dtype=wp.int32, device=device)
    coupling = wp.array(
        [[3, 4, 0, 0, 0, 0], [0] * 6, [0] * 6], dtype=wp.spatial_vector, device=device
    )
    contacts = DeviceContactBuffers(
        count=count,
        shape0=wp.array([1, 0, 2, -1, 0], dtype=wp.int32, device=device),
        shape1=wp.array([-1, 2, 0, -1, 0], dtype=wp.int32, device=device),
        force=force,
        capacity=5,
    )
    env = SimpleNamespace(
        model=SimpleNamespace(
            device=wp.get_device(device),
            body_count=3,
            shape_body=wp.array([0, 1, 2], dtype=wp.int32, device=device),
        ),
        runtime=SimpleNamespace(
            get_contact_buffers=lambda: contacts,
            get_coupling_wrench_buffer=lambda: coupling,
        ),
        body_labels=["left/link7", "left/link3", "cube"],
        drop_capture=SimpleNamespace(
            indices=np.array([], dtype=np.int32),
            history=SimpleNamespace(last_time=None),
        ),
        contact_capture=SimpleNamespace(tracker=ContactIncidents()),
        peak_force=0.0,
        metadata={},
    )
    monitor = ContactMonitor(env)
    with wp.ScopedCapture(device=device) as capture:
        monitor.capture()
    reference = ContactIncidents()
    # Run past the 0.1 s separation gap after the last contact.
    for index in range(380):
        active = 0 < index < 310
        count.assign(np.array([5 if active else 0], dtype=np.int32))
        wp.capture_launch(capture.graph)
        time = index * 0.002
        monitor.observe(env, time)
        reference.observe(
            time,
            (
                [
                    {"a": "left/link3", "b": "world", "force": [1, 0, 0]},
                    {"a": "left/link7", "b": "cube", "force": [30, 0, 0]},
                    {"a": "cube", "b": "left/link7", "force": [-40, 0, 0]},
                ]
                if active
                else []
            )
            + [{"a": "left/link7", "b": "deformable_material", "force": [3, 4, 0]}],
        )
        assert env.contact_capture.tracker.snapshot() == reference.snapshot()
    assert env.peak_force == 100.0
    # The finger pressing on the cube is a press, the arm link rubbing the world
    # a penalty contact; the finger's soft load is exempt from the duration.
    assert [event["kind"] for event in reference.events] == ["press", "contact"]
    assert not env.contact_capture.tracker.active
