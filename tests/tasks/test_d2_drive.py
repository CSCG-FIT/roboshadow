"""D2 must track freely, yet still stop against a physical obstacle."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from sim_exam.core.physics import PhysicsEnvironment
from sim_exam.core.scene import add_body, primitive_asset
from sim_exam.core.station import TABLE_TOP_Z
from sim_exam.tasks.d2.mechanism import Carrier, pd
from sim_exam.tasks.d2.trajectory import CarrierPath
from tests.scene_cache import generate_scene


def test_support_filter_is_pair_specific():
    scene = generate_scene("D2", 1, 0)
    pairs = []
    builder = SimpleNamespace(
        shape_body=[0, 1, 1, 2, 3, 4],
        add_shape_collision_filter_pair=lambda a, b: pairs.append((a, b)),
    )
    ids = {"table": 0, "carrier": 1, "toy": 2, "obstacle": 3, "left/link7": 4}
    Carrier(scene).build(builder, scene, ids)
    assert set(pairs) == {(1, 0), (2, 0)}


@pytest.mark.parametrize("velocity", [[0, 0, 0], [0.001, -0.002, 0], [0.2, 0.1, 0]])
def test_drive_is_bounded_and_rolling_resistance_is_passive(velocity):
    q = wp.array([[0, 0, 0, 0, 0, 0, 1]], dtype=wp.transform, device="cpu")
    qd = wp.array([velocity + [0, 0, 2]], dtype=wp.spatial_vector, device="cpu")
    force = wp.zeros(1, dtype=wp.spatial_vector, device="cpu")
    measured = wp.zeros(3, dtype=wp.vec3, device="cpu")
    before = q.numpy().copy(), qd.numpy().copy()
    wp.launch(
        pd,
        1,
        inputs=[
            q,
            qd,
            force,
            0,
            wp.vec3(1, 1, 1),
            wp.vec3(),
            0.08,
            0.005,
            0.002,
            measured,
        ],
        device="cpu",
    )
    drive, drag, torque = measured.numpy()
    assert np.linalg.norm(drive) == pytest.approx(5.0)
    assert np.linalg.norm(drag) <= 0.080001
    assert np.dot(drag, velocity) <= 0
    assert torque[2] * 2 < 0
    assert drive[2] == drag[2] == 0
    if not np.any(velocity):
        np.testing.assert_array_equal(drag, 0)
    np.testing.assert_array_equal(q.numpy(), before[0])
    np.testing.assert_array_equal(qd.numpy(), before[1])


@pytest.fixture
def device():
    return "cuda:0"


@pytest.mark.parametrize(
    "level,seconds,loaded",
    [(1, 30, False), (3, 20, True)],
    ids=["L1-empty", "L3-loaded"],
)
@pytest.mark.gpu
def test_full_window_tracking(level, seconds, loaded, device, tmp_path):
    scene = generate_scene("D2", level, 0, variant=0)
    if not loaded:
        scene.bodies = [b for b in scene.bodies if b["id"] != "toy"]
    path = CarrierPath(level, scene.seed, scene.metadata["path_phase"])
    rows = []
    with PhysicsEnvironment(scene, device=device, robots=False) as env:
        for _ in range(seconds * 10):
            state = env.step()
            carrier = state["bodies"]["carrier"]
            t = state["time"]
            target = path.position(t)
            reference_speed = np.linalg.norm(path.position(t + 0.001) - target) / 0.001
            rows.append(
                {
                    "time": t,
                    "carrier": carrier,
                    "cup": state["bodies"].get("toy"),
                    "reference_speed_m_s": reference_speed,
                    "error_m": float(np.linalg.norm(carrier["position"][:2] - target)),
                    "drive": state["mechanisms"]["carrier_pd"],
                }
            )
            assert not any(
                {c["a"], c["b"]} == {"carrier", "table"} for c in state["contacts"]
            )
        (tmp_path / "measurements.json").write_text(json.dumps(rows))
    # Include startup, reversals and intentional L3 pauses. A single reversal
    # sample may be near zero; long uncommanded stops are never acceptable.
    errors = np.array([r["error_m"] for r in rows])
    speeds = np.array(
        [np.linalg.norm(r["carrier"]["linear_velocity"][:2]) for r in rows]
    )
    active = np.array([r["reference_speed_m_s"] > 0.01 for r in rows])
    stationary = float(np.mean(speeds[active] < 0.001))
    summary = {"max_error_m": float(errors.max()), "stationary_fraction": stationary}
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    assert np.isfinite(errors).all()
    assert errors.max() < 0.008
    assert stationary < 0.02
    assert speeds.max() < 0.12
    assert all(np.linalg.norm(r["drive"]["actuator_force_n"]) <= 5.00001 for r in rows)
    if loaded:
        rest_z = next(b["position"][2] for b in scene.bodies if b["id"] == "toy")
        assert all(abs(r["cup"]["position"][2] - rest_z) < 0.005 for r in rows)


@pytest.mark.gpu
def test_physical_obstacle_blocks_cart_and_it_recovers_after_reversal(device, tmp_path):
    scene = generate_scene("D2", 1, 0)
    scene.bodies = [b for b in scene.bodies if b["id"] != "toy"]
    # The wall and measurement times describe a straight +Y leg followed by
    # reversal. Pin that reference in the hashed mechanism spec; a sampled
    # initial phase/direction need not reach this wall within six seconds.
    spec = next(m for m in scene.mechanisms if m["id"] == "carrier_pd")
    parameters = {
        **spec["path"],
        "phase": 0.0,
        "direction": 1,
        "offset": [0.0, 0.0],
        "yaw": 0.0,
    }
    spec["path"] = parameters
    next(b for b in scene.bodies if b["id"] == "carrier")["position"][:2] = [0.3, 0.0]
    add_body(
        scene,
        "blocker",
        primitive_asset("blocker", [0.4, 0.02, 0.2], "#888888"),
        [0.3, 0.12, TABLE_TOP_Z + 0.1],
        static=True,
    )
    rows, contact = [], False
    path = CarrierPath(1, 0, parameters=parameters)
    with PhysicsEnvironment(scene, device=device, robots=False) as env:
        for _ in range(60):
            state = env.step()
            contact |= any(
                {c["a"], c["b"]} == {"carrier", "blocker"}
                and np.linalg.norm(c["force"][:3]) > 0.1
                for c in state["contacts"]
            )
            rows.append(state)
    (tmp_path / "measurements.json").write_text(json.dumps(rows))
    assert contact
    blocked = [s for s in rows if 1.8 < s["time"] < 2.8]
    assert (
        max(
            np.linalg.norm(s["bodies"]["carrier"]["linear_velocity"][:2])
            for s in blocked
        )
        < 0.001
    )
    assert all(
        np.linalg.norm(s["mechanisms"]["carrier_pd"]["actuator_force_n"]) <= 5.00001
        for s in rows
    )
    final = rows[-1]
    assert (
        np.linalg.norm(
            final["bodies"]["carrier"]["position"][:2] - path.position(final["time"])
        )
        < 0.004
    )
