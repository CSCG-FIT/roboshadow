"""T3 contact history, insertion depth, and authored workspace regressions."""

from types import SimpleNamespace

import numpy as np
import pytest

from sim_exam.core.reward import RewardEvaluator
from sim_exam.tasks.t3 import HandoffEvidence, geometry, insertion, quality
from tests.scene_cache import generate_scene


def contact(body, other):
    return {"a": body, "b": other, "force": [2, 0, 0, 0, 0, 0]}


def handoff_state():
    return {
        "bodies": {
            "bottle": {"position": [0.32, 0, 0.14], "linear_velocity": [0, 0, 0]}
        },
        "contacts": [],
    }


def observe(evidence, state, time, sides, *, table=False):
    state["contacts"] = [
        contact("bottle", f"{side}/link{i}") for side in sides for i in [7, 8]
    ]
    if table:
        state["contacts"].append(contact("bottle", "table"))
    evidence.before_substep(SimpleNamespace(snapshot=lambda: state), time)


def test_table_contact_interrupts_pending_handoff():
    evidence = HandoffEvidence(generate_scene("T3", 1, variant=0))
    state = handoff_state()
    observe(evidence, state, 0, ["left", "right"])
    observe(evidence, state, 0.001, ["left", "right"], table=True)
    observe(evidence, state, 0.002, ["right"])
    assert not evidence.snapshot()["air_handoff"]
    observe(evidence, state, 0.003, ["left", "right"])
    observe(evidence, state, 0.004, ["right"])
    assert evidence.snapshot()["air_handoff"]
    assert evidence.snapshot()["handoff_duration_s"] == pytest.approx(0.001)


def test_handoff_requires_shared_airspace_and_freezes_velocity_metric():
    evidence = HandoffEvidence(generate_scene("T3", 1, variant=0))
    state = handoff_state()
    state["bodies"]["bottle"]["position"][1] = 0.2
    observe(evidence, state, 0, ["left", "right"])
    observe(evidence, state, 0.001, ["right"])
    assert not evidence.snapshot()["air_handoff"]
    state["bodies"]["bottle"]["position"][1] = 0
    observe(evidence, state, 0.002, ["left", "right"])
    state["bodies"]["bottle"]["linear_velocity"] = [0.02, 0, 0]
    observe(evidence, state, 0.003, ["right"])
    state["bodies"]["bottle"]["linear_velocity"] = [1, 0, 0]
    observe(evidence, state, 0.004, ["right"])
    assert evidence.snapshot()["max_handoff_dv"] == pytest.approx(0.02)


def insertion_state(depth):
    from scipy.spatial.transform import Rotation

    socket_position = np.array([0.30, 0, 0.12])
    socket_rotation = Rotation.identity()
    plug_position = socket_position + socket_rotation.apply(
        np.add(geometry.PORT_OFFSET, [geometry.FACE_CONTACT_X - depth, 0, 0])
    )
    bodies = {
        "socket": {
            "position": socket_position.tolist(),
            "quaternion": [0, 0, 0, 1],
            "linear_velocity": [0, 0, 0],
            "angular_velocity": [0, 0, 0],
        },
        "plug": {
            "position": plug_position.tolist(),
            "quaternion": list(geometry.PLUG_IN_JACK_ROTATION),
            "linear_velocity": [0, 0, 0],
            "angular_velocity": [0, 0, 0],
        },
    }
    return {
        "bodies": bodies,
        "grippers": {
            side: {"closed": True, "finger_bodies": [f"{side}/link7", f"{side}/link8"]}
            for side in ["left", "right"]
        },
        "contacts": [
            contact(body, f"{side}/link{i}")
            for body, side in [("plug", "left"), ("socket", "right")]
            for i in [7, 8]
        ],
        "mechanisms": {},
    }


def test_insertion_quality_is_continuous_and_rejects_table_support():
    ev = RewardEvaluator(generate_scene("T3", 2, variant=0))
    state = insertion_state(0.01)
    assert quality(ev, state)[0] == pytest.approx(0.5)
    assert not insertion(ev, state, depth=True)
    state = insertion_state(0.018)
    assert quality(ev, state)[0] == pytest.approx(0.9)
    assert insertion(ev, state, depth=True)
    state["contacts"].append(contact("socket", "table"))
    assert quality(ev, state)[0] == 0
    assert not insertion(ev, state, depth=True)


def test_keyed_cavity_has_real_one_mm_chamfer_and_small_throat_clearance():
    face = 0.018
    parts = geometry._keyed_cavity_walls(
        face, 0.0, 0.0, (-0.011, 0.011), (-0.012, 0.012), ("y", "z")
    )
    hulls = [np.array(p["vertices"]) for p in parts if p["shape"] == "convex"]
    assert len(hulls) == 6
    # Side wall: throat is one clearance wider than the plug, the entrance
    # flares by exactly 1 mm over the last 1 mm of depth.
    side = next(h for h in hulls if h[:, 1].min() > 0 and h[:, 2].min() < -0.007)
    assert side[np.isclose(side[:, 0], face - 0.001), 1].min() == pytest.approx(
        geometry.PLUG_WIDTH / 2 + 0.00025
    )
    assert side[np.isclose(side[:, 0], face), 1].min() == pytest.approx(
        geometry.PLUG_WIDTH / 2 + 0.00025 + 0.001
    )
    # Keyway roof clears the resting latch lever by the same clearance.
    roof = next(h for h in hulls if h[:, 2].min() > geometry.CAVITY_HALF_HEIGHT)
    assert roof[:, 2].min() == pytest.approx(
        geometry.PLUG_HEIGHT / 2 + 0.00025 + geometry.LATCH_HEIGHT + 0.00025
    )
    from scipy.spatial import ConvexHull

    equations = [ConvexHull(h).equations for h in hulls]
    for x in np.linspace(face - geometry.CAVITY_DEPTH + 0.0005, face - 0.0005, 5):
        assert not any(np.max(e @ [x, 0, 0, 1]) <= 1e-8 for e in equations)
        assert not any(
            np.max(e @ [x, 0, geometry.CAVITY_HALF_HEIGHT + 0.0008, 1]) <= 1e-8
            for e in equations
        )


def test_plug_fits_the_switch_port_only_when_keyed_and_within_clearance():
    from scipy.spatial.transform import Rotation

    from tests.geometry import overlap, solids, transform

    switch = solids({"collision": geometry.switch_parts()})
    keyed = Rotation.from_quat(geometry.PLUG_IN_JACK_ROTATION)

    def collides(offset, roll_deg=0.0):
        position = np.add(geometry.PORT_OFFSET, [geometry.MATED_X, *offset])
        rotation = Rotation.from_euler("x", roll_deg, degrees=True) * keyed
        plug = solids(
            {"collision": geometry.plug_parts()},
            transform(position, rotation.as_quat()),
        )
        return any(overlap(a, b, margin=0.0) for a in plug for b in switch)

    assert not collides([0, 0])
    assert not collides([0.0002, 0])
    assert not collides([0, 0.0002])
    assert collides([0.0006, 0])
    assert collides([0, -0.0006])
    assert collides([0, 0], roll_deg=180)
    # Half a pitch away is between two ports: solid wall.
    assert collides([0, geometry.SWITCH_JACK["port_pitch_m"] / 2])


@pytest.mark.parametrize("level,seed", [(1, 0), (1, 1), (2, 0), (3, 0)])
def test_opposite_arm_cannot_reach_source_or_target_even_without_joint_limits(
    level, seed
):
    from tests.geometry import reach

    scene = generate_scene("T3", level, seed, variant=0)
    roles = scene.config["randomization"]
    donor = roles.get("donor_side", "left")
    receiver = roles.get("receiver_side", "right")
    tcp = scene.config["control"]["tcp_offset_m"]
    arms = {r["id"]: reach(r, tcp) for r in scene.robots}
    source_id = {1: "bottle", 2: "plug", 3: "ball"}[level]
    source = next(b for b in scene.bodies if b["id"] == source_id)
    asset = scene.assets[source["asset_id"]]
    radius_xy = (
        max(asset["size"][:2]) / 2
        if level in [1, 3]
        else np.linalg.norm(np.array(asset["size"][:2]) / 2)
    )
    if level == 2:
        socket_asset = scene.assets[
            next(b for b in scene.bodies if b["id"] == "socket")["asset_id"]
        ]
        radius_xy = max(
            radius_xy, np.linalg.norm(np.array(socket_asset["size"][:2]) / 2)
        )
    checks = [(receiver, source["position"], 0)]
    if level == 2:
        socket = next(b for b in scene.bodies if b["id"] == "socket")
        target = socket["position"]
    else:
        target = scene.goal["targets"][0]["position"]
    checks.append((donor, target, scene.config["tolerance"]["position_m"]))
    for side, point, tolerance in checks:
        shoulder, limit = arms[side]
        distance_xy = np.linalg.norm(np.array(point[:2]) - shoulder)
        assert distance_xy - radius_xy - tolerance > limit


def test_ball_table_bounce_cannot_count_as_original_free_flight():
    evidence = HandoffEvidence(generate_scene("T3", 3, variant=0))
    state = {
        "bodies": {
            "ball": {"position": [0.3, 0, 0.12], "linear_velocity": [0, -0.4, 0]}
        },
        "contacts": [],
    }
    env = SimpleNamespace(snapshot=lambda: state)
    state["contacts"] = [contact("ball", f"left/link{i}") for i in [7, 8]]
    evidence.before_substep(env, 0)
    state["contacts"] = []
    evidence.before_substep(env, 0.01)
    state["contacts"] = [contact("ball", "table")]
    evidence.before_substep(env, 0.1)
    state["contacts"] = []
    evidence.before_substep(env, 0.2)
    state["contacts"] = [contact("ball", f"right/link{i}") for i in [7, 8]]
    evidence.before_substep(env, 0.5)
    assert evidence.snapshot()["ball_ground_failure"]
    assert not evidence.snapshot()["ball_caught"]


def test_catcher_palm_contact_is_not_a_ground_failure():
    evidence = HandoffEvidence(generate_scene("T3", 3, variant=0))
    state = {
        "bodies": {
            "ball": {"position": [0.3, 0, 0.12], "linear_velocity": [0, -0.8, 0]}
        },
        "contacts": [],
    }
    env = SimpleNamespace(snapshot=lambda: state)
    state["contacts"] = [contact("ball", f"left/link{i}") for i in [7, 8]]
    evidence.before_substep(env, 0)
    state["contacts"] = []
    evidence.before_substep(env, 0.01)
    assert evidence.snapshot()["ball_released"]
    # The ball stops against the right palm first, then both fingers close.
    state["contacts"] = [contact("ball", "right/link6")]
    evidence.before_substep(env, 0.22)
    assert not evidence.snapshot()["ball_ground_failure"]
    assert not evidence.snapshot()["ball_caught"]
    state["contacts"] = [contact("ball", f"right/link{i}") for i in [6, 7, 8]]
    evidence.before_substep(env, 0.26)
    assert evidence.snapshot()["ball_caught"]
    assert evidence.snapshot()["flight_time_s"] == pytest.approx(0.25)
    # Touching the table after the catch still fails the level.
    state["contacts"].append(contact("ball", "table"))
    evidence.before_substep(env, 0.30)
    assert evidence.snapshot()["ball_ground_failure"]
    assert not evidence.snapshot()["ball_caught"]
