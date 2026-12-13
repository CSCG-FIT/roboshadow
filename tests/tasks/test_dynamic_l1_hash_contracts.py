"""L1 scoring and physical initial conditions use hashed scene data."""

import copy
from types import SimpleNamespace

import newton
import numpy as np
import pytest

from sim_exam.core.scene import canonical_hash
from sim_exam.core.state import initial_state
from sim_exam.tasks import d2, d4, generate_scene, m2
from sim_exam.tasks.d2.mechanism import Carrier
from sim_exam.tasks.d4.mechanism import Dining
from sim_exam.tasks.t2.soft_teabag import SoftTeabag


def signature(scene):
    return scene.scene_hash, scene.config_hash, canonical_hash(scene.goal)


def test_d2_l1_route_support_and_quality_ignore_metadata():
    scene = generate_scene("D2", 1, 0, split="test", variant=0)
    original = signature(scene)
    carrier = Carrier(scene)
    times = [0.0, 0.3, 2.7, 12.0]
    expected = np.asarray([carrier.path(t) for t in times])
    measured = {"mechanisms": {"carrier_pd": {"first_relative_speed_m_s": 0.012}}}
    evaluator = SimpleNamespace(scene=scene)
    quality = d2.quality(evaluator, measured)

    scene.metadata.update(speed_m_s=500.0, force_limit_n=0.0)
    scene.metadata.pop("path_phase")
    scene.metadata["carrier_support"]["rolling_resistance_n"] = 900.0
    assert signature(scene) == original
    after = Carrier(scene)
    np.testing.assert_array_equal([after.path(t) for t in times], expected)
    assert after.support == carrier.support
    assert d2.quality(evaluator, measured) == quality
    # Runtime copies cannot silently rewrite the hashed initial specification.
    after.support["rolling_resistance_n"] = 3.0
    assert signature(scene) == original
    specification = next(m for m in scene.mechanisms if m["id"] == "carrier_pd")
    specification["support"]["rolling_resistance_n"] += 0.01
    assert scene.scene_hash != original[0]
    specification["path"]["speed"] *= 2
    assert d2.quality(evaluator, measured) != quality


def test_d4_l1_food_classification_uses_hashed_inventory():
    scene = generate_scene("D4", 1, 0, split="test", variant=0)
    original = signature(scene)
    food = scene.config["randomization"]["bowl_foods"][0]
    other = next(f for f in scene.config["randomization"]["bowl_foods"] if f != food)
    state = copy.deepcopy(initial_state(scene))
    tray = np.asarray(state["bodies"]["tray"]["position"])
    state["bodies"]["bowl_0"]["position"] = (tray + [0, 0, 0.023]).tolist()
    state["bodies"]["food_0"]["position"] = (tray + [0, 0, 0.04]).tolist()
    evaluator = SimpleNamespace(scene=scene, stable=lambda *args, **kwargs: True)
    assert d4.food_class_on_tray(evaluator, state, food)
    assert not d4.food_class_on_tray(evaluator, state, other)
    scene.metadata["food_labels"][:] = [other] * 8
    assert signature(scene) == original
    assert d4.food_class_on_tray(evaluator, state, food)
    assert not d4.food_class_on_tray(evaluator, state, other)
    scene.config["randomization"]["bowl_foods"][0] = other
    assert scene.config_hash != original[1]
    assert not d4.food_class_on_tray(evaluator, state, food)
    assert d4.food_class_on_tray(evaluator, state, other)


def test_d4_l1_rotation_uses_hashed_rpm_without_mutating_specification(monkeypatch):
    scene = generate_scene("D4", 1, 0, split="test", variant=0)
    original = signature(scene)
    initial = copy.deepcopy(initial_state(scene))
    initial["mechanisms"] = {"rotating_dining": {"angle_rad": 0.0}}
    latest = {**initial, "time": 2.0}
    evaluator = SimpleNamespace(scene=scene, history=[initial, latest])
    # At L1 the eighth bowl starts on its ring slot, so the same slot predicate
    # can verify the physical phase without constructing an L3 episode.
    assert d4.served_to_slot(evaluator, latest)
    scene.metadata["rpm"] = 1000
    scene.metadata["initial_phase"] = -999
    assert d4.served_to_slot(evaluator, latest)
    mechanism = Dining(scene)
    mechanism.q_start = mechanism.qd_start = mechanism.count = 0
    mechanism.marker_joint = None
    state = SimpleNamespace(body_q=None, body_qd=None, joint_q=None, joint_qd=None)
    env = SimpleNamespace(
        runtime=SimpleNamespace(state=state),
        model=SimpleNamespace(device="cpu"),
        body_ids={"turntable": 0},
        dt=0.001,
    )
    monkeypatch.setattr("sim_exam.tasks.d4.mechanism.wp.launch", lambda *a, **k: None)
    mechanism.before_substep(env, 0.0)
    signed_rpm = next(m for m in scene.mechanisms if m["id"] == "rotating_dining")[
        "rpm"
    ]
    assert mechanism.omega == pytest.approx(signed_rpm * 2 * np.pi / 60)
    assert mechanism.angle == pytest.approx(mechanism.omega * env.dt)
    assert signature(scene) == original
    mechanism.settings["rpm"] = 4
    assert signature(scene) == original
    mechanism.before_substep(env, 0.001)
    assert mechanism.omega == pytest.approx(4 * np.pi / 30)
    next(m for m in scene.mechanisms if m["id"] == "rotating_dining")["rpm"] = 4
    assert scene.scene_hash != original[0]


def test_m2_l1_first_lift_uses_hashed_hidden_cup():
    scene = generate_scene("M2", 1, 0, split="test", variant=0)
    original = signature(scene)
    specification = next(m for m in scene.mechanisms if m["id"] == "cup_shuffle")
    hidden = specification["hidden_cup"]
    state = {"mechanisms": {"cup_shuffle": {"first_lift": hidden}}}
    evaluator = SimpleNamespace(scene=scene)
    assert m2.first_lift(evaluator, state)
    scene.metadata["hidden_cup"] = (hidden + 1) % 3
    assert signature(scene) == original
    assert m2.first_lift(evaluator, state)
    specification["hidden_cup"] = (hidden + 1) % 3
    assert scene.scene_hash != original[0]
    assert not m2.first_lift(evaluator, state)


def test_t2_l1_soft_initial_state_ignores_annotations_and_keeps_specification_fixed():
    scene = generate_scene("T2", 1, 0, split="test", variant=0)
    original = signature(scene)
    baseline = SoftTeabag(scene)
    baseline.build(newton.ModelBuilder(), scene, {"teabag": 0})
    scene.metadata["soft_teabag"]["bag_origin_m"][0] += 1
    scene.metadata["soft_teabag"]["rope_rest_positions"][0][0] += 1
    assert signature(scene) == original
    mechanism = SoftTeabag(scene)
    builder = newton.ModelBuilder()
    mechanism.build(builder, scene, {"teabag": 0})
    np.testing.assert_array_equal(mechanism.rest, baseline.rest)
    np.testing.assert_array_equal(mechanism.rope_rest, baseline.rope_rest)

    tag = next(body for body in scene.bodies if body["id"] == "teabag")
    mechanism.bag_mass_kg = mechanism.rope_mass_kg = 0.0
    mechanism.triangles, mechanism.tetrahedra = [], []
    runtime = SimpleNamespace(
        get_particle_state=lambda: SimpleNamespace(
            position=np.array([builder.particle_q])
        ),
        get_body_state=lambda: SimpleNamespace(
            position=np.array([[tag["position"]]]),
            orientation=np.array([[tag["quaternion"]]]),
        ),
        contacts=SimpleNamespace(soft_contact_count=SimpleNamespace(numpy=lambda: [0])),
    )
    mechanism.after_step(SimpleNamespace(runtime=runtime), 0.0)
    assert "rest_positions" in scene.metadata["soft_teabag"]
    assert signature(scene) == original
    mechanism.initial["bag_origin_m"][0] += 0.5
    assert signature(scene) == original
    specification = next(m for m in scene.mechanisms if m["id"] == "soft_teabag")
    specification["bag_origin_m"][0] += 0.01
    assert scene.scene_hash != original[0]
