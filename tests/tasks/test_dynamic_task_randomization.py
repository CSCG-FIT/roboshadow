"""Seeded motions, visible orders and linked object initial states remain valid."""

import copy
from collections import Counter

import numpy as np
import pytest

from sim_exam.core.scene import Scene, canonical_hash
from sim_exam.tasks import config, generate_scene
from sim_exam.tasks.d2 import CONFIG as D2_CONFIG
from sim_exam.tasks.d2.trajectory import CarrierPath
from sim_exam.tasks.d4.cards import order_image
from sim_exam.tasks.m2 import CONFIG as M2_CONFIG
from sim_exam.tasks.m2 import shuffle_plan
from sim_exam.tasks.m2.shuffle_paths import SETTINGS


def _e1(scene):
    settings = next(m for m in scene.mechanisms if m["id"] == "carrier_pd")
    path = CarrierPath(scene.level, -999, parameters=settings["path"])
    bodies = {body["id"]: body for body in scene.bodies}
    for name in ("carrier", "toy"):
        np.testing.assert_allclose(bodies[name]["position"][:2], path.position(0))
    low, high = path.envelope()
    layout = config.level_layout(D2_CONFIG, scene.level)
    bounds = np.asarray(layout["path_bounds_xy_m"]).T
    assert np.all(low >= bounds[0]) and np.all(high <= bounds[1])
    # The whole coaster stays outside the cart's swept footprint, fixed (L3)
    # or sampled (L1/L2).
    cart = scene.assets[bodies["carrier"]["asset_id"]]["size"][:2]
    pad = scene.assets[bodies["landing"]["asset_id"]]["size"][:2]
    reach = (
        np.abs(path.rotation) @ (np.asarray(cart) / 2)
        + np.asarray(pad) / 2
        + layout["pad_path_clearance_m"]
    )
    xy = np.asarray(bodies["landing"]["position"][:2])
    assert np.any((xy < low - reach) | (xy > high + reach))
    restored = Scene.from_dict(scene.to_dict())
    replay = CarrierPath(
        scene.level, 123456, parameters=restored.mechanisms[-1]["path"]
    )
    for time in np.linspace(0, 45, 19):
        np.testing.assert_array_equal(path.position(time), replay.position(time))


def _e3(scene):
    layout = scene.config["randomization"]
    foods = layout["bowl_foods"]
    assert Counter(foods) == dict.fromkeys(("salmon", "tuna", "bun", "fruit"), 2)
    assert layout["orders"][0] != layout["orders"][1]
    stock = Counter(foods[: 7 if scene.level == 3 else 8])
    bodies = {body["id"]: body for body in scene.bodies}
    goal = scene.goal
    requested = Counter(goal["order_classes"])
    if scene.level == 3:
        assert not set(goal["order_classes"]) & set(goal["replacement_classes"])
        requested.update(goal["replacement_classes"])
        rear = scene.assets[bodies["replacement_order_card"]["asset_id"]]
        assert rear["texture"]["image"] == order_image(
            goal["replacement_classes"], replacement=True
        )
    assert not requested - stock
    face = scene.assets[bodies["order_card"]["asset_id"]]
    assert face["texture"]["image"] == order_image(goal["order_classes"])
    mechanism = next(m for m in scene.mechanisms if m["id"] == "rotating_dining")
    times, speeds = mechanism["speed_times_s"], mechanism["speed_rpms"]
    assert times[0] == 0 and len(times) == len(speeds)
    assert np.all(np.diff(times) > 0)
    if scene.level == 3:
        assert np.all((np.abs(speeds) >= 2) & (np.abs(speeds) <= 6))


def _e4(scene):
    stages, end_time, final = shuffle_plan(scene)
    bowl_xy = next(b["position"][:2] for b in scene.bodies if b["id"] == "bowl")
    count = len(scene.metadata["initial_slots"])
    speed_limit = scene.metadata["speed_m_s"]
    for start, end, before, after, pairs, (points, times) in stages:
        np.testing.assert_array_equal(points[0], before)
        np.testing.assert_array_equal(points[-1], after)
        assert end - start == pytest.approx(times[-1])
        assert np.all(np.diff(times) > 0)
        speeds = (
            np.linalg.norm(np.diff(points, axis=0), axis=2) / np.diff(times)[:, None]
        )
        assert speeds.max() <= speed_limit + 1e-8
        for a in range(count):
            for b in range(a + 1, count + 1):
                difference = points[:, a] - (points[:, b] if b < count else bowl_xy)
                delta = np.diff(difference, axis=0)
                alpha = np.clip(
                    -np.sum(difference[:-1] * delta, axis=1)
                    / np.maximum(np.sum(delta**2, axis=1), 1e-20),
                    0,
                    1,
                )
                nearest = np.linalg.norm(
                    difference[:-1] + alpha[:, None] * delta, axis=1
                )
                clearance = SETTINGS[
                    "cup_clearance_m" if b < count else "bowl_clearance_m"
                ]
                assert nearest.min() >= clearance - 1e-6
        if len(pairs) == 2:
            moving = [cup for pair in pairs for cup in pair]
            assert np.any(np.all(speeds[:, moving] > 0.001, axis=1))
    budget = config.level_layout(M2_CONFIG, scene.level)["timeout_after_shuffle_s"]
    assert scene.config["limits"]["timeout_s"] == pytest.approx(end_time + budget)
    restored = Scene.from_dict(scene.to_dict())
    restored.metadata.clear()
    restored.config["randomization"].clear()
    other, finish, last = shuffle_plan(restored)
    assert finish == end_time
    np.testing.assert_array_equal(last, final)
    for original, replay in zip(stages, other, strict=True):
        np.testing.assert_array_equal(original[-1][0], replay[-1][0])


def _position_task(scene):
    module = __import__(f"sim_exam.tasks.{scene.task.lower()}", fromlist=["CONFIG"])
    layout = config.level_layout(module.CONFIG, scene.level)
    if scene.task == "T3" and scene.level < 3:
        roles = scene.config["randomization"]
        for key, side in (
            ("bottle_xy_m" if scene.level == 1 else "plug_xy_m", roles["donor_side"]),
            (
                "coaster_xy_m" if scene.level == 1 else "switch_xy_m",
                roles["receiver_side"],
            ),
        ):
            bounds = np.asarray(layout["position_ranges_m"][key][side])
            position = np.asarray(roles["positions"][key])
            assert np.all(position >= bounds[:, 0])
            assert np.all(position <= bounds[:, 1])
    jitter = layout["position_jitter_m"]
    if "side_choices" in layout and scene.task == "T2":
        randomization = scene.config["randomization"]
        mirrored = (randomization["tag_side"] == "right") != (
            layout["teabag_stand_xy_m"][1] < 0
        )
        if mirrored:
            for key in scene.config["randomization"]["positions"]:
                positions = np.asarray(layout[key]).copy()
                positions[..., 1] *= -1
                layout[key] = positions
    for key, value in scene.config["randomization"]["positions"].items():
        if scene.task == "T3" and scene.level == 2 and key == "fixed_switch_xy_m":
            layout[key][1] *= 1 if roles["donor_side"] == "left" else -1
        if not (scene.task == "T3" and key in layout.get("position_ranges_m", {})):
            assert np.all(np.abs(np.asarray(value) - layout[key]) <= jitter + 1e-12)
    bodies = {body["id"]: body for body in scene.bodies}
    if scene.task == "T2":
        stand, tag = bodies["teabag_box"], bodies["teabag"]
        np.testing.assert_allclose(stand["position"][:2], tag["position"][:2])
        soft = next(m for m in scene.mechanisms if m["id"] == "soft_teabag")
        np.testing.assert_allclose(
            np.asarray(soft["bag_origin_m"])[:2] + [0.012, 0.004], tag["position"][:2]
        )
        for goal in scene.goals:
            saucer = bodies[f"saucer_{goal['id'][-1]}"]
            np.testing.assert_allclose(
                goal["targets"][-1]["position"][:2], saucer["position"][:2]
            )
    elif scene.level == 2:
        from sim_exam.tasks.t3.cable_geometry import rest_sections

        soft = next(m for m in scene.mechanisms if m["id"] == "soft_cable")
        np.testing.assert_allclose(
            soft["rest_sections"],
            rest_sections(
                bodies["plug"],
                scene.metadata["cable_rest_z"],
                soft,
                bodies["cable_end_plug"],
            ),
        )
    elif scene.level == 3:
        np.testing.assert_allclose(
            bodies["ball"]["position"][:2], bodies["source_bowl"]["position"][:2]
        )
    if scene.task == "T2" and scene.level >= 2:
        assert bodies["tea_cabinet"]["position"][:2] == layout["cabinet_xy_m"]


@pytest.mark.parametrize("task", ["D2", "D4", "M2", "T2", "T3"])
@pytest.mark.parametrize("level", [1, 2, 3])
def test_seed_grid_is_valid_and_varies(task, level):
    signatures = set()
    validate = {
        "D2": _e1,
        "D4": _e3,
        "M2": _e4,
        "T2": _position_task,
        "T3": _position_task,
    }[task]
    # D2 and M2 have one goal (goal_mode: scene_objective).
    variants = 1 if task in ("D2", "M2") else 2
    # M2 plans its shuffle paths, seconds per scene.
    seeds = 2 if task == "M2" else 8
    for seed in range(seeds):
        for split in ("train", "test"):
            for variant in range(variants):
                scene = generate_scene(task, level, seed, split=split, variant=variant)
                validate(scene)
                if split == "test" and variant == 0:
                    signatures.add(canonical_hash(scene.config["randomization"]))
    assert len(signatures) == seeds


@pytest.mark.parametrize(
    "task,identity",
    [("D2", "carrier_pd"), ("D4", "rotating_dining"), ("M2", "cup_shuffle")],
)
def test_recorded_motion_affects_physical_hash(task, identity):
    scene = generate_scene(task, 3, 0, variant=0)
    changed = copy.deepcopy(scene)
    motion = next(m for m in changed.mechanisms if m["id"] == identity)
    if task == "D2":
        motion["path"]["points"][1][0] += 0.001
    elif task == "D4":
        motion["speed_rpms"][1] += 0.1
    else:
        motion["stages"][0]["points"][1][0][0] += 0.001
    assert changed.scene_hash != scene.scene_hash


def test_m2_path_seed_changes_shape_with_identical_exchange():
    from sim_exam.tasks.m2.shuffle_paths import safe_exchange

    slots = ((0.30, -0.11), (0.30, 0.0), (0.30, 0.11))
    first, _ = safe_exchange(slots, ((0, 1),), 1)
    second, _ = safe_exchange(slots, ((0, 1),), 3)
    np.testing.assert_array_equal(first[[0, -1]], second[[0, -1]])
    assert np.max(np.abs(first - second)) > 0.002
