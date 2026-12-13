"""T3 handoff layouts vary each object while preserving the two-arm task."""

from itertools import product

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.tasks import config
from sim_exam.tasks.t3 import CONFIG
from tests.geometry import reach
from tests.scene_cache import generate_scene


def test_bottle_and_coaster_have_independent_wide_depth_and_side_variation():
    positions = {side: [] for side in ("left", "right")}
    offsets = []
    for seed in range(64):
        scene = generate_scene("T3", 1, seed, variant=seed % 2)
        roles = scene.config["randomization"]
        bodies = {body["id"]: body for body in scene.bodies}
        bottle = np.asarray(bodies["bottle"]["position"][:2])
        coaster = np.asarray(bodies["coaster"]["position"][:2])
        positions[roles["donor_side"]].append(bottle)
        offsets.append(coaster[0] - bottle[0])
        np.testing.assert_array_equal(scene.goal["targets"][0]["position"][:2], coaster)
        # Opposite outer bands, kept inside the top camera image.
        assert np.linalg.norm(coaster - bottle) > 0.85
        donor, receiver = roles["donor_side"], roles["receiver_side"]
        assert scene.goal["instruction"].startswith(
            f"Pick up the water bottle with your {donor} hand, pass it in "
            f"mid-air to your {receiver} hand"
        )
        assert f"coaster on your {receiver}." in scene.goal["instruction"]
        # The goal heading is named toward the receiving side of straight back.
        offset = 30 if seed % 2 == 0 else 60
        assert (
            f"point {offset} degrees to your {receiver} of straight toward you"
            in scene.goal["instruction"]
        )
    # The relative depth must change by much more than the old 70 mm jitter
    # span; moving both objects together cannot satisfy this regression. The
    # bands are narrow because they must stay both beyond the opposite arm and
    # inside the top camera image (test below).
    assert np.ptp(offsets) > 0.15
    for side, points in positions.items():
        points = np.asarray(points)
        assert np.ptp(points[:, 0]) > (0.10 if side == "left" else 0.06)
        assert np.ptp(points[:, 1]) > (0.04 if side == "left" else 0.02)


@pytest.mark.parametrize(
    "level,body,side",
    [
        (1, body, side)
        for body, side in product(("bottle", "coaster"), ("left", "right"))
    ]
    + [
        (2, body, side) for body, side in product(("plug", "switch"), ("left", "right"))
    ],
)
def test_every_outer_workspace_corner_excludes_the_opposite_arm(level, body, side):
    scene = generate_scene("T3", level, variant=0)
    layout = config.level_layout(CONFIG, level)
    opposite = "right" if side == "left" else "left"
    shoulder, limit = reach(
        next(robot for robot in scene.robots if robot["id"] == opposite),
        scene.config["control"]["tcp_offset_m"],
    )
    if level == 1:
        source = next(b for b in scene.bodies if b["id"] == "bottle")
        radius = max(scene.assets[source["asset_id"]]["size"][:2]) / 2
    else:
        radius = max(
            np.linalg.norm(np.asarray(scene.assets[b["asset_id"]]["size"][:2]) / 2)
            for b in scene.bodies
            if b["id"] in {"plug", "socket"}
        )
    tolerance = (
        scene.config["tolerance"]["position_m"] if body in {"coaster", "switch"} else 0
    )
    bounds = layout["position_ranges_m"][f"{body}_xy_m"][side]
    for point in product(*bounds):
        distance = np.linalg.norm(np.asarray(point) - shoulder)
        assert distance - radius - tolerance > limit


def _top_image_margin(scene, body, xy, yaws):
    """Smallest distance (px) of ``body``'s box at ``xy`` to the top image edge."""
    camera = next(c for c in scene.cameras if c["id"] == "top")
    world_to_camera = np.linalg.inv(camera["camera_to_world"])
    k = camera["intrinsics"]
    half = np.asarray(scene.assets[body["asset_id"]]["size"]) / 2
    box = np.array(list(product(*[(-h, h) for h in half])))
    margin = np.inf
    for yaw in yaws:
        rotation = Rotation.from_euler("z", yaw) * Rotation.from_quat(
            body["quaternion"]
        )
        points = rotation.apply(box) + [*xy, body["position"][2]]
        local = (world_to_camera @ np.c_[points, np.ones(len(points))].T).T
        u = k["fx"] * local[:, 0] / local[:, 2] + k["cx"]
        v = k["fy"] * local[:, 1] / local[:, 2] + k["cy"]
        margin = min(
            margin,
            u.min(),
            camera["width"] - u.max(),
            v.min(),
            camera["height"] - v.max(),
        )
    return margin


@pytest.mark.parametrize(
    "level,body,side",
    [
        (1, body, side)
        for body, side in product(("bottle", "coaster"), ("left", "right"))
    ]
    + [
        (2, body, side) for body, side in product(("plug", "switch"), ("left", "right"))
    ],
)
def test_every_outer_workspace_corner_is_inside_the_top_camera(level, body, side):
    scene = generate_scene("T3", level, variant=0)
    layout = config.level_layout(CONFIG, level)
    placed = next(
        b for b in scene.bodies if b["id"] == {"switch": "socket"}.get(body, body)
    )
    bounds = layout["position_ranges_m"][f"{body}_xy_m"][side]
    yaws = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    for point in product(*bounds):
        assert _top_image_margin(scene, placed, point, yaws) >= 20


def test_table_mounted_switch_is_inside_the_top_camera():
    layout = config.level_layout(CONFIG, 2)
    jitter = layout["position_jitter_m"]
    for donor in ("left", "right"):
        scene = next(
            s
            for s in (generate_scene("T3", 2, seed, variant=0) for seed in range(8))
            if s.config["randomization"]["donor_side"] == donor
        )
        fixed = next(b for b in scene.bodies if b["id"] == "fixed_switch")
        x, y = layout["fixed_switch_xy_m"]
        y *= 1 if donor == "left" else -1
        for dx, dy in product((-jitter, jitter), repeat=2):
            assert _top_image_margin(scene, fixed, (x + dx, y + dy), [0.0]) >= 20


@pytest.mark.parametrize("seed", [0, 1])
def test_handoff_layout_and_mirrored_goal_are_reproducible(seed):
    from scipy.spatial.transform import Rotation

    scene = generate_scene("T3", 1, seed, variant=1)
    assert scene.to_dict() == generate_scene("T3", 1, seed, variant=1).to_dict()
    sign = 1 if scene.config["randomization"]["receiver_side"] == "right" else -1
    heading = Rotation.from_quat(scene.goal["targets"][0]["quaternion"]).apply(
        [1, 0, 0]
    )
    assert heading[0] < 0
    assert sign * heading[1] < 0
