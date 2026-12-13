"""Public random initialization preserves source materials and assemblies."""

import copy
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.core.lens import project
from sim_exam.tasks import config, level_config
from sim_exam.tasks.common.real_replay import build, recording
from sim_exam.tasks.r8 import CONFIG
from tests.scene_cache import generate_scene

TASKS = [f"R{number}" for number in range(1, 10)]


def test_source_native_joint_limit_materials_survive_scene_generation():
    for task in TASKS:
        scene = generate_scene(task, 1, 0)
        for robot in scene.robots:
            source = recording(task)["robots"][robot["id"]]["joint_dynamics"]
            assert robot["joint_dynamics"] == source
            assert set(source) == {f"joint{number}" for number in range(1, 9)}
            for dynamics in source.values():
                for key, count in (("limit_solref", 2), ("limit_solimp", 5)):
                    values = np.asarray(dynamics[key])
                    assert values.shape == (count,)
                    assert np.isfinite(values).all()


@pytest.mark.parametrize("seed", [0, 3, 17])
def test_hanoi_initial_tower_retains_all_source_relative_poses(seed):
    scene = generate_scene("R8", seed=seed)
    source = {item["id"]: item for item in recording("R8")["objects"]}
    bodies = {body["id"]: body for body in scene.bodies}
    group = scene.config["randomization"]["initialization_groups"]
    assert group == [{"anchor": "peg1", "members": ["blue", "red", "black"]}]
    initial = {c["body"]: c for c in scene.config["randomization"]["initial_objects"]}
    source_frame = Rotation.from_quat(source["peg1"]["quaternion"])
    placed_frame = Rotation.from_quat(bodies["peg1"]["quaternion"])
    relative_heights = []
    for name in ("blue", "red", "black"):
        expected = source_frame.inv().apply(
            np.subtract(source[name]["position"], source["peg1"]["position"])
        )
        actual = placed_frame.inv().apply(
            np.subtract(bodies[name]["position"], bodies["peg1"]["position"])
        )
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
        expected_rotation = source_frame.inv() * Rotation.from_quat(
            source[name]["quaternion"]
        )
        actual_rotation = placed_frame.inv() * Rotation.from_quat(
            bodies[name]["quaternion"]
        )
        assert (expected_rotation.inv() * actual_rotation).magnitude() < 1e-10
        assert initial[name]["group_anchor"] == "peg1"
        assert initial[name]["yaw_rad"] == initial["peg1"]["yaw_rad"]
        assert bodies[name]["linear_velocity"] == [0.0, 0.0, 0.0]
        assert bodies[name]["angular_velocity"] == [0.0, 0.0, 0.0]
        relative_heights.append(actual[2])
    assert relative_heights == sorted(relative_heights)
    assert all("group_anchor" not in initial[peg] for peg in ("peg2", "peg3"))
    assert len({initial[peg]["yaw_rad"] for peg in ("peg1", "peg2", "peg3")}) == 3


def test_hanoi_pegs_stand_left_to_right_in_the_top_camera():
    for seed in [0, 3, 17, 41]:
        scene = generate_scene("R8", seed=seed)
        settings = config.level_layout(CONFIG, 1)["initialization"]["row"]
        row = scene.config["randomization"]["initialization_row"]
        assert row["order"] == settings["order"] == ["peg1", "peg2", "peg3"]
        assert scene.goal["hanoi"]["source_peg"] == row["order"][0]
        assert scene.goal["hanoi"]["target_peg"] == row["order"][-1]
        centre = np.asarray(settings["centre_xy_m"])
        assert np.all(centre[0] <= row["centre_xy_m"])
        assert np.all(row["centre_xy_m"] <= centre[1])
        assert all(
            settings["gap_m"][0] <= gap <= settings["gap_m"][1] for gap in row["gaps_m"]
        )
        low, high = np.deg2rad(settings["heading_deg"])
        assert low <= row["heading_rad"] <= high
        bodies = {body["id"]: body for body in scene.bodies}
        camera = next(c for c in scene.cameras if c["id"] == "top")
        world_to_camera = np.linalg.inv(camera["camera_to_world"])
        columns = []
        for peg in row["order"]:
            body = bodies[peg]
            corners = np.asarray(
                list(product(*np.asarray(scene.assets[body["asset_id"]]["bounds"]).T))
            )
            points = Rotation.from_quat(body["quaternion"]).apply(corners)
            points += body["position"]
            pixels = project(
                camera, points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
            )
            columns.append((pixels[:, 0].min(), pixels[:, 0].max()))
        # Left, middle and right never overlap along the image's x axis.
        assert all(
            left[1] + settings["image_gap_px"] <= right[0]
            for left, right in zip(columns, columns[1:])
        )
        anchors = np.asarray([bodies[peg]["position"][:2] for peg in row["order"]])
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(anchors, axis=0), axis=1), row["gaps_m"], atol=1e-9
        )
        np.testing.assert_allclose(
            (anchors[0] + anchors[-1]) / 2, row["centre_xy_m"], atol=1e-9
        )


def test_empty_initialization_groups_preserve_the_ungrouped_scene():
    for task in [task for task in TASKS if task != "R8"]:
        definition = config.load(
            Path(__file__).parents[2] / "sim_exam/tasks" / task.lower() / "__init__.py"
        )
        layout = config.level_layout(definition, 1)
        plain = build(task, layout, level_config(task, 1), 7, "test")
        grouped = copy.deepcopy(layout)
        grouped["initialization"]["groups"] = []
        empty = build(task, grouped, level_config(task, 1), 7, "test")
        assert plain.to_dict() == empty.to_dict()


def test_group_member_orientation_cannot_override_the_source_assembly():
    layout = config.level_layout(CONFIG, 1)
    layout["initialization"]["resting_rpy_deg"] = {"blue": [0, 0, 0]}
    with pytest.raises(ValueError, match="group members preserve their source"):
        build("R8", layout, level_config("R8", 1), 0, "test")


def test_group_layout_exhaustion_is_bounded_without_an_independent_fallback():
    layout = config.level_layout(CONFIG, 1)
    layout["initialization"].update(workspace_xy_m=[[0, 0], [0.001, 0.001]], attempts=2)
    with pytest.raises(ValueError, match="no valid initial layout after 2 attempts"):
        build("R8", layout, level_config("R8", 1), 0, "test")


@pytest.mark.parametrize("seed", [0, 3, 69])
def test_stacked_cups_are_named_by_their_place_in_the_top_image(seed):
    scene = generate_scene("R4", seed=seed)
    camera = next(c for c in scene.cameras if c["id"] == "top")
    world_to_camera = np.linalg.inv(camera["camera_to_world"])
    column = {}
    for body in scene.bodies:
        if body["id"].startswith("cup_"):
            optical = (
                world_to_camera[:3, :3] @ body["position"] + world_to_camera[:3, 3]
            )
            column[body["id"]] = project(camera, optical)[0, 0]
    left, middle, right = sorted(column, key=column.get)
    side = {left: "left", middle: "middle", right: "right"}
    assert (
        f"put the {side['cup_right']} cup into the {side['cup_center']} cup, "
        f"then the {side['cup_left']} cup into the {side['cup_right']} one on top"
    ) in scene.goal["instruction"]


def test_side_placeholders_name_two_or_three_placed_bodies():
    from sim_exam.tasks.r4 import CONFIG

    layout = config.level_layout(CONFIG, 1)
    layout["instruction"] = "Put the {side[cup_right]} cup on the {side[basket]} one."
    with pytest.raises(ValueError, match="invalid side placeholders"):
        build("R4", layout, level_config("R4", 1), 0, "test")
