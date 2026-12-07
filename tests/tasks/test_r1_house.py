"""R1: the house3 recording imported straight from its RBX (import-r1-house3.py)."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from scripts.assets.apply_finger_pads import remap_finger_contacts
from sim_exam.core.assets import geometry_mesh
from sim_exam.paths import asset_path
from sim_exam.tasks.common.real_replay import recorded_scene, recording, teleop
from tests.scene_cache import generate_scene

ROOT = Path(__file__).parents[2]
RECIPE = json.loads((ROOT / "scripts/assets/r1-house3.json").read_text())
BLOCKS = list(RECIPE["blocks"])


def test_commands_are_the_teleop_action_linear_between_frames_with_feedforward():
    data = teleop("R1")
    time, action = data["source_frame_time_s"], data["source_action"]
    grid, positions = data["command_time_s"], data["source_position_commands"]
    np.testing.assert_allclose(grid, np.arange(len(grid)) / 1000, atol=1e-12)
    assert grid[-1] <= time[-1] < grid[-1] + 1e-3
    for column in range(14):
        np.testing.assert_allclose(
            positions[:, column], np.interp(grid, time, action[:, column]), atol=1e-9
        )
    segment = data["source_control_indices"]
    slope = (action[segment + 1] - action[segment]) / (
        time[segment + 1] - time[segment]
    )[:, None]
    arms = [7 * i + j for i in range(2) for j in range(6)]
    np.testing.assert_allclose(data["source_arm_velocity_targets"], slope[:, arms])
    np.testing.assert_allclose(
        data["commands"][:, arms],
        positions[:, arms] + data["velocity_to_position_scale_s"] * slope[:, arms],
        atol=1e-12,
    )
    np.testing.assert_array_equal(data["commands"][:, [6, 13]], positions[:, [6, 13]])
    assert str(data["action_mode"]) == "joint_sample"
    assert recording("R1")["command_count"] == len(grid)


def test_robots_start_in_the_first_recorded_frame_and_are_the_r2_r9_robot():
    source, template = recording("R1"), recording("R2")
    state = teleop("R1")["source_state"][0]
    for index, side in enumerate(("left", "right")):
        joints = source["robots"][side]["initial_joint_positions"]
        np.testing.assert_array_equal(joints[:6], state[7 * index : 7 * index + 6])
        assert joints[6] - joints[7] == pytest.approx(state[7 * index + 6])
        assert source["initial_openings_m"][index] == state[7 * index + 6]
        ours = json.loads(
            json.dumps(source["robots"][side]).replace("tasks/r1/", "tasks/r2/")
        )
        theirs = template["robots"][side]
        for field in (
            "joint_limits",
            "joint_dynamics",
            "joint_actuation",
            "joint_mimic",
            "gravity_compensation",
            "collision_materials",
            "collision_hull_vertices",
            "visual_overrides",
            "finger_pad_contact_faces",
            "urdf",
        ):
            assert ours[field] == theirs[field], field
    for side in ("left", "right"):
        assert (
            asset_path(f"tasks/r1/real-replay-v1/robot/finite-pads/{side}/{side}.urdf")
            .read_text()
            .replace("tasks/r1/", "tasks/r2/")
            == asset_path(
                f"tasks/r2/real-replay-v1/robot/finite-pads/{side}/{side}.urdf"
            ).read_text()
        )


def test_contacts_are_the_finite_pad_remap_of_the_imported_scene():
    published = recording("R1")
    raw = json.loads(asset_path("tasks/r1/real-replay-v1/scene.json").read_text())
    rebuilds = {}
    for side, robot in published["robots"].items():
        directory = Path(robot["pad_contact_model"]["generator"]["manifest"]).parent
        tree = ET.parse(asset_path(robot["urdf"]))
        rebuilds[side] = {
            "urdf": robot["urdf"],
            "ordinal_map": json.loads(
                asset_path(directory / "ordinal-map.json").read_text()
            ),
            "collision_names": {
                link.get("name"): [c.get("name") for c in link.findall("collision")]
                for link in tree.findall("link")
            },
            "contact_faces": robot["finger_pad_contact_faces"],
            "provenance": robot["pad_contact_model"]["generator"],
        }
    remapped = remap_finger_contacts(raw, rebuilds)
    assert remapped["contact_pairs"] == published["contact_pairs"]
    for side, robot in published["robots"].items():
        assert (
            remapped["robots"][side]["collision_materials"]
            == robot["collision_materials"]
        )


def test_blocks_are_the_package_pieces_turned_to_stand_as_in_the_house():
    objects = {item["id"]: item for item in recording("R1")["objects"]}
    assert list(objects) == BLOCKS
    for name, spec in RECIPE["blocks"].items():
        task, body = spec["source"]
        source = next(o for o in recording(task)["objects"] if o["id"] == body)
        item = objects[name]
        turn = Rotation.from_euler("xyz", spec.get("rpy_deg", [0, 0, 0]), degrees=True)
        assert item["mass"] == source["mass"]
        np.testing.assert_allclose(
            item["inertia"],
            turn.as_matrix() @ np.asarray(source["inertia"]) @ turn.as_matrix().T,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            np.sort(item["size"]), np.sort(source["size"]), atol=1e-6
        )
        assert item["bounds"][0][2] == pytest.approx(0, abs=1e-9)
        np.testing.assert_allclose(
            np.add(item["bounds"][0][:2], item["bounds"][1][:2]), 0, atol=1e-9
        )
        assert len(item["collision"]) == len(source["collision"])
        for ours, theirs in zip(item["collision"], source["collision"]):
            assert {k: v for k, v in ours.items() if k != "vertices"} == {
                k: v for k, v in theirs.items() if k != "vertices"
            }
            np.testing.assert_allclose(
                geometry_mesh(ours).volume, geometry_mesh(theirs).volume, rtol=1e-9
            )


def test_the_fitted_house_stands_on_its_supports():
    """Pillars on the table, the arch's feet on both pillars, the roof on the arch."""
    objects = {item["id"]: item for item in recording("R1")["objects"]}
    final = RECIPE["poses"]["last"]
    top = {name: item["bounds"][1][2] for name, item in objects.items()}
    for pillar in ("teal_pillar", "orange_pillar"):
        assert final[pillar]["position_m"][2] == 0.0
        assert final["arch"]["position_m"][2] == pytest.approx(top[pillar])
    assert final["roof"]["position_m"][2] == pytest.approx(
        final["arch"]["position_m"][2] + top["arch"]
    )
    arch = Rotation.from_euler("z", final["arch"]["yaw_deg"], degrees=True)
    half_length = objects["arch"]["bounds"][1][0]
    half_thickness = objects["teal_pillar"]["bounds"][1][0]
    for pillar in ("teal_pillar", "orange_pillar"):
        offset = arch.inv().apply(
            np.subtract(final[pillar]["position_m"], final["arch"]["position_m"])
        )
        # The pillar top lies under one of the arch's end feet.
        assert half_length - 0.010 < abs(offset[0]) + half_thickness
        assert abs(offset[0]) - half_thickness < half_length
        assert abs(offset[1]) < 0.01


def test_the_teal_pillar_is_sampled_where_the_operator_built_house3():
    """The teal pillar's sampling box is centred on the built house."""
    config = yaml.safe_load((ROOT / "sim_exam/tasks/r1/task.yaml").read_text())
    final = RECIPE["poses"]["last"]
    built = np.mean([final[name]["position_m"][:2] for name in BLOCKS], axis=0)
    box = config["layout"]["initialization"]["bodies"]["teal_pillar"]["centre_xy_m"]
    np.testing.assert_allclose(np.mean(box, axis=0), built, atol=0.001)


def test_recorded_scene_starts_every_block_at_its_first_frame_pose():
    scene = recorded_scene("R1")
    assert scene.config["recorded_layout"]
    assert "randomization" not in scene.config
    imported = {item["id"]: item for item in recording("R1")["objects"]}
    reference = teleop("R1")["reference_poses"][0]
    for body in scene.bodies:
        if body["id"] in imported:
            index = BLOCKS.index(body["id"])
            np.testing.assert_allclose(body["position"], reference[index, :3])
            np.testing.assert_allclose(
                (
                    Rotation.from_quat(body["quaternion"]).inv()
                    * Rotation.from_quat(reference[index, 3:])
                ).magnitude(),
                0,
                atol=1e-9,
            )
    random = generate_scene("R1", 1, 0)
    assert random.scene_hash != scene.scene_hash
    assert not random.config.get("recorded_layout", False)
