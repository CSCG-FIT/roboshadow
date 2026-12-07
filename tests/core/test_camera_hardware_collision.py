"""Visible wrist hardware and its collision geometry share link frames."""

import copy
import json

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from sim_exam.core.physics import _robot_builder
from sim_exam.core.station_appearance import wrist_hardware
from sim_exam.paths import asset_path
from tests.scene_cache import generate_scene


@pytest.mark.parametrize("task", ["example", "R6"])  # shared station, real-replay rig
@pytest.mark.parametrize("side", ["left", "right"])
def test_wrist_solids_are_covered_without_including_cables(task, side):
    scene = generate_scene(task, 1, 0, variant=0)
    robot = next(robot for robot in scene.robots if robot["id"] == side)
    parts = robot["collision_additions"]["link6"]
    sources = {part["source_mesh"] for part in parts}
    assert sources == {
        f"station/appearance/{side}_wrist_camera.glb",
        f"station/appearance/{side}_wrist_mount.glb",
    }
    assert len(parts) == 6
    # Visual meshes and colliders move together onto the fitted camera mount.
    moves = {
        p["path"]: np.asarray(p["transform"])
        for p in robot["visual_overrides"]["link6"]["parts"]
        if "transform" in p
    }
    # The camera is drawn with the profile's finished housing, the same mesh.
    drawn = dict(
        zip(
            (f"station/appearance/{side}_wrist_{k}.glb" for k in ("camera", "mount")),
            wrist_hardware(side),
        )
    )
    for source in sources:
        mesh = trimesh.load(asset_path(source), force="mesh")
        mesh.apply_transform(moves[drawn[source]])
        covered = np.zeros(len(mesh.vertices), dtype=bool)
        for part in parts:
            if part["source_mesh"] != source:
                continue
            local = (
                Rotation.from_quat(part["quaternion"])
                .inv()
                .apply(mesh.vertices - part["position"])
            )
            covered |= np.all(np.abs(local) <= np.asarray(part["size"]) / 2, axis=1)
        assert covered.all(), source
    paths = {part["path"] for part in robot["visual_overrides"]["link6"]["parts"]}
    assert f"station/appearance/{side}_wrist_cable.glb" in paths


@pytest.mark.parametrize("side", ["left", "right"])
def test_wrist_hardware_colliders_sit_on_link6_without_changing_inertia(side):
    robot = next(
        robot for robot in generate_scene("example").robots if robot["id"] == side
    )
    without_hardware = copy.deepcopy(robot)
    # Camera/mount mass remains unmeasured and zero. Keep the separately
    # modelled positive-mass finger pads in both sides of this comparison.
    without_hardware["collision_additions"].pop("link6")
    original = _robot_builder(json.dumps(without_hardware, sort_keys=True))
    physical = _robot_builder(json.dumps(robot, sort_keys=True))
    np.testing.assert_allclose(physical.body_mass, original.body_mass, atol=1e-12)
    np.testing.assert_allclose(physical.body_inertia, original.body_inertia, atol=1e-12)
    np.testing.assert_allclose(physical.body_com, original.body_com, atol=1e-12)
    indices = [
        index
        for index, label in enumerate(physical.shape_label)
        if "/link6/hardware/" in label
    ]
    parts = robot["collision_additions"]["link6"]
    assert len(indices) == len(parts)
    for index, part in zip(indices, parts):
        body = physical.shape_body[index]
        assert physical.body_label[body].rsplit("/", 1)[-1] == "link6"
        np.testing.assert_allclose(
            physical.shape_scale[index], np.array(part["size"]) / 2
        )
        np.testing.assert_allclose(
            physical.shape_transform[index][:3], part["position"]
        )
        np.testing.assert_allclose(
            physical.shape_transform[index][3:], part["quaternion"], atol=1e-7
        )


def test_station_cables_do_not_collide_and_the_top_camera_does():
    scene = generate_scene("example")
    assert scene.assets["station_cables"]["collision"] == []
    for name in ["top_camera_housing", "top_camera_bracket"]:
        assert scene.assets[name]["collision"]
