"""The station is the real rig: recorded bases and cameras, fitted wrist mounts."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

from sim_exam.core.cameras import robot_visuals
from sim_exam.core.scene import Scene
from sim_exam.core.station import (
    TABLE_TOP_Z,
    real_rig,
    robot_link_poses,
    station_layout,
)
from sim_exam.core.station_appearance import appearance_profile, wrist_hardware
from sim_exam.paths import asset_path, camera_calibration_path
from sim_exam.tasks import registry
from tests.scene_cache import generate_scene


def test_robot_visual_parts_apply_local_mount_after_urdf_origin(tmp_path, monkeypatch):
    """A mounted camera follows its fixed ancestor and keeps its local offset."""
    monkeypatch.setenv("SIM_EXAM_ASSETS", str(tmp_path))
    authored = trimesh.creation.box(extents=[0.012, 0.020, 0.005])
    authored.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(authored.vertices), 2)),
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=[255, 255, 255, 255]
        ),
    )
    authored.export(tmp_path / "sensor.glb")
    (tmp_path / "sensor.urdf").write_text(
        '<robot name="mounted-camera"><link name="base"/>'
        '<link name="sensor"><visual>'
        '<origin xyz="0.03 0.04 0.05" rpy="0.1 0.2 0.3"/>'
        '<geometry><mesh filename="sensor.glb" scale="1.3 0.7 1.1"/></geometry>'
        '</visual></link><joint name="mount" type="fixed">'
        '<parent link="base"/><child link="sensor"/>'
        '<origin xyz="0.02 0.03 0.04" rpy="0.4 -0.1 0.2"/>'
        "</joint></robot>"
    )
    local = np.eye(4)
    local[:3, :3] = Rotation.from_euler("xyz", [-0.2, 0.3, 0.5]).as_matrix()
    local[:3, 3] = [0.015, -0.02, 0.01]
    parts = [
        {"path": "sensor.glb"},
        {"path": "sensor.glb", "transform": local.tolist()},
    ]
    scene = Scene("camera-mount", 1, 0, "test", "Camera mount", {})
    scene.robots = [
        {
            "id": "arm",
            "urdf": "sensor.urdf",
            "position": [0.7, -0.4, 0.2],
            "quaternion": Rotation.from_euler("z", 0.6).as_quat().tolist(),
            "joints": {},
            "gripper_opening": 0.0,
            "visual_overrides": {"sensor": {"parts": parts}},
        }
    ]
    visuals = list(robot_visuals(scene, {"arm/base"}))
    assert len(visuals) == 2
    for index, (label, parent, mesh) in enumerate(visuals):
        assert label == f"arm/sensor/visual_0/part_{index}"
        assert parent == "arm/base"
        expected = authored.vertices * [1.3, 0.7, 1.1]
        if index == 1:
            expected = (
                Rotation.from_matrix(local[:3, :3]).apply(expected) + local[:3, 3]
            )
        expected = Rotation.from_euler("xyz", [0.1, 0.2, 0.3]).apply(expected) + [
            0.03,
            0.04,
            0.05,
        ]
        expected = Rotation.from_euler("xyz", [0.4, -0.1, 0.2]).apply(expected) + [
            0.02,
            0.03,
            0.04,
        ]
        np.testing.assert_allclose(
            mesh.bounds, [expected.min(0), expected.max(0)], atol=2e-9
        )
        assert mesh.metadata["visual_source"] == parts[index]
        assert mesh.metadata["preserve_material"]
        assert mesh.visual.kind == "texture"


def test_station_is_the_real_rig():
    rig = real_rig()
    scene = generate_scene("example")
    recorded = np.array([rig["robots"][side]["position"] for side in ("left", "right")])
    for robot in scene.robots:
        record = rig["robots"][robot["id"]]
        assert robot["urdf"] == record["urdf"]
        # Aligned bases: the recorded y, the mean recorded x and height, level.
        np.testing.assert_allclose(
            robot["position"],
            [recorded[:, 0].mean(), record["position"][1], recorded[:, 2].mean()],
            atol=1e-15,
        )
        assert robot["quaternion"] == [0.0, 0.0, 0.0, 1.0]
        assert robot["source_contact"] == record["collision_materials"]
        assert robot["joint_actuation"] == record["joint_actuation"]
    top = next(c for c in scene.cameras if c["id"] == "top")
    recorded = np.asarray(rig["cameras"]["top"]["camera_to_world"])
    view = np.asarray(top["camera_to_world"])
    # The recorded optical centre and housing, aimed level at the tasks.
    np.testing.assert_array_equal(view[:3, 3], recorded[:3, 3])
    np.testing.assert_allclose(view[:3, 0], [0, -1, 0], atol=1e-15)
    aim = station_layout()["top_camera"]
    assert np.degrees(np.arccos(-view[2, 2])) == pytest.approx(
        aim["tilt_from_vertical_deg"]
    )
    recorded_k = rig["cameras"]["top"]["intrinsics"]
    for key in ("fx", "fy"):
        assert top["intrinsics"][key] == recorded_k[key] * aim["focal_scale"]
    for key in ("cx", "cy"):
        assert top["intrinsics"][key] == recorded_k[key]
    for camera in scene.cameras:
        record = rig["cameras"][camera["id"]]
        assert (camera["width"], camera["height"]) == (1280, 720)
        assert camera["distortion"]["coeffs"] == [0] * 5
        if camera["id"] != "top":
            for key in ("fx", "fy", "cx", "cy"):
                assert camera["intrinsics"][key] == record["intrinsics"][key]
    housing = next(b for b in scene.bodies if b["id"] == "top_camera_housing")
    np.testing.assert_allclose(housing["position"], recorded[:3, 3], atol=1e-15)
    np.testing.assert_allclose(
        Rotation.from_quat(housing["quaternion"]).as_matrix(),
        recorded[:3, :3],
        atol=1e-12,
    )
    table = next(b for b in scene.bodies if b["id"] == "table")
    assert table["position"][2] + scene.assets["table"]["size"][2] / 2 == (
        pytest.approx(TABLE_TOP_Z)
    )
    assert TABLE_TOP_Z == rig["tabletop_z_m"]


def test_real_rig_record_is_current():
    exporter = runpy.run_path(
        str(Path(__file__).parents[2] / "scripts/assets/export-real-rig.py"),
        run_name="export_real_rig",
    )
    assert (
        exporter["OUTPUT"].read_text() == json.dumps(exporter["rig"](), indent=1) + "\n"
    )


def test_station_cameras_carry_the_station_sensor_response():
    """All three cameras carry the station's fixed white balance and exposure."""
    fitted = station_layout()["camera_response"]
    cameras = generate_scene("example").cameras
    assert [camera["id"] for camera in cameras] == list(fitted)
    for camera in cameras:
        assert camera["response"] == fitted[camera["id"]]
    assert all("response" not in camera for camera in real_rig()["cameras"].values())


def test_station_table_is_centred_between_the_arm_bases():
    scene = generate_scene("example")
    table = next(b for b in scene.bodies if b["id"] == "table")
    rig = real_rig()["robots"]
    middle = (rig["left"]["position"][1] + rig["right"]["position"][1]) / 2
    assert table["position"][:2] == pytest.approx(
        [station_layout()["table"]["x_m"], middle], abs=1e-12
    )


def test_shared_station_tasks_use_the_calibrated_station():
    """One station for every task: the calibrated work cameras, the real-replay
    appearance (table wood, booth lights, emitters, housing finish as in R1-R9)
    and V100 fingertips that draw the sponge. The station does not depend on
    the level."""
    baseline = {camera["id"]: camera for camera in generate_scene("example").cameras}
    profile = appearance_profile()
    contact = real_rig()["finger_contact"]
    assert contact["total_thickness_m"] == pytest.approx(0.00084, abs=1e-5)
    for task, definition in sorted(registry().items()):
        if "real_replay" in definition.capabilities:
            continue
        scene = generate_scene(task, 1, 0, variant=0)
        for camera in scene.cameras:
            expected = baseline[camera["id"]]
            for key in [
                "intrinsics",
                "serial",
                "mount_body",
                "mount_transform",
                "response",
            ]:
                assert camera[key] == expected[key], task
            if camera["mount_body"] is None:
                np.testing.assert_array_equal(
                    camera["camera_to_world"], expected["camera_to_world"]
                )
        assert scene.assets["table"]["visual"][0]["path"] == profile["table"], task
        assert scene.metadata["offline_world_meshes"] == profile["world_meshes"], task
        assert set(profile["world_meshes"]) <= set(scene.asset_files), task
        project = scene.metadata["offline_project"]
        assert project["tonemapping"] == profile["tonemapping"], task
        # Task lights (S3's cabinet fill) may follow the booth's own.
        booth = profile["lights"]["assets"]
        assert project["lights"]["assets"][: len(booth)] == booth, task
        for robot in scene.robots:
            housing = profile["wrist_cameras"][robot["id"]]
            assert housing in {
                p["path"] for p in robot["visual_overrides"]["link6"]["parts"]
            }
            assert set(robot["collision_additions"]) == {"link6"}, task
            assert (
                robot["finger_pad_total_thickness_m"] == contact["total_thickness_m"]
            ), task
            assert robot["finger_pad_contact_faces"] == contact["contact_faces"], task
            for link in ("link7", "link8"):
                assert any(
                    p["path"] == "robot/piper/foam-pads-v100/pad.glb"
                    for p in robot["visual_overrides"][link]["parts"]
                )
        assert "robot/piper/foam-pads-v100/pad.glb" in scene.asset_files, task


def test_every_task_has_one_hidden_floor_under_the_table():
    for task in sorted(registry()):
        scene = generate_scene(task, 1, 0, variant=0)
        floor = next(b for b in scene.bodies if b["id"] == "floor")
        size = np.asarray(scene.assets["floor"]["size"])
        assert floor["static"] and floor["visible"] is False, task
        assert floor["position"][2] + size[2] / 2 == pytest.approx(-0.85), task
        table = next(b for b in scene.bodies if b["id"] == "table")
        table_half = np.asarray(scene.assets["table"]["size"][:2]) / 2
        margin = size[:2] / 2 - np.abs(
            np.asarray(table["position"][:2]) - floor["position"][:2]
        )
        # Bodies leaving any table edge land on it.
        assert np.all(margin - table_half >= 1.0), task
        # The only collider below the tabletop.
        below = [
            b["id"]
            for b in scene.bodies
            if scene.assets[b["asset_id"]]["collision"] and b["position"][2] < -0.1
        ]
        assert below == ["floor"], task


def test_station_restores_cad_dimensions_and_moves_hardware_with_the_cameras():
    calibration = json.loads(camera_calibration_path().read_text())
    scene = generate_scene("example")
    np.testing.assert_array_equal(scene.assets["column"]["size"], [0.03, 0.03, 0.85])
    np.testing.assert_array_equal(
        scene.assets["mount_plate"]["size"], [0.12, 0.72, 0.008]
    )
    sensor = trimesh.load(asset_path("station/appearance/top_camera.glb"), force="mesh")
    np.testing.assert_allclose(sensor.extents, [0.09, 0.025, 0.02505], atol=0.00015)
    for side in ("left", "right"):
        # The housing meshes are authored on the hand-eye calibration mount.
        authored = np.asarray(
            calibration["cameras"][f"{side}_wrist"]["flange_from_camera"]
        )
        expected = sensor.vertices @ authored[:3, :3].T + authored[:3, 3]
        actual = trimesh.load(
            asset_path(f"station/appearance/{side}_wrist_camera.glb"), force="mesh"
        )
        np.testing.assert_allclose(
            actual.bounds, [expected.min(0), expected.max(0)], atol=2e-7
        )
        # Drawn and simulated, they follow the camera onto its fitted mount.
        camera = next(c for c in scene.cameras if c["id"] == side)
        move = np.asarray(camera["mount_transform"]) @ np.linalg.inv(authored)
        robot = next(r for r in scene.robots if r["id"] == side)
        parts = {
            p["path"]: p
            for p in robot["visual_overrides"]["link6"]["parts"]
            if p["path"] in wrist_hardware(side)
        }
        assert set(parts) == set(wrist_hardware(side))
        for part in parts.values():
            np.testing.assert_allclose(part["transform"], move, atol=1e-12)


def test_station_cable_contains_only_the_connected_camera_lead():
    mesh = trimesh.load(
        asset_path("station/appearance/station_cables.glb"), force="mesh"
    )
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    edges = mesh.edges_unique
    graph = coo_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
        shape=(len(mesh.vertices), len(mesh.vertices)),
    )
    assert connected_components(graph, directed=False, return_labels=False) == 1


@pytest.mark.parametrize("side", ["left", "right"])
def test_wrist_camera_uses_its_finger_fitted_mount(side):
    fitted = json.loads(
        (
            Path(__file__).parents[2] / "sim_exam/tasks/common/real-replay-cameras.json"
        ).read_text()
    )["wrist"][side]
    scene = generate_scene("example")
    camera = next(c for c in scene.cameras if c["id"] == side)
    robot = next(r for r in scene.robots if r["id"] == side)
    assert camera["serial"] == fitted["serial"]
    assert camera["mount_body"] == f"{side}/link6"
    # Recover the mount from the world pose, without assuming mirrored arms.
    flange = robot_link_poses(robot)["link6"]
    np.testing.assert_allclose(
        np.linalg.solve(flange, camera["camera_to_world"]),
        fitted["flange_from_camera"],
        atol=1e-12,
    )
    np.testing.assert_array_equal(
        camera["mount_transform"], fitted["flange_from_camera"]
    )
