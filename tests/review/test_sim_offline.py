"""Coordinate and appearance invariants of measured-pose offline rendering."""

import copy
import json
import struct

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import geometry_mesh
from sim_exam.core.vulkan import (
    cache_glb,
    material_mesh,
    renderer_matrix,
    shaded_glb,
)
from sim_exam.review.episode_render import recorded_camera, work_lens
from tests.scene_cache import generate_scene


def test_rigid_conveyor_scene_needs_no_deformable_surface_replacement():
    from sim_exam.review.soft_visuals import measured_scene

    scene = generate_scene("M1", 3, 0)
    original = scene.to_dict()
    rendered = measured_scene(scene, {"conveyor": {"passed": {}}})
    assert rendered.to_dict() == original
    assert scene.to_dict() == original


def test_measured_z_up_pose_maps_to_y_up_without_changing_scale():
    pose = [1, 2, 3, *Rotation.from_euler("z", 90, degrees=True).as_quat()]
    np.testing.assert_allclose(renderer_matrix(pose) @ [0.2, 0, 0, 1], [1, 3, -2.2, 1])
    np.testing.assert_allclose(np.linalg.det(renderer_matrix(pose)[:3, :3]), 1)


def test_recorded_wrist_camera_follows_measured_translation_rotation_and_roll():
    mount = np.eye(4)
    mount[0, 3] = 0.1
    camera = {
        "width": 640,
        "height": 480,
        "intrinsics": {"fx": 600, "fy": 600, "cx": 320, "cy": 240},
        "mount_body": "right/link6",
        "mount_transform": mount.tolist(),
        "camera_to_world": np.eye(4).tolist(),
    }
    poses = {
        "right/link6": [1, 2, 3, *Rotation.from_euler("z", 90, degrees=True).as_quat()]
    }
    view = recorded_camera(camera, poses, work_lens(camera, 1280, 960))
    np.testing.assert_allclose(view["eye"], [1, 2.1, 3], atol=1e-12)
    np.testing.assert_allclose(view["center"], [1, 2.1, 4], atol=1e-12)
    np.testing.assert_allclose(view["up"], [1, 0, 0], atol=1e-12)
    assert np.tan(np.deg2rad(view["fov"] / 2)) == pytest.approx(0.4)
    camera["intrinsics"].update(fx=610.4, fy=609.5, cx=322.9, cy=251.6)
    calibrated = recorded_camera(camera, poses, work_lens(camera, 1280, 960))
    # Pixel centres sit at i + 0.5: doubling the size doubles every intrinsic.
    assert calibrated["intrinsics"] == {
        "fx": 1220.8,
        "fy": 1219.0,
        "cx": 645.8,
        "cy": 503.2,
        "width": 1280,
        "height": 960,
    }
    assert calibrated["near_clip"] == 0.001
    with pytest.raises(ValueError, match="aspect ratio"):
        work_lens(camera, 1280, 720)
    with pytest.raises(KeyError, match="right/link6"):
        recorded_camera(camera, {}, work_lens(camera, 640, 480))


def test_distorted_work_camera_renders_a_wider_pinhole_canvas():
    camera = {
        "width": 640,
        "height": 360,
        "intrinsics": {"fx": 455.0, "fy": 454.0, "cx": 325.0, "cy": 188.0},
        "distortion": {
            "model": "opencv_brown_conrady",
            "coeffs": [0.094, -0.163, 0.0, 0.0, 0.0],
        },
        "camera_to_world": np.eye(4).tolist(),
    }
    lens = work_lens(camera, 640, 360)
    view = recorded_camera(camera, {}, lens)
    assert lens.margin > 0
    assert (view["intrinsics"]["width"], view["intrinsics"]["height"]) == (
        640 + 2 * lens.margin,
        360 + 2 * lens.margin,
    )
    assert view["intrinsics"]["cx"] == 325.0 + lens.margin
    canvas = np.zeros((360 + 2 * lens.margin, 640 + 2 * lens.margin, 4), np.uint8)
    assert lens.apply(canvas).shape == (360, 640, 4)


def test_pbr_face_uvs_preserve_geometry_and_linear_colour(tmp_path):
    scene = generate_scene("P1", 1, 0, variant=0)
    asset = scene.assets[
        next(b for b in scene.bodies if b["id"] == "cube_a")["asset_id"]
    ]
    texture = tmp_path / "neutral.png"
    Image.new("RGB", (8, 8), "white").save(texture)
    mesh = material_mesh(
        asset, {"texture_scale_m": 0.375, "base_color_texture": str(texture)}
    )
    original = geometry_mesh(asset["visual"][0])
    np.testing.assert_allclose(mesh.bounds, original.bounds)
    np.testing.assert_allclose(mesh.volume, original.volume)
    uv = mesh.visual.uv[mesh.faces]
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    # Face UVs are an in-plane metric chart: every face keeps its true area,
    # including the small fillet facets of a scanned brick.
    uv_area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    assert np.all(uv_area > 0)
    np.testing.assert_allclose(uv_area, mesh.area_faces / 0.375**2, rtol=1e-5)
    data = mesh.export(file_type="glb")
    length = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20 : 20 + length])
    factor = document["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][:3]
    srgb = np.array([int(asset["color"][i : i + 2], 16) for i in [1, 3, 5]]) / 255
    expected = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    np.testing.assert_allclose(factor, expected, atol=1 / 255)


def test_shaded_export_keeps_flat_box_faces_and_does_not_default_to_metal():
    original = geometry_mesh({"shape": "box", "size": [0.1, 0.1, 0.1]})
    original.visual.face_colors = [83, 140, 201, 255]
    data = shaded_glb(original)
    length = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20 : 20 + length])
    primitive = document["meshes"][0]["primitives"][0]
    assert "NORMAL" in primitive["attributes"]
    normals = document["accessors"][primitive["attributes"]["NORMAL"]]
    assert normals["count"] == 24  # Each of six planes owns its four crease vertices.
    material = document["materials"][primitive["material"]]
    assert material["pbrMetallicRoughness"]["metallicFactor"] == 0
    assert "COLOR_0" not in primitive["attributes"]
    srgb = np.array([83, 140, 201]) / 255
    expected = ((srgb + 0.055) / 1.055) ** 2.4
    np.testing.assert_allclose(
        material["pbrMetallicRoughness"]["baseColorFactor"][:3], expected, atol=1e-8
    )


def test_interrupted_glb_cache_is_rebuilt(tmp_path):
    data = shaded_glb(geometry_mesh({"shape": "box", "size": [0.1] * 3}))
    path = tmp_path / "mesh.glb"
    path.write_bytes(data[:30])
    cache_glb(path, lambda: data)
    assert path.read_bytes() == data
    assert not list(tmp_path.glob("*.partial"))


def test_visual_scene_overlay_preserves_the_source_and_physical_scene(tmp_path):
    from sim_exam.review.episode_render import visual_scene_override

    scene = generate_scene("example", 1, 0)
    before = scene.to_dict()
    updated = scene.to_dict()
    updated["assets"]["cube"]["color"] = "#aabbcc"
    updated["metadata"]["tray_appearance_revision"] = "satin-v2"
    path = tmp_path / "visual-scene.json"
    path.write_text(json.dumps(updated))
    rendered, provenance = visual_scene_override(scene, path)
    assert scene.to_dict() == before
    assert rendered.assets["cube"]["color"] == "#aabbcc"
    assert rendered.bodies == scene.bodies and rendered.goals == scene.goals
    assert provenance["changed_assets"] == ["cube"]
    assert provenance["physical_scene_unchanged"]


def test_visual_scene_overlay_can_replace_robot_visuals_with_verified_files(tmp_path):
    from sim_exam.core.asset_files import scene_asset_files
    from sim_exam.core.scene import Scene
    from sim_exam.review.episode_render import visual_scene_override

    scene = generate_scene("example", 1, 0)
    before = scene.to_dict()
    updated = Scene.from_dict(scene.to_dict())
    # Remove a purely cosmetic wrist lead/mount while retaining the sensor.
    updated.robots[0]["visual_overrides"]["link6"]["parts"].pop()
    updated.asset_files = scene_asset_files(updated)
    path = tmp_path / "robot-visuals.json"
    path.write_text(json.dumps(updated.to_dict()))
    rendered, provenance = visual_scene_override(scene, path)
    assert scene.to_dict() == before
    assert rendered.robots[0]["urdf"] == scene.robots[0]["urdf"]
    assert provenance["changed_robot_visuals"] == ["left"]
    assert provenance["physical_scene_unchanged"]


@pytest.mark.parametrize("physical_change", [None, "collision"])
def test_r7_recorded_scene_can_use_calibrated_named_materials(
    tmp_path, physical_change
):
    from sim_exam.core.asset_files import file_sha256, scene_asset_files
    from sim_exam.core.scene import Scene
    from sim_exam.paths import asset_path
    from sim_exam.review.episode_render import visual_scene_override

    calibrated = generate_scene("R7", 1)
    recorded = Scene.from_dict(calibrated.to_dict())
    directory = "tasks/r7/real-replay-v1"
    manifest = json.loads(
        asset_path(f"{directory}/appearance-manifest.json").read_text()
    )
    # Restore the original recorded visuals and named PBR overrides from the
    # imported assets; the calibrated cover has different transmission values.
    for name, appearance in manifest["objects"].items():
        asset = recorded.assets[name]
        relative = f"{directory}/{appearance['visual_mesh']}"
        asset["visual"][0].update(path=relative, mesh_sha256=file_sha256(relative))
        asset["material_extensions_by_name"] = copy.deepcopy(
            appearance.get("material_extensions_by_name", {})
        )
    recorded.asset_files = scene_asset_files(recorded)
    before = recorded.to_dict()
    calibrated_materials = copy.deepcopy(
        calibrated.assets["upper_cup"]["material_extensions_by_name"]
    )
    assert recorded.assets["upper_cup"]["material_extensions_by_name"] != (
        calibrated_materials
    )
    if physical_change == "collision":
        assert calibrated.assets["upper_cup"]["collision"]
        calibrated.assets["upper_cup"]["collision"] = []
    calibrated.asset_files = scene_asset_files(calibrated)
    path = tmp_path / "r7-calibrated-scene.json"
    path.write_text(json.dumps(calibrated.to_dict()))
    if physical_change is not None:
        with pytest.raises(ValueError, match="changes physical asset: upper_cup"):
            visual_scene_override(recorded, path)
    else:
        rendered, provenance = visual_scene_override(recorded, path)
        assert rendered.to_dict() == calibrated.to_dict()
        assert rendered.assets["upper_cup"]["material_extensions_by_name"] == (
            calibrated_materials
        )
        assert provenance["physical_scene_unchanged"]
        assert set(provenance["changed_assets"]) == set(manifest["objects"])
    assert recorded.to_dict() == before


@pytest.mark.parametrize(
    "change",
    [
        "pose",
        "mass",
        "contact",
        "goal",
        "config",
        "metadata",
        "robot_pose",
        "urdf_digest",
    ],
)
def test_visual_scene_overlay_rejects_nonvisual_changes(tmp_path, change):
    from sim_exam.review.episode_render import visual_scene_override

    scene = generate_scene("example", 1, 0)
    updated = scene.to_dict()
    if change == "pose":
        updated["bodies"][-1]["position"][0] += 0.01
    elif change == "mass":
        updated["assets"]["cube"]["mass"] *= 2
    elif change == "contact":
        updated["assets"]["cube"]["rolling_friction"] = 1.0
    elif change == "goal":
        updated["goals"][0]["instruction"] = "Different task"
    elif change == "config":
        updated["config"]["limits"]["substep_ms"] *= 2
    elif change == "robot_pose":
        updated["robots"][0]["position"][0] += 0.01
    elif change == "urdf_digest":
        updated["asset_files"][scene.robots[0]["urdf"]] = "0" * 64
    else:
        updated["metadata"]["task_revision"] = "different-physics"
    path = tmp_path / "invalid-scene.json"
    path.write_text(json.dumps(updated))
    with pytest.raises(ValueError, match="Visual scene changes"):
        visual_scene_override(scene, path)


def test_recorded_scene_hash_leaves_out_provenance_only_files():
    from sim_exam.core.scene import Scene, recorded_scene_hash

    scene = generate_scene("example", 1, 0)
    assert recorded_scene_hash(scene.to_dict()) == scene.scene_hash

    def old_record(change=None):
        # A record from before metadata ``source`` entries were provenance:
        # it also hashed the file they name.
        record = scene.to_dict()
        record["metadata"]["camera_calibration"] = {
            "source": {"scene": "rec/r2/scene.json"}
        }
        record["asset_files"]["rec/r2/scene.json"] = "0" * 64
        if change:
            change(record)
        record["scene_hash"] = Scene.from_dict(record).scene_hash
        return record

    assert old_record()["scene_hash"] != scene.scene_hash
    assert recorded_scene_hash(old_record()) == scene.scene_hash

    def move(record):
        record["bodies"][-1]["position"][0] += 0.01

    assert recorded_scene_hash(old_record(move)) != scene.scene_hash
    # A stored hash that is not the record's own content is kept as it is.
    tampered = old_record()
    tampered["scene_hash"] = "1" * 64
    assert recorded_scene_hash(tampered) == "1" * 64

    # A record from before the asset contact keys were renamed is the same
    # physical scene; one with another contact value is not.
    contact = generate_scene("S2", 1, 0)

    def former_record(change=None):
        text = json.dumps(contact.to_dict()).replace('"contact_sol', '"mujoco_sol')
        record = json.loads(text)
        if change:
            change(record)
        record["scene_hash"] = Scene.from_dict(record).scene_hash
        return record

    assert former_record()["scene_hash"] != contact.scene_hash
    assert recorded_scene_hash(former_record()) == contact.scene_hash

    def stiffen(record):
        asset = next(a for a in record["assets"].values() if "mujoco_solref" in a)
        asset["mujoco_solref"][0] *= 2

    assert recorded_scene_hash(former_record(stiffen)) != contact.scene_hash
