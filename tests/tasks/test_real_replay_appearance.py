"""Appearance releases preserve source geometry and physical settings."""

import copy
import io
import json
import struct

import numpy as np
import pytest
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from sim_exam.paths import asset_path
from sim_exam.tasks.common.real_replay import recording
from tests.scene_cache import generate_scene


def glb(relative):
    data = asset_path(relative).read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20 : 20 + size]), data[28 + size :]


def test_appearance_is_visual_only_and_all_emitters_are_hashed():
    for task in [f"R{n}" for n in range(1, 10)]:
        scene = generate_scene(task, 1)
        source = recording(task)
        assert {b["id"] for b in scene.bodies}.isdisjoint(
            {"emitter-back", "emitter-left", "emitter-right", "emitter-ceiling"}
        )
        assert scene.metadata["offline_world_meshes"] == [
            "station/appearance/real-replay/lights/ceiling-emitters.glb"
        ]
        for path in scene.metadata["offline_world_meshes"]:
            assert path in scene.asset_files
            # Emitters only light the cell from above; walls would hide the curtain.
            mesh = trimesh.load(asset_path(path), force="mesh")
            assert mesh.vertices[mesh.faces][..., 2].min() > 1.7
        assert scene.metadata["offline_project"]["renderer"]["rtxMaxBounces"] == 8
        for item in source["objects"]:
            asset = scene.assets[item["id"]]
            for field in ("collision", "mass", "inertia", "center_of_mass"):
                assert asset[field] == item[field]


@pytest.mark.parametrize("side", ["left", "right"])
def test_camera_finish_preserves_geometry_metal_and_other_surfaces(side):
    old, original = glb(f"station/appearance/{side}_wrist_camera.glb")
    new, fitted = glb(f"station/appearance/real-replay/{side}-wrist-camera.glb")
    assert fitted[: len(original)] == original
    assert new["accessors"][: len(old["accessors"])] == old["accessors"]
    assert new["nodes"] == old["nodes"]
    before, after = copy.deepcopy(old["meshes"]), copy.deepcopy(new["meshes"])
    for meshes in (before, after):
        for mesh in meshes:
            for primitive in mesh["primitives"]:
                primitive["attributes"].pop("TEXCOORD_0", None)
    assert before == after
    for index, (source, target) in enumerate(zip(old["materials"], new["materials"])):
        assert (
            source["pbrMetallicRoughness"]["metallicFactor"]
            == target["pbrMetallicRoughness"]["metallicFactor"]
        )
        if index != 6:
            for material in (source, target):
                material["pbrMetallicRoughness"].pop("baseColorFactor", None)
            assert source == target


def test_table_fit_only_changes_uv_and_materials():
    old, original = glb("station/appearance/table.glb")
    new, fitted = glb("station/appearance/real-replay/table.glb")
    assert fitted[: len(original)] == original
    assert new["accessors"][: len(old["accessors"])] == old["accessors"]
    assert new["nodes"] == old["nodes"]
    before, after = copy.deepcopy(old["meshes"]), copy.deepcopy(new["meshes"])
    for meshes in (before, after):
        for mesh in meshes:
            for primitive in mesh["primitives"]:
                primitive["attributes"].pop("TEXCOORD_0", None)
    assert before == after


def test_house_blocks_wear_the_fitted_paint_on_their_own_geometry():
    """R1's blocks: the fitted teal and orange maps, box-projected on each block."""
    manifest = json.loads(
        asset_path("tasks/r1/real-replay-v1/appearance-manifest.json").read_text()
    )
    scene = generate_scene("R1", 1)
    for item in recording("R1")["objects"]:
        entry = manifest["objects"][item["id"]]
        document, _ = glb(f"tasks/r1/real-replay-v1/{entry['visual_mesh']}")
        assert len(document["materials"]) == 1
        bounds = trimesh.load(
            asset_path(f"tasks/r1/real-replay-v1/{entry['visual_mesh']}"),
            force="scene",
            process=False,
        ).bounds
        np.testing.assert_allclose(bounds, item["bounds"], atol=1e-7)
        assert scene.assets[item["id"]]["visual"][0]["path"].endswith(
            entry["visual_mesh"]
        )


def test_accepted_object_materials_preserve_geometry_and_metallicity():
    for task in ["R2", "R3", "R5", "R6", "R7", "R8", "R9"]:
        scene = generate_scene(task, 1)
        for item in recording(task)["objects"]:
            name = item["id"]
            if (task, name) == ("R6", "basket"):
                continue  # rebuilt on its collision; see test_r6_basket_visual_*
            asset = scene.assets[name]
            old, original = glb(
                f"tasks/{task.lower()}/real-replay-v1/{name}-appearance.glb"
            )
            new, fitted = glb(asset["visual"][0]["path"])
            assert fitted[: len(original)] == original

            # Material groups may split vertices; compare actual surface triangles.
            def triangles(relative):
                scene = trimesh.load(
                    io.BytesIO(asset_path(relative).read_bytes()),
                    file_type="glb",
                    force="scene",
                    process=False,
                )
                positions = []
                for node in scene.graph.nodes_geometry:
                    transform, name = scene.graph[node]
                    mesh = scene.geometry[name].copy()
                    mesh.apply_transform(transform)
                    positions.append(mesh.triangles.reshape(-1, 9))
                positions = np.concatenate(positions)
                return positions[np.lexsort(positions.T[::-1])]

            np.testing.assert_array_equal(
                triangles(f"tasks/{task.lower()}/real-replay-v1/{name}-appearance.glb"),
                triangles(asset["visual"][0]["path"]),
            )
            sources = {m["name"]: m for m in old["materials"]}
            metallic_values = {
                m["pbrMetallicRoughness"]["metallicFactor"] for m in old["materials"]
            }
            for target in new["materials"]:
                source = sources.get(target["name"])
                if task == "R5" and name == "plate":
                    assert "normalTexture" not in target
                elif source and task != "R9" and source.get("normalTexture"):
                    assert source.get("normalTexture") == target.get("normalTexture")
                    index = source["normalTexture"]["index"]
                    image = old["textures"][index]["source"]
                    assert old["images"][image] == new["images"][image]
                assert (
                    target["pbrMetallicRoughness"]["metallicFactor"] in metallic_values
                )
                assert asset["material_extensions_by_name"].get(
                    target["name"], {}
                ) == target.get("extensions", {})


def test_r7_lid_rim_is_opaque_and_its_shell_transmits():
    asset = generate_scene("R7", 1).assets["upper_cup"]
    document, binary = glb(asset["visual"][0]["path"])
    transmitting = {
        m["name"]
        for m in document["materials"]
        if m.get("extensions", {}).get("KHR_materials_transmission")
    }
    assert transmitting == {"upper_cup-outer-surface", "upper_cup-inner-surface"}
    # The glTF extensions reach the renderer through the scene asset.
    assert set(asset["material_extensions_by_name"]) == transmitting
    scene = trimesh.load(
        io.BytesIO(asset_path(asset["visual"][0]["path"]).read_bytes()),
        file_type="glb",
        force="scene",
        process=False,
    )
    rims = [
        g for g in scene.geometry.values() if g.visual.material.name == "upper_cup-rim"
    ]
    # Only the open end's faces are opaque.
    (rim,) = rims
    assert rim.triangles_center[:, 2].min() > 0.098
    assert np.all(abs(rim.face_normals[:, 2]) > 0.7)


def test_r4_uses_opaque_nonmetal_glaze_with_preserved_shading_normals():
    scene = generate_scene("R4", 1)
    for item in recording("R4")["objects"]:
        name = item["id"]
        assert scene.assets[name]["visual"][0]["path"] == (
            f"tasks/r4/appearance-calibrated/{name}.glb"
        )
        assert scene.assets[name]["visual"][0]["preserve_vertex_normals"]
        document, _ = glb(scene.assets[name]["visual"][0]["path"])
        for material in document["materials"]:
            assert material.get("alphaMode", "OPAQUE") == "OPAQUE"
            assert material["pbrMetallicRoughness"]["metallicFactor"] == 0
            assert (
                material["extensions"]
                .get("KHR_materials_transmission", {})
                .get("transmissionFactor", 0)
                == 0
            )
            assert (
                material["extensions"]["KHR_materials_clearcoat"]["clearcoatFactor"]
                == 1
            )
    profile = json.loads(
        asset_path("station/appearance/real-replay/profile.json").read_text()
    )
    assert (
        len([p for p in profile["object_material_extensions"] if "tasks/r4/" in p]) == 3
    )


def test_r6_basket_visual_lies_inside_its_collision():
    asset = generate_scene("R6", 1).assets["basket"]
    points = trimesh.load(
        asset_path(asset["visual"][0]["path"]), force="mesh", process=False
    ).vertices
    outside = np.full(len(points), np.inf)
    for part in asset["collision"]:
        if part["shape"] == "convex":
            planes = ConvexHull(np.asarray(part["vertices"])).equations
            signed = (points @ planes[:, :3].T + planes[:, 3]).max(axis=1)
        else:
            assert part["shape"] == "capsule"
            axis = Rotation.from_quat(part["quaternion"]).apply([0, 0, 1])
            half = (part["size"][2] - part["size"][0]) / 2
            a = np.asarray(part["position"]) - half * axis
            t = np.clip((points - a) @ axis / (2 * half), 0, 1)
            nearest = a + t[:, None] * 2 * half * axis
            signed = np.linalg.norm(points - nearest, axis=1) - part["size"][0] / 2
        outside = np.minimum(outside, signed)
    # No visible material where the physics has none (faceted corners: 0.3 mm).
    assert outside.max() < 3e-4
    # Blocks rest on the drawn floor: its top is the collision floor's top.
    floor = (abs(points[:, 0]) < 0.1) & (abs(points[:, 1]) < 0.06)
    floor &= points[:, 2] < 0.03
    assert points[floor, 2].max() == pytest.approx(0.006, abs=1e-6)
