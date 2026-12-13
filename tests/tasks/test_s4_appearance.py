"""Cabinet appearance must preserve S4 physics, goals and open shelf spaces."""

import hashlib

import numpy as np
import pytest

from sim_exam.paths import asset_root, source_path
from sim_exam.tasks import generate_scene
from sim_exam.tasks.s4.visuals import (
    DIRECTORY,
    PRODUCT_DIRECTORY,
    TRAY_DIRECTORY,
    manifest,
    product_manifest,
    tray_manifest,
)


@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("variant", [0, 1])
def test_cabinet_preserves_task(monkeypatch, level, variant):
    import sim_exam.tasks.s4 as d2

    rendered = generate_scene("S4", level, seed=0, variant=variant)
    monkeypatch.setattr(d2, "apply_visuals", lambda scene: None)
    monkeypatch.setattr(d2, "apply_product_visuals", lambda scene: None)
    original = generate_scene("S4", level, seed=0, variant=variant)
    for field in ["bodies", "regions", "goals", "robots", "mechanisms", "config"]:
        assert getattr(rendered, field) == getattr(original, field)
    visual_fields = {
        "visual",
        "preserve_material",
        "provenance",
        "visual_collision_alignment",
    }
    for name, asset in rendered.assets.items():
        assert {k: v for k, v in asset.items() if k not in visual_fields} == {
            k: v for k, v in original.assets[name].items() if k not in visual_fields
        }


def test_cabinet_meshes_fit_boards():
    import trimesh

    assert len(manifest()["assets"]) == 6
    for info in manifest()["assets"].values():
        path = asset_root() / DIRECTORY / info["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
        mesh = trimesh.load(path, force="mesh", process=False)
        half = np.asarray(info["size_m"]) / 2
        assert np.all(mesh.bounds[0] >= -half - 1e-7)
        assert np.all(mesh.bounds[1] <= half + 1e-7)
        assert mesh.visual.kind == "texture"
        assert mesh.visual.material.normalTexture is not None
        assert mesh.visual.material.metallicRoughnessTexture is not None


def test_rounded_tray_remains_open_and_has_embedded_metal_finish():
    import trimesh

    scene = generate_scene("S4", 2, 0, variant=0)
    triangles = []
    assert len(tray_manifest()["assets"]) == 5
    for name, info in tray_manifest()["assets"].items():
        path = asset_root() / TRAY_DIRECTORY / info["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
        mesh = trimesh.load(path, force="mesh", process=False)
        assert mesh.visual.material.metallicFactor == 1
        body = next(b for b in scene.bodies if b["id"] == name)
        triangles.append(mesh.triangles + body["position"])
    triangles = np.concatenate(triangles)
    center = np.asarray(scene.regions["basket"]["center"])
    floor = scene.regions["basket"]["floor_z"]
    centroid = triangles.mean(axis=1)
    interior = (abs(centroid[:, 0] - center[0]) < 0.08) & (
        abs(centroid[:, 1] - center[1]) < 0.11
    )
    assert not np.any(interior & (triangles[:, :, 2].min(axis=1) > floor + 0.01))


@pytest.mark.parametrize("level", [1, 2, 3])
def test_products_fit_without_stretching(level):
    scene = generate_scene("S4", level, seed=0)
    for body in scene.bodies:
        if "item" not in body["tags"]:
            continue
        asset = scene.assets[body["asset_id"]]
        info = product_manifest()["assets"][asset["sku"].replace(" ", "-")]
        part = asset["visual"][0]
        assert len(set(part["scale"])) == 1
        assert part["quaternion"] == info["quaternion_xyzw"]
        bounds = np.asarray(info["bounds_z_up"]) * part["scale"] + part["position"]
        half = np.asarray(asset["size"]) / 2
        assert np.all(bounds[0] >= -half - 1e-7)
        assert np.all(bounds[1] <= half + 1e-7)
        assert bounds[0, 2] == pytest.approx(-half[2])


def test_all_eight_products_have_traceable_pbr_files():
    catalog = product_manifest()["assets"]
    assert len(catalog) == 8
    for info in catalog.values():
        path = asset_root() / PRODUCT_DIRECTORY / info["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
        assert info["source"]["model"] == "P2-20260801"
        assert info["postprocess"]["position_index_uv_node_buffers_identical"]
        assert not info["original_glb_bytes_preserved"]
        for material in info["materials"]:
            assert set(material) == {"basecolor", "normal", "metallic_roughness"}


def test_material_processing_preserves_surface_and_uvs():
    for name in [
        "milk",
        "water",
        "orange-juice",
        "apple-juice",
        "oat-snack",
        "soap",
        "mint-gum",
        "lemon-gum",
    ]:
        import json
        import struct

        def geometry(path):
            raw = path.read_bytes()
            length = struct.unpack_from("<I", raw, 12)[0]
            tree = json.loads(raw[20 : 20 + length])
            binary = raw[28 + length :]

            def read(index, dimensions):
                accessor = tree["accessors"][index]
                view = tree["bufferViews"][accessor["bufferView"]]
                dtype = {5126: "<f4", 5125: "<u4", 5123: "<u2"}[
                    accessor["componentType"]
                ]
                item = np.dtype(dtype).itemsize
                return np.ndarray(
                    (accessor["count"], dimensions),
                    dtype=dtype,
                    buffer=binary,
                    offset=view.get("byteOffset", 0) + accessor.get("byteOffset", 0),
                    strides=(view.get("byteStride", item * dimensions), item),
                ).copy()

            primitive = tree["meshes"][0]["primitives"][0]
            indices = read(primitive["indices"], 1).reshape(-1, 3)
            attributes = primitive["attributes"]
            return (
                read(attributes["POSITION"], 3)[indices],
                read(attributes["TEXCOORD_0"], 2)[indices],
                tree["materials"],
            )

        info = product_manifest()["assets"][name]
        original_path = source_path(
            f"{PRODUCT_DIRECTORY}/{info['geometry_source_file']}"
            if "geometry_source_file" in info
            else f"tasks/d2/products-p2-v1/{name}/model.glb"
        )
        original = geometry(original_path)
        selected = geometry(asset_root() / PRODUCT_DIRECTORY / info["file"])
        np.testing.assert_allclose(original[0], selected[0], rtol=0, atol=1e-7)
        np.testing.assert_array_equal(original[1], selected[1])
        for material in selected[2]:
            assert material["pbrMetallicRoughness"]["metallicFactor"] == 0
        info = product_manifest()["assets"][name]
        if name == "water":
            assert info["retexture"]["model"] == "v3.5-20260815"
            assert info["retexture"]["surface_geometry_matches_p2"]
        if name == "milk":
            assert not info["postprocess"][
                "milk_original_print_restored_on_verified_identical_uvs"
            ]
            assert (
                info["geometry_source_sha256"]
                == hashlib.sha256(original_path.read_bytes()).hexdigest()
            )


def test_visual_loader_keeps_authored_normals_through_scale_and_rotation():
    import trimesh
    from scipy.spatial.transform import Rotation

    from sim_exam.core.assets import geometry_mesh

    path = PRODUCT_DIRECTORY + "/milk/model.glb"
    loaded = trimesh.load(asset_root() / path, force="scene", process=False)
    original = next(iter(loaded.geometry.values()))
    rotation = Rotation.from_euler("xyz", [90, 0, 180], degrees=True)
    normals = original.vertex_normals @ rotation.as_matrix().T
    part = dict(
        shape="mesh",
        path=path,
        preserve_vertex_normals=True,
        scale=[0.09] * 3,
        quaternion=rotation.as_quat().tolist(),
    )
    actual = geometry_mesh(part)
    valid = np.linalg.norm(normals, axis=1) > 0.9
    np.testing.assert_allclose(
        actual.vertex_normals[valid], normals[valid], rtol=0, atol=1e-6
    )
