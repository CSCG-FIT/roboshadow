"""Wood PBR must cover every face without changing any contact geometry."""

import copy
import json
import struct

import numpy as np
import pytest
from PIL import Image

from sim_exam.core.assets import geometry_mesh, visual_mesh
from sim_exam.core.render import render_reference
from sim_exam.core.vulkan import mesh_cache_key, shaded_glb
from sim_exam.tasks import generate_scene
from sim_exam.tasks.common.object_geometry import wooden_box
from sim_exam.tasks.common.wood_appearance import apply_wood_appearance


def test_face_mapping_preserves_solids_and_never_collapses_side_uvs():
    asset = wooden_box("sample", [0.12, 0.03, 0.04], "red")
    before = copy.deepcopy(asset)
    apply_wood_appearance(asset, "red", finish="stain")
    for key in before.keys() - {"texture", "uv_scale", "provenance"}:
        assert asset[key] == before[key]
    original = geometry_mesh(before["visual"][0])
    mesh = visual_mesh(asset)
    np.testing.assert_allclose(mesh.bounds, original.bounds, atol=1e-12)
    assert mesh.area == pytest.approx(original.area)
    # Regression: the former XY projection mapped every vertical triangle
    # onto a line, stretching a single texture row up the entire side.
    uv = mesh.visual.uv[mesh.faces]
    edges = uv[:, 1:] - uv[:, :1]
    area = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]
    assert np.all(np.abs(area) > 1e-6)


@pytest.mark.parametrize(
    "task,level", [("P1", 2), ("P2", 3), ("P4", 1), ("P4", 2), ("P4", 3)]
)
def test_task_material_exports_all_pbr_channels(task, level):
    scene = generate_scene(task, level, 0)
    asset = next(
        a for a in scene.assets.values() if "projection" in a.get("texture", {})
    )
    mesh = visual_mesh(asset)
    material = mesh.visual.material
    for field in ["baseColorTexture", "normalTexture", "metallicRoughnessTexture"]:
        pixels = getattr(material, field)
        assert pixels.size == (1024, 1024)
        setattr(material, field, pixels.resize((8, 8)))
    blob = shaded_glb(mesh)
    length, _ = struct.unpack_from("<II", blob, 12)
    exported = json.loads(blob[20 : 20 + length])["materials"][0]
    assert "normalTexture" in exported
    pbr = exported["pbrMetallicRoughness"]
    assert "baseColorTexture" in pbr and "metallicRoughnessTexture" in pbr
    assert pbr["roughnessFactor"] == 1.0
    assert pbr["metallicFactor"] == 0.0


def test_mesh_cache_invalidates_same_path_texture_replacement(tmp_path, monkeypatch):
    monkeypatch.setenv("SIM_EXAM_ASSETS", str(tmp_path))
    (tmp_path / "textures").mkdir()
    texture = tmp_path / "textures/card.png"
    asset = wooden_box("card", [0.12, 0.09, 0.001], "cream")
    asset["texture"] = {"image": "textures/card.png"}
    Image.new("RGB", (8, 8), "red").save(texture)
    before = mesh_cache_key(asset)
    Image.new("RGB", (8, 8), "blue").save(texture)
    after = mesh_cache_key(asset)
    assert before != after
    Image.new("RGB", (8, 8), "green").save(tmp_path / "textures/unrelated.png")
    assert mesh_cache_key(asset) == after


@pytest.mark.parametrize("level", [1, 2, 3])
def test_p1_reference_view_is_the_printed_pbr_card(level, tmp_path):
    scene = generate_scene("P1", level, 0, variant=0)
    goal = scene.goal
    card_body = next(b for b in scene.bodies if b["id"] == goal["card_body"])
    printed = scene.assets[card_body["asset_id"]]["texture"]["image"]
    assert goal["views"][0]["image"] == printed
    path = render_reference(scene, 0, 0, tmp_path)
    image = Image.open(path)
    assert image.size == (512, 512)
    assert len(image.getcolors(maxcolors=512 * 512)) > 100
