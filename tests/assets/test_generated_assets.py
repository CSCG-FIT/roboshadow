"""Generated visuals retain their UV/PBR and never replace task collision geometry."""

import copy
import json
import struct

import numpy as np
import pytest

from sim_exam.core.assets import visual_mesh
from sim_exam.core.scene import primitive_asset
from sim_exam.core.vulkan import shaded_glb
from sim_exam.tasks.common.generated_assets import (
    apply_generated_visual,
    generated_manifest,
)


def test_representative_materials_and_collision_separation():
    for name in ["salmon_nigiri", "tuna_nigiri", "steamed_bun", "strawberry"]:
        authored = primitive_asset("fixture", [0.05, 0.05, 0.08], "#ffffff")
        before = copy.deepcopy(authored)
        generated = apply_generated_visual(authored, name)
        assert authored == before
        assert generated["collision"] == authored["collision"]
        assert generated["mass"] == authored["mass"]
        mesh = visual_mesh(generated)
        assert mesh.visual.kind == "texture"
        assert len(mesh.visual.uv) == len(mesh.vertices)
        for field in ["baseColorTexture", "normalTexture", "metallicRoughnessTexture"]:
            assert getattr(mesh.visual.material, field) is not None
        assert generated_manifest(name)["source"]["model"] == "P2-20260801"
        assert np.isfinite(mesh.vertices).all()


def test_offline_export_keeps_generated_pbr():
    asset = apply_generated_visual(
        primitive_asset("fixture", [0.05, 0.05, 0.08], "#ff0000"), "salmon_nigiri"
    )
    # Shrink maps for this serialization regression without modifying cached sources.
    mesh = visual_mesh(asset)
    for field in ["baseColorTexture", "normalTexture", "metallicRoughnessTexture"]:
        setattr(
            mesh.visual.material,
            field,
            getattr(mesh.visual.material, field).resize((8, 8)),
        )
    blob = shaded_glb(mesh)
    length, _ = struct.unpack_from("<II", blob, 12)
    material = json.loads(blob[20 : 20 + length])["materials"][0]
    assert "baseColorTexture" in material["pbrMetallicRoughness"]
    assert "metallicRoughnessTexture" in material["pbrMetallicRoughness"]
    assert "normalTexture" in material


@pytest.mark.parametrize("level", [1, 2, 3])
def test_d4_generated_props_keep_dimensions_and_opaque_materials(level):
    from sim_exam.tasks import generate_scene
    from sim_exam.tasks.d4 import serving_bowl

    scene = generate_scene("D4", level, 0)
    bodies = [
        b for b in scene.bodies if b["id"].startswith("bowl_") or b["id"] == "turntable"
    ]
    assert len(bodies) == 9
    for body in bodies:
        asset = scene.assets[body["asset_id"]]
        is_bowl = body["id"].startswith("bowl_")
        authored = (
            serving_bowl(asset["id"])
            if is_bowl
            else primitive_asset(
                asset["id"],
                [0.40, 0.40, 0.025],
                "#a47d50",
                shape="cylinder",
                mass=1,
                friction=0.9,
            )
        )
        assert asset["collision"] == authored["collision"]
        assert asset["mass"] == authored["mass"]
        assert asset["size"] == authored["size"]
        mesh = visual_mesh(asset)
        assert mesh.visual.kind == "texture"
        if is_bowl:
            # Smooth lathed porcelain over the Tripo bowl's fitted collision:
            # the Tripo mesh's creases reach 37 degrees at the 99th percentile.
            assert asset["visual"][0]["path"] == "tasks/e3/porcelain-bowl/visual.glb"
            assert np.allclose(mesh.extents, asset["size"], atol=0.0005)
            solid = (mesh.area_faces[mesh.face_adjacency] > 1e-10).all(1)
            creases = np.degrees(mesh.face_adjacency_angles[solid])
            assert np.percentile(creases, 99) < 10
            fields = ("baseColorTexture", "metallicRoughnessTexture")
        else:
            assert asset["visual"][0]["path"].endswith(
                "/e3_wooden_turntable/visual.glb"
            )
            assert mesh.visual.material.alphaMode == "OPAQUE"
            assert len(mesh.faces) <= 2000
            assert np.allclose(mesh.extents, asset["size"], atol=1e-6)
            fields = ("baseColorTexture", "normalTexture", "metallicRoughnessTexture")
        for field in fields:
            assert getattr(mesh.visual.material, field) is not None
