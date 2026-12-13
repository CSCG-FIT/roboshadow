"""Palette materials must retain their sRGB color and every visual component."""

import json
import struct

import numpy as np
import pytest
import trimesh
from PIL import Image

from sim_exam.core.assets import box_texture_mesh, visual_mesh
from sim_exam.core.scene import primitive_asset
from sim_exam.core.vulkan import shaded_glb


def material_asset():
    asset = primitive_asset(
        "two_parts",
        [0.5, 0.1, 0.1],
        "#808080",
        surface_material={"roughness": 0.31, "metallic": 0.72},
    )
    asset["visual"] = [
        {"shape": "box", "size": [0.1, 0.1, 0.1], "position": [x, 0, 0]}
        for x in (-0.2, 0.2)
    ]
    return asset


def test_surface_palette_exports_linear_float_color():
    data = shaded_glb(visual_mesh(material_asset()))
    length = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20 : 20 + length])
    material = document["materials"][0]["pbrMetallicRoughness"]
    # IEC sRGB neutral 128 maps to this linear-light factor, rather than 128/255.
    np.testing.assert_allclose(
        material["baseColorFactor"], [0.21586050011389926] * 3 + [1], rtol=0, atol=1e-12
    )
    assert material["roughnessFactor"] == 0.31
    assert material["metallicFactor"] == 0.72


def test_surface_override_preserves_both_separated_parts():
    mesh = visual_mesh(material_asset())
    np.testing.assert_allclose(mesh.bounds, [[-0.25, -0.05, -0.05], [0.25, 0.05, 0.05]])
    assert mesh.area == pytest.approx(0.12)


def test_box_projection_does_not_repack_the_replaced_texture(monkeypatch):
    mesh = visual_mesh(material_asset())
    old_image = Image.new("RGB", (64, 64), "red")
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.zeros((len(mesh.vertices), 2)),
        material=trimesh.visual.material.PBRMaterial(baseColorTexture=old_image),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("The replaced texture must not be copied or packed")

    monkeypatch.setattr(old_image, "tobytes", forbidden)
    texture = {
        "image": {"size": [16, 16], "background": "#548775", "layers": []},
        "projection": {"tile_m": [0.1, 0.1], "grain_axis": 1},
    }
    projected = box_texture_mesh(mesh, texture)
    np.testing.assert_allclose(projected.bounds, mesh.bounds)
    assert projected.area == pytest.approx(mesh.area)
    assert np.isfinite(projected.visual.uv).all()
    assert mesh.visual.material.baseColorTexture is old_image
