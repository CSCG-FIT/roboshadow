"""Authored geometry layers retain reference rendering and source invalidation."""

import numpy as np
from PIL import Image

from sim_exam.core.image_recipe import recipe_image
from sim_exam.core.scene import primitive_asset
from sim_exam.core.station import reference_view


def test_reference_layer_renders_geometry_and_rebuilds_changed_source(
    tmp_path, monkeypatch
):
    assets = tmp_path / "assets"
    assets.mkdir()
    monkeypatch.setenv("SIM_EXAM_ASSETS", str(assets))
    monkeypatch.setenv("SIM_EXAM_DATA", str(tmp_path / "data"))
    (assets / "textures").mkdir()
    source = assets / "textures" / "sample.png"
    asset = primitive_asset(
        "plate",
        [0.1, 0.1, 0.01],
        "#ffffff",
        texture={"image": "textures/sample.png"},
        uv_axes=[0, 1],
        uv_scale=[10, -10],
        uv_offset=[0.5, 0.5],
    )
    recipe = {
        "size": [96, 96],
        "background": "#f4eee3",
        "layers": [
            {
                "kind": "reference",
                "xy": [8, 8],
                "size": [80, 80],
                "assets": {"plate": asset},
                "objects": [
                    {
                        "body": "plate",
                        "asset_id": "plate",
                        "position": [0, 0, 0],
                        "quaternion": [0, 0, 0, 1],
                    }
                ],
                "view": {
                    **reference_view(eye=[0, 0, 1], target=[0, 0, 0]),
                    "orthographic_width": 0.15,
                },
            }
        ],
    }
    Image.new("RGB", (8, 8), "#ff0000").save(source)
    red = np.asarray(recipe_image(recipe))
    assert red[48, 48, 0] > 200 and red[48, 48, 2] == 0
    assert tuple(red[0, 0]) == (244, 238, 227)
    Image.new("RGB", (8, 8), "#0000ff").save(source)
    blue = np.asarray(recipe_image(recipe))
    assert blue[48, 48, 2] > 200 and blue[48, 48, 0] == 0
    assert not np.array_equal(red, blue)
