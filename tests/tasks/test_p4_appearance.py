"""The felt surface must preserve the real support and remain visible to all cameras."""

import numpy as np
import pytest

from sim_exam.core.assets import visual_mesh
from sim_exam.core.scene import primitive_asset
from sim_exam.tasks.p4.common import MAT_SIZE, mat_asset


@pytest.mark.parametrize("side", ["left", "right"])
def test_felt_visual_keeps_support_and_uses_unclamped_uvs(side):
    asset = mat_asset(side)
    original = primitive_asset(f"b4_mat_{side}", MAT_SIZE, "#6f7d8a", mass=0.2)
    appearance = {
        "visual",
        "preserve_material",
        "provenance",
        "visual_collision_alignment",
    }
    assert {k: v for k, v in asset.items() if k not in appearance} == {
        k: v for k, v in original.items() if k not in appearance
    }
    mesh = visual_mesh(asset)
    np.testing.assert_allclose(
        mesh.bounds, np.array([-0.5, 0.5])[:, None] * MAT_SIZE, atol=1e-7
    )
    # Bake the whole pad into an atlas so no face needs an out-of-range sample.
    assert np.all(mesh.visual.uv >= 0) and np.all(mesh.visual.uv <= 1)
    assert mesh.visual.material.normalTexture is not None
    assert mesh.visual.material.metallicRoughnessTexture is not None
