"""The R1-R9 V100 sponge covers the whole inner finger face and is visual only."""

import hashlib
import json

import numpy as np
import pytest
import trimesh

from sim_exam.paths import asset_root
from sim_exam.tasks.common.real_replay import FOAM_PADS


def manifest():
    return json.loads((asset_root() / FOAM_PADS).read_text())


def test_files_match_the_manifest_and_carry_a_dark_textured_material():
    data = manifest()
    root = (asset_root() / FOAM_PADS).parent
    for name, entry in data["files"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == entry["sha256"]
    assert all("collision" not in link for link in data["links"].values())
    assert data["fingers_checked"] == 36
    mesh = trimesh.load(root / "pad.glb", force="mesh", process=False)
    material = mesh.visual.material
    assert material.metallicFactor == 0
    color = np.asarray(material.baseColorTexture)
    assert color.max() < 80 and color.std() > 2
    assert np.asarray(material.normalTexture)[..., :2].std() > 1


def test_sheet_covers_the_white_tip_face_and_follows_the_receding_face():
    data = manifest()
    root = asset_root()
    pad = trimesh.load(root / data["links"]["link7"]["visual"]["path"], force="mesh")
    thickness = data["thickness_m"]
    white, body = (
        trimesh.load(root / source["path"], force="mesh", process=False)
        for source in data["finger_sources"][-1:] + data["finger_sources"][1:2]
    )
    # Every corner of the white face lies on a station row of the sheet (the
    # tip row sits 0.1 um inside the edge, where the slicing plane is unique),
    # inside its outline, under the gap-side surface one thickness away.
    for x, y, z in white.vertices[np.unique(white.faces)]:
        row = pad.vertices[np.isclose(pad.vertices[:, 1], y, atol=2e-7)]
        assert len(row)
        assert np.abs(row[:, 0]).max() >= abs(x) - 1e-7
        assert row[:, 2].min() == pytest.approx(z - thickness, abs=1e-7)
    # Behind the white face the black inner face recedes by 2 mm; the sheet
    # stays one thickness in front of it, to the configured length.
    # GLB positions are float32.
    assert pad.bounds[0][1] == pytest.approx(-data["cover_from_tip_m"], abs=1e-7)
    rows = pad.vertices[pad.vertices[:, 1] < -0.04]
    assert rows[:, 2].min() == pytest.approx(0.002 - thickness, abs=1e-6)
    assert body.bounds[1][0] >= pad.bounds[1][0] - 1e-6
    assert data["covered_area_m2"] > 8 * white.area
