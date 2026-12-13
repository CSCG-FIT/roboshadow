"""Goblet import fidelity, open cavity, stem contacts and physical placement."""

import hashlib
import json
import struct

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from sim_exam.core.assets import visual_mesh
from sim_exam.core.station import TABLE_TOP_Z
from sim_exam.paths import asset_root, source_path
from sim_exam.tasks.d2.cup import DIRECTORY, cup_asset
from tests.scene_cache import generate_scene


@pytest.mark.sources
def test_import_preserves_original_pbr_and_binary_buffers():
    directory = asset_root() / DIRECTORY
    original = source_path(f"{DIRECTORY}/source.glb")
    manifest = json.loads((directory / "manifest.json").read_text())
    documents, chunks = [], []
    for path in (original, directory / "visual.glb"):
        raw = path.read_bytes()
        size = struct.unpack_from("<I", raw, 12)[0]
        documents.append(json.loads(raw[20 : 20 + size]))
        chunks.append(raw[20 + size :])
    assert chunks[0] == chunks[1]
    assert documents[0]["materials"] == documents[1]["materials"]
    assert "CC-BY-4.0" in manifest["attribution"]["license"]
    assert (
        hashlib.sha256(original.read_bytes()).hexdigest() == manifest["source_sha256"]
    )
    for key in ("visual", "collision"):
        info = manifest[key]
        assert (
            hashlib.sha256((directory / info["file"]).read_bytes()).hexdigest()
            == info["sha256"]
        )
    asset = cup_asset()
    mesh = visual_mesh(asset)
    np.testing.assert_allclose(mesh.bounds, asset["bounds"], atol=1e-8)
    assert mesh.extents[2] == pytest.approx(0.1)
    source_size = np.ptp(manifest["normalization"]["source_rotated_bounds"], axis=0)
    np.testing.assert_allclose(
        mesh.extents / source_size, manifest["normalization"]["uniform_scale"]
    )


def test_collision_keeps_cup_open_and_rim_accessible():
    asset = cup_asset()
    manifest = json.loads((asset_root() / DIRECTORY / "manifest.json").read_text())
    hulls = [ConvexHull(part["vertices"]) for part in asset["collision"]]

    def inside(point):
        return any(np.max(hull.equations @ np.r_[point, 1]) <= 1e-8 for hull in hulls)

    vertices = np.concatenate([part["vertices"] for part in asset["collision"]])
    np.testing.assert_allclose(
        [vertices.min(0), vertices.max(0)], asset["bounds"], atol=1e-8
    )
    assert all(hull.volume > 0 for hull in hulls)
    for point in manifest["collision"]["empty_cavity_probes"]:
        assert not inside(point)
    assert inside([0, 0, asset["bounds"][0][2] + 0.001])
    for site in asset["grasp_sites"]:
        point = np.array(site["position"])
        axis = np.array(site["closing_axis"])
        assert inside(point)
        assert 0.002 < site["width_m"] < 0.008
        # One finger fits in the cavity and the other outside the rim.
        for sign in (-1, 1):
            assert not inside(point + sign * axis * site["width_m"] / 2)
            # The authored aperture includes clearance around the thin wall.
            assert inside(point + sign * axis * site["width_m"] / 4)
    assert manifest["collision"]["sampled_side_surface_deviation_m"]["max"] < 0.002
    assert np.all(np.linalg.eigvalsh(asset["inertia"]) > 0)


@pytest.mark.parametrize("level", [1, 2, 3])
def test_all_levels_use_same_dynamic_cup_resting_above_tray(level):
    scene = generate_scene("D2", level, 0)
    body = next(b for b in scene.bodies if b["id"] == "toy")
    asset = scene.assets[body["asset_id"]]
    assert asset == cup_asset()
    assert not body["static"] and not body["kinematic"]
    assert "pinch the rim" in scene.goal["instruction"]
    support = TABLE_TOP_Z + scene.metadata["cart_support_above_table_m"]
    assert body["position"][2] + asset["bounds"][0][2] - support == pytest.approx(0.001)
    target = scene.goal["targets"][0]
    assert target["position"][2] + asset["bounds"][0][2] == pytest.approx(
        TABLE_TOP_Z + 0.004
    )
