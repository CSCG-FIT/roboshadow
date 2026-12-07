"""The visible tapered bowl must not retain an invisible full-width foot."""

import hashlib

import trimesh

from sim_exam.core.assets import geometry_mesh
from sim_exam.paths import asset_root
from sim_exam.tasks.d2.common import bowl
from sim_exam.tasks.d4 import bowl_collision, serving_bowl
from tests.geometry import overlap, solid, solids


def test_contact_parts_follow_source_and_keep_cavity_open():
    recipe = bowl_collision()
    assert (
        hashlib.sha256((asset_root() / recipe["source"]).read_bytes()).hexdigest()
        == recipe["source_sha256"]
    )
    parts = serving_bowl("dish")["collision"]
    assert len(parts) == 73
    for part in parts:
        mesh = geometry_mesh(part)
        assert mesh.is_watertight and mesh.is_convex
    old = solids(bowl("old"))
    new = solids(serving_bowl("new"))
    # A 2 mm test volume at the old cylindrical wall lies well outside the
    # visible tapered foot. A second volume on the real ceramic still collides.
    for position, expected_old, expected_new in [
        ([0.048, 0, -0.014], True, False),
        ([0.032, 0, -0.014], False, True),
        ([0, 0, 0], False, False),
        ([0, 0, -0.018], True, True),
    ]:
        cube = trimesh.creation.box(extents=[0.002] * 3)
        cube.apply_translation(position)
        probe = solid(cube.vertices)
        assert any(overlap(h, probe) for h in old) == expected_old
        assert any(overlap(h, probe) for h in new) == expected_new
