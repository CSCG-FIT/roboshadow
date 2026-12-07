"""Imported contact geometry and collision-free multi-cup shuffle contracts."""

import hashlib

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from sim_exam.core.assets import visual_mesh
from sim_exam.paths import asset_root
from sim_exam.tasks.m2.appearance import contact_manifest
from tests.scene_cache import generate_scene


@pytest.mark.parametrize(
    "name,asset_id",
    [
        ("paper_cup", "e4_identical_cup"),
        ("glass_bowl", "e4_receiving_bowl"),
        ("red_ball", "e4_ball"),
    ],
)
def test_contact_parts_match_visual_and_preserve_cavities(name, asset_id):
    scene = generate_scene("M2", 1, 0)
    asset = scene.assets[asset_id]
    record = contact_manifest(name)
    assert (
        hashlib.sha256((asset_root() / record["source"]).read_bytes()).hexdigest()
        == record["source_sha256"]
    )
    points = np.concatenate([p["vertices"] for p in asset["collision"]])
    bounds = visual_mesh(asset).bounds
    assert np.all(points >= bounds[0] - 1e-7)
    assert np.all(points <= bounds[1] + 1e-7)
    assert record["sampled_collision_surface_distance_m"]["max"] < 0.002
    for point in record["empty_cavity_probes"]:
        assert not any(
            np.max(ConvexHull(p["vertices"]).equations @ np.r_[point, 1]) <= 1e-8
            for p in asset["collision"]
        )
    assert all(ConvexHull(p["vertices"]).volume > 0 for p in asset["collision"])


def test_l3_every_second_swap_moves_two_disjoint_pairs_at_once():
    # Clearance, speed and simultaneous motion of every stage:
    # test_dynamic_task_randomization.
    from sim_exam.tasks.m2 import shuffle_plan

    for seed in range(4):
        stages, _, _ = shuffle_plan(generate_scene("M2", 3, seed))
        assert [len(stage[4]) for stage in stages] == [1, 2] * 3
        for _, _, before, after, pairs, _ in stages:
            moved = sorted(i for pair in pairs for i in pair)
            assert len(set(moved)) == 2 * len(pairs)
            assert np.flatnonzero(np.any(before != after, axis=1)).tolist() == moved
