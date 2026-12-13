"""Randomized assembly tasks preserve geometry and instructions across seeds."""

from itertools import combinations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from shapely.geometry import Polygon

from sim_exam.core.image_recipe import recipe_image
from sim_exam.tasks import generate_scene
from sim_exam.tasks.p1 import catalog_key
from sim_exam.tasks.p1.staging import CATALOG, footprint, pose_catalog
from sim_exam.tasks.p1.templates import templates


@pytest.mark.parametrize("task", ["P1", "P2", "P4"])
@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("split", ["train", "test"])
def test_seeded_assembly_scene_contract(task, level, split):
    physical = set()
    layouts = {}
    for seed in range(8):
        scene = generate_scene(task, level, seed, split=split, variant=0)
        physical.add(scene.scene_hash)
        bodies = [b for b in scene.bodies if "goal_card" not in b["tags"]]
        if task == "P1":
            if level > 1:
                assert CATALOG in scene.asset_files
                catalog = pose_catalog()[str(level)]
                defaults = {e[0]: e[1] for e in templates(level).pile}
                for name, pose in scene.config["randomization"][
                    "staging_poses"
                ].items():
                    kind = next(
                        scene.assets[b["asset_id"]]["shape_name"]
                        for b in bodies
                        if b["id"] == name
                    )
                    assert pose in catalog[catalog_key(name, kind, defaults[name])]
                    source = next(body for body in bodies if body["id"] == name)
                    assert (
                        np.max(
                            np.abs(np.asarray(source["position"][:2]) - pose["xy_m"])
                        )
                        <= 0.01
                    )
            polygons = []
            for body in bodies:
                if "construction_piece" not in body["tags"]:
                    continue
                asset = scene.assets[body["asset_id"]]
                polygons.append(
                    Polygon(
                        footprint(asset, Rotation.from_quat(body["quaternion"]))
                        + body["position"][:2]
                    )
                )
                layouts.setdefault(body["id"], set()).add(
                    tuple(np.round(body["position"][:2], 4))
                )
            assert all(
                a.distance(b) >= 0.006 - 1e-9 for a, b in combinations(polygons, 2)
            )
        elif task == "P2":
            a, b = [g["insertion_order"] for g in scene.goals]
            assert a != b
            assert set(a) == set(b)
            for goal in scene.goals:
                inserts = [
                    c for c in goal["checkpoints"] if c["id"].startswith("insert_")
                ]
                assert all(c["strict_order"] for c in inserts)
                assert all(
                    before["id"] in after["requires"]
                    for before, after in zip(inserts, inserts[1:])
                )
            for shape in ("square", "star") if level == 3 else ():
                assets = {b["id"]: scene.assets[b["asset_id"]] for b in bodies}
                np.testing.assert_allclose(
                    np.asarray(assets[f"oversized_{shape}"]["size"][:2])
                    / assets[f"block_{shape}"]["size"][:2],
                    1.2,
                )
        else:
            assignments = scene.config["randomization"]["piece_colors"]
            assert set(assignments) == {
                b["id"]
                for b in bodies
                if {"puzzle_piece", "puzzle_part"} & set(b["tags"])
            }
            for body in bodies:
                if body["id"] in assignments:
                    assert (
                        scene.assets[body["asset_id"]]["color_name"]
                        == assignments[body["id"]]
                    )
    assert len(physical) == 8
    if task == "P1":
        assert all(len(positions) > 1 for positions in layouts.values())


def test_instruction_recipes_can_be_rebuilt_from_saved_scene_data():
    for task in ("P2", "P4"):
        scene = generate_scene(task, 3, 0, variant=0)
        recipe = scene.goal["views"][-1]["image"]
        image = recipe_image(recipe)
        assert image.size == tuple(recipe["size"])
        assert np.asarray(image).std() > 20
