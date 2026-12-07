"""S3 object pool: per-split models within the cabinet and gripper envelope."""

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from sim_exam.paths import asset_root
from sim_exam.tasks.s3 import CONFIG
from sim_exam.tasks.s3.contact_assets import contact_manifest
from sim_exam.tasks.s3.visuals import pool, pool_manifest
from tests.scene_cache import generate_scene

CATEGORIES = CONFIG["layout"]["categories"]


def models():
    return pool_manifest()["models"]


def test_every_category_has_disjoint_train_and_test_models():
    for category in [*CATEGORIES, "unmatched"]:
        train, test = pool(category, "train"), pool(category, "test")
        assert train and test and not set(train) & set(test), category
    # L2 stages two distinct unmatched items.
    unmatched = max(
        config.get("layout", {}).get("unmatched_items", 0)
        for config in CONFIG["levels"].values()
    )
    for split in ["train", "test"]:
        assert len(pool("unmatched", split)) >= unmatched


def test_pool_models_have_current_collision_within_envelope():
    for name, info in models().items():
        check_model(name, info)


def check_model(name, info):
    assert (asset_root() / info["visual"]).is_file()
    contact = contact_manifest(info["collision"])
    assert contact["source_sha256"] == info["visual_sha256"]
    assert contact["parts"]
    vertices = np.concatenate([p["vertices"] for p in contact["parts"]]) * info["scale"]
    size = np.ptp(vertices, axis=0)
    envelope = pool_manifest()["envelope_m"]
    assert size[2] <= envelope["max_height"] + 1e-6
    assert max(size[:2]) <= envelope["max_footprint"] + 1e-6
    if info["category"] != "unmatched":
        # Stored items fit across the 70 mm Piper gripper (body or handle).
        grasp = [s["width"] * info["scale"] for s in contact["grasp_sites"]]
        assert min([min(size[:2]), *grasp]) <= envelope["max_grasp_width"] + 1e-6
    for part in contact["parts"]:
        assert ConvexHull(part["vertices"]).volume > 0
    for probe in contact["empty_space_probes"]:
        assert not any(
            np.max(ConvexHull(p["vertices"]).equations @ np.r_[probe["point"], 1]) <= 0
            for p in contact["parts"]
        ), (name, probe["name"])
    if info["category"] == "tableware":
        assert [s["name"] for s in contact["grasp_sites"]] == ["handle"]
        assert {p["name"] for p in contact["empty_space_probes"]} >= {
            "cup_interior",
            "handle_hole",
        }
    if info["category"] == "unmatched":
        assert info["color_name"] not in CONFIG["layout"]["color_names"]


@pytest.mark.parametrize("split", ["train", "test"])
@pytest.mark.parametrize("level", [1, 2, 3])
def test_models_are_sampled_per_seed_from_the_split_pool(level, split):
    combinations = set()
    for seed in range(6):
        scene = generate_scene("S3", level, seed, split=split, variant=0)
        again = generate_scene("S3", level, seed, split=split, variant=0)
        assert scene.config["randomization"] == again.config["randomization"]
        chosen = []
        for body in scene.bodies:
            asset = scene.assets[body["asset_id"]]
            if "model" not in asset:
                continue
            info = models()[asset["model"]]
            assert info["split"] == split
            assert info["category"] == asset["category"]
            chosen.append(asset["model"])
        combinations.add(tuple(chosen))
    assert len(combinations) > 1


def test_unmatched_items_share_no_category_or_color_with_examples():
    for seed in range(4):
        scene = generate_scene("S3", 2, seed)
        randomization = scene.config["randomization"]
        unmatched = [
            scene.assets[b["asset_id"]]
            for b in scene.bodies
            if scene.assets[b["asset_id"]].get("category") == "unmatched"
        ]
        assert len(unmatched) == 2
        assert len({a["model"] for a in unmatched}) == 2
        for asset in unmatched:
            assert asset["color_name"] not in randomization["cell_colors"]
            assert asset["category"] not in randomization["cell_categories"]
            # The generated texture is shown, not the procedural primitive.
            assert asset["visual"][0]["shape"] == "mesh"
            assert "surface_material" not in asset and "texture" not in asset
