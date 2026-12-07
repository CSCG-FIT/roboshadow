"""S3 visuals: P2 cabinet boards and the per-split object pool.

``contact_assets`` then fits the collision geometry of the same models.
"""

import json
from functools import lru_cache

import numpy as np

from sim_exam.paths import asset_root

DIRECTORY = "tasks/d1/p2-reference-v1"
POOL_DIRECTORY = "tasks/d1/object-pool-v1"


@lru_cache(maxsize=1)
def manifest():
    return json.loads((asset_root() / DIRECTORY / "manifest.json").read_text())


@lru_cache(maxsize=1)
def pool_manifest():
    return json.loads((asset_root() / POOL_DIRECTORY / "manifest.json").read_text())


def pool(category, split):
    """Model names of one category in one split, in a stable order."""
    return sorted(
        name
        for name, info in pool_manifest()["models"].items()
        if info["category"] == category and info["split"] == split
    )


def sample_models(rng, categories, split):
    """Assign pool models to ``categories`` (one entry per body, in order).

    Each category's split pool is shuffled once and dealt in turn, so bodies
    of one category use different models while the pool lasts.
    """
    decks = {}
    models = []
    for category in categories:
        deck = decks.get(category)
        if not deck:
            names = pool(category, split)
            if not names:
                raise ValueError(f"No S3 {split} models for {category}")
            deck = decks[category] = [names[i] for i in rng.permutation(len(names))]
        models.append(deck.pop(0))
    return models


def apply_visuals(scene):
    """Stage physical-size visuals; the contact pass fits bounds and support poses."""
    boards = manifest()["assets"]
    models = pool_manifest()["models"]
    for body in scene.bodies:
        asset = scene.assets[body["asset_id"]]
        if body["id"].startswith("shelf_") and body["id"] in boards:
            info = boards[body["id"]]
            part = {
                "shape": "mesh",
                "path": DIRECTORY + "/" + info["file"],
                "sha256": info["sha256"],
                "preserve_material": True,
                "scale": [0.190 / 0.220, 1, 1],
            }
            visual = {
                "source": "Tripo P2.0 / reference-derived PBR",
                "manifest": DIRECTORY + "/manifest.json",
                "source_asset": info["source_asset"],
                "sha256": info["sha256"],
            }
        elif asset.get("model") in models:
            info = models[asset["model"]]
            bounds = np.asarray(info["visual_bounds"])
            scale = info["scale"]
            part = {
                "shape": "mesh",
                "path": info["visual"],
                "sha256": info["visual_sha256"],
                "preserve_material": True,
                "scale": [scale] * 3,
                "position": [0, 0, float(-asset["size"][2] / 2 - bounds[0, 2] * scale)],
            }
            visual = {
                "manifest": POOL_DIRECTORY + "/manifest.json",
                "model": asset["model"],
                "sha256": info["visual_sha256"],
            }
        else:
            continue
        asset["visual"] = [part]
        asset["preserve_material"] = True
        asset["provenance"] = {"physics": asset.get("provenance"), "visual": visual}
        asset["visual_collision_alignment"] = (
            "Physical-size P2 visual; the following mesh-contact pass supplies fitted collision geometry."
        )
    scene.metadata["asset_status"] = "P2.0 object pool with per-split models"
    scene.metadata["appearance_revision"] = "d1-object-pool-v1"
