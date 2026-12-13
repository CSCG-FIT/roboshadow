"""Photographed satin wood shared by construction bricks and wooden puzzles."""

import numpy as np

from sim_exam.core.scene import canonical_hash

FOLDER = "common/wood-pbr"


def apply_wood_appearance(asset, color, *, finish, image=None):
    """Bind appearance only; authored solids, mass and contact properties stay intact.

    ``image`` replaces the shared base-colour map, for a task's own paint
    colour made with the same finish (normal and roughness stay shared).
    """
    split = asset["pool"]
    folder = f"{FOLDER}/{split}/{finish}"
    digest = bytes.fromhex(canonical_hash(asset["id"]))
    offset = 0.5 + (np.asarray(list(digest[:2])) / 255 - 0.5) * 0.12
    asset["texture"] = {
        "image": image or f"{folder}/{color}.png",
        "normal_map": f"{folder}/normal.png",
        "metallic_roughness": f"{folder}/metallic-roughness.png",
        "roughness": 1.0,
        "projection": {
            "mode": "box",
            "grain_axis": int(np.argmax(asset["size"])),
            "tile_m": [0.30, 0.45],
            "offset": offset.tolist(),
        },
    }
    asset.pop("uv_scale", None)
    asset["provenance"]["appearance"] = {
        "manifest": f"{FOLDER}/manifest.json",
        "finish": finish,
        "geometry_displacement_m": 0.0,
    }
    return asset
