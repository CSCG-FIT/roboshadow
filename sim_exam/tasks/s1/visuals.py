"""User-supplied chess visuals and the piece collision hull derived from them."""

import hashlib
import json
from functools import lru_cache

import numpy as np
import trimesh

from sim_exam.paths import asset_root
from sim_exam.tasks.common.object_geometry import convex

DIRECTORY = "tasks/a3/chinese_chess"


@lru_cache(maxsize=1)
def provenance():
    return json.loads((asset_root() / DIRECTORY / "manifest.json").read_text())


def _path(name):
    path = f"{DIRECTORY}/{name}.glb"
    if not (asset_root() / path).is_file():
        raise FileNotFoundError(f"Import the supplied chess GLB first: {path}")
    return path


@lru_cache(maxsize=64)
def _hull(path, size):
    mesh = trimesh.load(asset_root() / path, force="mesh")
    part = convex(np.round(np.asarray(mesh.vertices) * size, 9))
    del part["friction"]
    return json.dumps(part)


def piece_collision(name, size):
    """Convex hull of the rendered piece at its scene size.

    The GLB is normalized to a unit bounding box (``import-chinese-chess.py``)
    and rendered scaled by ``size``, so its hull spans the same Ø × height as
    the piece. Unlike a straight cylinder it follows the rounded top shoulder
    and the bottom chamfer, so fingers that touch the collider also touch the
    rendered surface.
    """
    return json.loads(_hull(_path(name), tuple(float(s) for s in size)))


def apply_visual(asset, name):
    path = _path(name)
    asset["visual"] = [
        {
            "shape": "mesh",
            "path": path,
            "scale": list(asset["size"]),
            "mesh_sha256": hashlib.sha256(
                (asset_root() / path).read_bytes()
            ).hexdigest(),
            "preserve_material": True,
        }
    ]
    asset["preserve_material"] = True
    asset["visual_provenance"] = {
        "source_sha256": provenance()["source_sha256"],
        "author": provenance()["author"],
        "license": provenance()["license"],
        "derived_asset": name,
    }
    return asset
