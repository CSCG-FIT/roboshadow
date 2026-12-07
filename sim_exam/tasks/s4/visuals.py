"""S4 cabinet visuals, independent of physical layout and scoring."""

import json
from functools import lru_cache

import numpy as np

from sim_exam.paths import asset_root

DIRECTORY = "tasks/d2/cabinet-oak-v4"
TRAY_DIRECTORY = "tasks/d2/tray-steel-v3"
PRODUCT_DIRECTORY = "tasks/d2/products-material-v5"


@lru_cache(maxsize=1)
def manifest():
    return json.loads((asset_root() / DIRECTORY / "manifest.json").read_text())


@lru_cache(maxsize=1)
def product_manifest():
    return json.loads((asset_root() / PRODUCT_DIRECTORY / "manifest.json").read_text())


@lru_cache(maxsize=1)
def tray_manifest():
    return json.loads((asset_root() / TRAY_DIRECTORY / "manifest.json").read_text())


def apply_visuals(scene):
    for body in scene.bodies:
        is_tray = body["id"].startswith("basket_")
        catalog = tray_manifest() if is_tray else manifest()
        directory = TRAY_DIRECTORY if is_tray else DIRECTORY
        info = catalog["assets"].get(body["id"])
        if info is None:
            continue
        asset = scene.assets[body["asset_id"]]
        if list(asset["size"]) != list(info["size_m"]):
            raise ValueError("S4 cabinet geometry no longer matches its collider")
        path = directory + "/" + info["file"]
        asset["visual"] = [
            {
                "shape": "mesh",
                "path": path,
                "sha256": info["sha256"],
                "preserve_material": True,
                **(
                    {"preserve_vertex_normals": True}
                    if info.get("preserve_vertex_normals")
                    else {}
                ),
            }
        ]
        asset["preserve_material"] = True
        asset["provenance"] = {
            "physics": asset.get("provenance"),
            "visual": {
                "manifest": directory + "/manifest.json",
                "sha256": info["sha256"],
            },
        }
        asset["visual_collision_alignment"] = (
            "Smooth steel tray and open convex contact shell share one dimensional profile."
            if is_tray
            else "Dimensioned panels inside original colliders; visual-only 1.2 mm bevels."
        )
    scene.metadata["cabinet_appearance_revision"] = manifest()["revision"]
    scene.metadata["tray_appearance_revision"] = tray_manifest()["revision"]


def apply_product_visuals(scene):
    for body in scene.bodies:
        asset = scene.assets[body["asset_id"]]
        if "item" not in body["tags"]:
            continue
        name = asset["sku"].replace(" ", "-")
        info = product_manifest()["assets"][name]
        bounds = np.asarray(info["bounds_z_up"])
        size = np.asarray(asset.get("visual_fit_size", asset["size"]))
        scale = float(np.min(size / (bounds[1] - bounds[0])))
        position = -bounds.mean(axis=0) * scale
        position[2] = -size[2] / 2 - bounds[0, 2] * scale
        path = PRODUCT_DIRECTORY + "/" + info["file"]
        asset["visual"] = [
            {
                "shape": "mesh",
                "path": path,
                "sha256": info["sha256"],
                "preserve_material": True,
                "scale": [scale] * 3,
                "position": position.tolist(),
                "quaternion": info["quaternion_xyzw"],
                "preserve_vertex_normals": bool(info.get("postprocess")),
            }
        ]
        asset["preserve_material"] = True
        asset["provenance"] = {
            "physics": asset.get("provenance"),
            "visual": {
                "manifest": PRODUCT_DIRECTORY + "/manifest.json",
                "source_asset": name,
                "sha256": info["sha256"],
            },
        }
        asset["visual_collision_alignment"] = (
            "P2 surface with reviewed PBR and shading normals, uniformly fit to the original proxy dimensions and bottom-aligned. "
            "Physical contacts follow convex height bands of this same surface, including shoulders, necks and caps."
        )
    scene.metadata["product_appearance_revision"] = product_manifest()["revision"]
