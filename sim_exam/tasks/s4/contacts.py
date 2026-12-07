"""S4 contact geometry compiled from its installed product and tray surfaces."""

import hashlib
import json
from functools import lru_cache

import numpy as np

from sim_exam.core.scene import add_body, primitive_asset
from sim_exam.core.station import TABLE_TOP_Z
from sim_exam.paths import asset_root

PRODUCT_CONTACTS = "tasks/d2/contacts-v8"
TRAY_CONTACTS = "tasks/d2/tray-steel-v3"


@lru_cache(maxsize=1)
def product_catalog():
    root = asset_root() / PRODUCT_CONTACTS
    manifest = json.loads((root / "manifest.json").read_text())
    result = {}
    for sku, info in manifest["assets"].items():
        raw = (root / info["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != info["sha256"]:
            raise ValueError(f"Changed S4 product contacts: {sku}")
        result[sku] = json.loads(raw)
    return result


@lru_cache(maxsize=1)
def metal_tray():
    return json.loads((asset_root() / TRAY_CONTACTS / "manifest.json").read_text())


def fit_products(scene):
    for body in scene.bodies:
        asset = scene.assets[body["asset_id"]]
        if "sku" not in asset:
            continue
        info = product_catalog()[asset["sku"]]
        asset.update(
            visual_fit_size=list(info["nominal_fit_size"]),
            size=list(info["size"]),
            bounds=info["bounds"],
            collision=info["collision"],
            center_of_mass=info["center_of_mass"],
            contact_approximation={
                "method": info["method"],
                "support_plane_tolerance_m": info.get("support_plane_tolerance_m", 0),
                "support_patch_height_m": info.get("support_patch_height_m", 0),
            },
            inertia=(
                np.asarray(info["inertia_per_unit_mass"]) * asset["mass"]
            ).tolist(),
            provenance={
                "kind": "visual_mesh_height_band_convex_contacts",
                "catalog": PRODUCT_CONTACTS,
            },
        )
        body["center_of_mass"] = list(info["center_of_mass"])


def add_metal_tray(scene, xy):
    info = metal_tray()
    for name, part in info["assets"].items():
        position = (np.array([*xy, TABLE_TOP_Z]) + part["center"]).tolist()
        asset = primitive_asset(
            name,
            part["size_m"],
            "#c3c6c9",
            collision=part["collision"],
            bounds=part["bounds"],
            provenance={
                "kind": "profile_matched_contact_shell",
                "catalog": TRAY_CONTACTS,
            },
        )
        add_body(scene, name, asset, position, static=True, tags=["fixture"])
    floor = TABLE_TOP_Z + info["floor_top_m"]
    scene.regions["basket"] = {
        "center": [*xy, floor + 0.075],
        "half_size": [*info["inner_floor_half_size_m"], 0.075],
        "floor_z": floor,
    }


def align_robots(scene):
    for robot in scene.robots:
        # Newton's default 100 mm proximity gap creates thousands of separated
        # contacts for compound fingers. Use the task's actual contact gap.
        robot.setdefault("contact", {})["gap"] = scene.config.get("params", {}).get(
            "contact_gap", 0.0001
        )
