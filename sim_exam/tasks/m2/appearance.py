"""User-supplied M2 visuals with fitted hollow contact patches."""

import json
from functools import lru_cache

from sim_exam.paths import asset_root


@lru_cache(maxsize=3)
def manifest(name):
    return json.loads((asset_root() / f"tasks/e4/{name}/manifest.json").read_text())


@lru_cache(maxsize=3)
def contact_manifest(name):
    return json.loads((asset_root() / f"tasks/e4/{name}/collision.json").read_text())


def apply_appearance(asset, name, size, *, position=(0, 0, 0)):
    path = f"tasks/e4/{name}/visual.glb"
    asset["visual"] = [
        {
            "shape": "mesh",
            "path": path,
            "scale": list(size),
            "position": list(position),
            "preserve_material": True,
            "preserve_vertex_normals": True,
        }
    ]
    asset["preserve_material"] = True
    if name == "glass_bowl":
        asset["material_extensions"] = {
            "KHR_materials_transmission": {"transmissionFactor": 0.95},
            "KHR_materials_ior": {"ior": 1.45},
        }
    contacts = contact_manifest(name)
    if list(size) != contacts["size_m"] or list(position) != contacts["offset_m"]:
        raise ValueError("Rebuild M2 contact assets after changing visual scale/offset")
    asset["collision"] = contacts["parts"]
    asset["provenance"] = {
        "visual": manifest(name),
        "collision": {k: v for k, v in contacts.items() if k != "parts"},
    }
    asset["visual_collision_alignment"] = (
        "Convex patches clipped from the physical-size visual mesh; hollow cup and bowl preserved. "
        "Scanned ball uses a 128-vertex surface hull. See source hash and sampled error audit."
    )
