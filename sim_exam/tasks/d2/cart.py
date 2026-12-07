"""Short, open-tray desktop cart; asset loading stays independent of physics."""

import json

from sim_exam.core.scene import primitive_asset
from sim_exam.paths import asset_root

DIRECTORY = "tasks/e1/low-tray-cart-v2"


def cart_asset():
    manifest = json.loads((asset_root() / DIRECTORY / "manifest.json").read_text())
    collision = json.loads((asset_root() / DIRECTORY / "collision.json").read_text())
    path = f"{DIRECTORY}/{manifest['visual']['file']}"
    asset = primitive_asset(
        "e1_carrier",
        manifest["size_m"],
        "#bca480",
        mass=0.4,
        friction=0.08,
        bounds=manifest["bounds_m"],
        visual=[
            {
                "shape": "mesh",
                "path": path,
                "mesh_sha256": manifest["visual"]["sha256"],
                "preserve_material": True,
                "preserve_vertex_normals": True,
            }
        ],
        collision=collision["parts"],
        preserve_material=True,
        visual_rig=manifest["visual_rig"],
        provenance={
            **manifest["provenance"],
            "revision": manifest["revision"],
            "manifest": f"{DIRECTORY}/manifest.json",
        },
    )
    return asset, manifest
