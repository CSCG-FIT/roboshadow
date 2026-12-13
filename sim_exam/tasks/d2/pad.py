"""Natural cork landing coaster, sized to contain the whole goblet."""

import json

from sim_exam.core.scene import primitive_asset
from sim_exam.paths import asset_root

DIRECTORY = "tasks/e1/cork-pad-v2"


def pad_asset():
    manifest = json.loads((asset_root() / DIRECTORY / "manifest.json").read_text())
    path = f"{DIRECTORY}/visual.glb"
    return primitive_asset(
        "e1_pad",
        manifest["size_m"],
        "#ad8459",
        visual=[
            {
                "shape": "mesh",
                "path": path,
                "mesh_sha256": manifest["files"]["visual.glb"]["sha256"],
                "preserve_material": True,
                "preserve_vertex_normals": True,
            }
        ],
        preserve_material=True,
        provenance={
            "revision": manifest["revision"],
            "manifest": f"{DIRECTORY}/manifest.json",
            "source": manifest["provenance"],
        },
        visual_collision_alignment=manifest["collision_note"],
    )
