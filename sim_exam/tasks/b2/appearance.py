"""Metal finishes for the authored B2 frames, fasteners and assembly fixtures."""

import json

from sim_exam.core.scene import canonical_hash
from sim_exam.paths import asset_path

FOLDER = "tasks/b2/metal-appearance"


def apply_appearance(scene, materials):
    manifest = asset_path(f"{FOLDER}/manifest.json")
    records = json.loads(manifest.read_text())["assets"] if manifest.is_file() else {}
    for asset in scene.assets.values():
        identity = asset["id"]
        if not identity.startswith(("b2-", "b2_")) or identity == "b2-seat":
            continue
        finish = (
            "fastener"
            if identity == "b2-bolt"
            else "fixture"
            if identity.startswith("b2_")
            else "frame"
        )
        asset["visual_source"] = asset["visual"]
        asset["appearance_materials"] = {
            "metal": materials[finish],
            "pad": materials["pad"],
        }
        key = canonical_hash(
            {
                "visual": asset["visual_source"],
                "materials": asset["appearance_materials"],
            }
        )[:20]
        asset["visual"] = [
            {
                "shape": "mesh",
                "path": f"{FOLDER}/{key}.glb",
                "preserve_material": True,
            }
        ]
        asset["preserve_material"] = True
        asset["appearance_source"] = f"{FOLDER}/manifest.json"
        asset["appearance_sha256"] = records.get(f"{key}.glb", {}).get("sha256")
