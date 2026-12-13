"""Glossy ABS visuals for P3 bricks; physics keeps the two authored boxes.

The GLBs are produced by ``scripts/assets/prepare-b3-appearance.py``: bevelled
brick bodies and chamfered studs with a non-metallic, low-roughness clear-coat
material. Visuals are inset from the collision boxes, never larger.
"""

import json

from sim_exam.core.scene import canonical_hash
from sim_exam.paths import asset_root

REVISION = "b3-abs-v1"
FOLDER = f"tasks/b3/{REVISION}"
# Moulded ABS: glossy, slightly softer highlights from a thin clear coat.
MATERIAL = {
    "roughness": 0.26,
    "ior": 1.54,
    "clearcoat": 0.35,
    "clearcoat_roughness": 0.12,
}
MATERIAL_EXTENSIONS = {
    "KHR_materials_clearcoat": {
        "clearcoatFactor": MATERIAL["clearcoat"],
        "clearcoatRoughnessFactor": MATERIAL["clearcoat_roughness"],
    },
    "KHR_materials_ior": {"ior": MATERIAL["ior"]},
}


def glb_name(asset):
    return (
        canonical_hash(
            {
                "revision": REVISION,
                "visual": asset.get("visual_source", asset["visual"]),
                "color": asset["color"],
                "brick": asset["brick"],
                "material": MATERIAL,
                **(
                    {"corner_markers": asset["corner_markers"]}
                    if "corner_markers" in asset
                    else {}
                ),
            }
        )[:20]
        + ".glb"
    )


def apply_appearance(scene):
    manifest_path = asset_root() / FOLDER / "manifest.json"
    records = (
        json.loads(manifest_path.read_text())["assets"]
        if manifest_path.exists()
        else {}
    )
    for body in scene.bodies:
        if not ({"b3_brick", "b3_baseplate"} & set(body["tags"])):
            continue
        asset = scene.assets[body["asset_id"]]
        if "visual_source" in asset:
            continue
        name = glb_name(asset)
        path = f"{FOLDER}/{name}"
        asset["visual_source"] = asset["visual"]
        asset["visual"] = [
            {
                "shape": "mesh",
                "path": path,
                "preserve_material": True,
            }
        ]
        asset["preserve_material"] = True
        if "corner_markers" in asset:
            # The CPU reference renderer samples descriptor textures, while
            # PBR cameras read the same image embedded in the GLB.
            asset["texture"] = {"image": f"{FOLDER}/{name[:-4]}.png"}
        asset["material_extensions"] = MATERIAL_EXTENSIONS
        asset["provenance"] = {
            "geometry": asset["provenance"],
            "appearance": {
                "revision": REVISION,
                "manifest": f"{FOLDER}/manifest.json",
                "sha256": records.get(name, {}).get("sha256"),
                "material": "glossy ABS with fixed 2x2 corner marks"
                if "corner_markers" in asset
                else "procedural glossy ABS (no texture)",
                "physics": "Authored two-box collision; visual edges bevel inward",
            },
        }
