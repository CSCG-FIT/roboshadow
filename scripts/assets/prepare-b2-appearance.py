"""Bake B2's existing geometry with metallic hardware and colored rubber pads."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sim_exam.core.assets import geometry_mesh  # noqa: E402
from sim_exam.paths import asset_root  # noqa: E402
from sim_exam.tasks import generate_scene  # noqa: E402
from sim_exam.tasks.b2.appearance import FOLDER  # noqa: E402


def linear(color):
    values = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(
        values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4
    )


def main():
    root = asset_root()
    if (root / "RELEASE").exists():
        raise SystemExit("Use assets dev; published assets are read-only")
    destination = root / FOLDER
    destination.mkdir(parents=True, exist_ok=True)
    records = {}
    for level in (1, 2, 3):
        scene = generate_scene("B2", level, 0)
        for asset in scene.assets.values():
            if "appearance_materials" not in asset:
                continue
            path = root / asset["visual"][0]["path"]
            if path.name in records:
                continue
            groups = {}
            for part in asset["visual_source"]:
                is_pad = "color" in part
                material = asset["appearance_materials"]["pad" if is_pad else "metal"]
                color = part["color"] if is_pad else material["color"]
                key = (color, material["metallic"], material["roughness"])
                groups.setdefault(key, []).append(geometry_mesh(part))
            output = trimesh.Scene()
            for index, ((color, metallic, roughness), meshes) in enumerate(
                groups.items()
            ):
                # Physics uses separate convex wall sectors. Their hidden
                # radial seams must not bend visual normals and turn a
                # round metallic tube into a corrugated one.
                mesh = trimesh.boolean.union(meshes, engine="manifold")
                mesh = trimesh.graph.smooth_shade(mesh, angle=np.deg2rad(35))
                mesh.visual = trimesh.visual.TextureVisuals(
                    material=trimesh.visual.material.PBRMaterial(
                        name=f"{asset['id']}-finish-{index}",
                        baseColorFactor=[*linear(color), 1.0],
                        metallicFactor=metallic,
                        roughnessFactor=roughness,
                    )
                )
                output.add_geometry(mesh, node_name=f"finish-{index}")
            blob = trimesh.exchange.gltf.export_glb(output)
            path.write_bytes(blob)
            records[path.name] = {
                "asset": asset["id"],
                "sha256": hashlib.sha256(blob).hexdigest(),
                "materials": asset["appearance_materials"],
            }
    manifest = {
        "generator": "scripts/assets/prepare-b2-appearance.py",
        "recipe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source": "Authored B2 geometry and procedural metallic-roughness materials",
        "physics": "Original collision, mass, inertia and friction retained",
        "assets": records,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {len(records)} B2 metal-finish GLBs: {destination}")


if __name__ == "__main__":
    main()
