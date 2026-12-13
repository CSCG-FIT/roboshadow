"""Import the user-supplied E4 props, retaining UVs and recording conversion details."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
SOURCES = {
    "paper_cup": "paper_cup_3d.glb",
    "red_ball": "red_ball.glb",
    "glass_bowl": "glass_bowl..glb",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    for name, filename in SOURCES.items():
        source = args.source / filename
        destination = ASSETS / "tasks/e4" / name
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination / "source.glb")
        # Trimesh packs the ball's two source textures into one UV atlas.
        mesh = trimesh.load(source, force="mesh", process=False)
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler(
            "x", -90 if name == "paper_cup" else 90, degrees=True
        ).as_matrix()
        mesh.apply_transform(transform)
        bounds = mesh.bounds.copy()
        mesh.apply_translation(-bounds.mean(axis=0))
        mesh.apply_scale(1 / np.ptp(bounds, axis=0))
        notes = []
        if name == "glass_bowl":
            # Legacy specular/glossiness conversion otherwise makes glass metallic.
            mesh.visual.material.metallicFactor = 0.0
            mesh.visual.material.alphaMode = "OPAQUE"
            mesh.visual.material.baseColorFactor = [245, 250, 255, 255]
            mesh.visual.material.doubleSided = True
            notes.append(
                "Legacy specular/glossiness converted to metallic/roughness; "
                "Retained roughness; dielectric metallic=0 and neutral glass tint. "
                "Task exports add transmission=0.95 and IOR=1.45; visual approximation."
            )
        elif name == "red_ball":
            notes.append(
                "Two source materials packed into one texture atlas; "
                "source unlit annotation replaced with scene-lit PBR."
            )
        visual = destination / "visual.glb"
        mesh.export(visual)
        manifest = {
            "source": "user attachment",
            "source_filename": filename,
            "source_sha256": digest(source),
            "license": "not provided with attachment; no license inferred",
            "visual_sha256": digest(visual),
            "triangles": len(mesh.faces),
            "normalization": "centered unit bounds, Z-up; cup mouth faces -Z",
            "rotated_source_bounds": bounds.tolist(),
            "material_conversion": notes,
            "script": "scripts/assets/import-e4-props.py",
        }
        (destination / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        )
        print(name, len(mesh.faces), digest(visual))


if __name__ == "__main__":
    main()
