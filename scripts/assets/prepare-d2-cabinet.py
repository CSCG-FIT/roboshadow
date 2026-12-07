"""Build D2's dimensioned beveled cabinet with CC0 wood PBR maps.

Run with .venv-sim/bin/python. Visual panels remain inside existing colliders.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
SOURCE = ASSETS / "render/offline-materials/source/wood_table_001"
OUTPUT = ASSETS / "tasks/d2/cabinet-v1"
PANELS = {
    **{f"shelf_floor_{i}": (0.22, 0.50, 0.018) for i in range(3)},
    **{f"shelf_side_{i}": (0.22, 0.018, 0.376) for i in range(2)},
    "shelf_back": (0.018, 0.50, 0.376),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel(size, index, material):
    radius = 0.0012
    half = np.asarray(size) / 2 - radius
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=radius)
    points = np.concatenate(
        [
            sphere.vertices + half * (np.asarray(sign) * 2 - 1)
            for sign in np.ndindex(2, 2, 2)
        ]
    )
    mesh = trimesh.convex.convex_hull(points)
    # Split corners for stable tangent frames and crisp, planar board faces.
    vertices = mesh.triangles.reshape(-1, 3)
    uv = []
    grain = 1 if size[2] < 0.02 else 2
    for tri, normal in zip(mesh.triangles, mesh.face_normals):
        axes = [a for a in range(3) if a != np.argmax(abs(normal))]
        if grain in axes:
            axes = [a for a in axes if a != grain] + [grain]
        uv.extend(tri[:, axes] / 1.5 + [0.13 * index, 0.19 * index])
    result = trimesh.Trimesh(
        vertices=vertices,
        faces=np.arange(len(vertices)).reshape(-1, 3),
        vertex_normals=np.repeat(mesh.face_normals, 3, axis=0),
        process=False,
    )
    result.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.asarray(uv), material=material
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = json.loads((SOURCE / "provenance.json").read_text())
    for info in provenance["maps"]:
        if sha(SOURCE / info["file"]) != info["sha256"]:
            raise ValueError("Source texture hash mismatch: " + info["file"])
    color = Image.open(SOURCE / "wood_table_001_diff_2k.jpg").convert("RGB")
    normal = (
        Image.open(SOURCE / "wood_table_001_nor_gl_2k.png")
        .convert("RGB")
        .resize((1024, 1024), Image.Resampling.LANCZOS)
    )
    rough = np.asarray(
        Image.open(SOURCE / "wood_table_001_rough_2k.png")
        .convert("L")
        .resize((1024, 1024)),
        dtype=float,
    )
    # Satin clearcoat roughness estimate, retaining source grain variation.
    rough = np.clip(rough / 255 * 0.24 + 0.32, 0, 1)
    mr = np.zeros((1024, 1024, 3), dtype=np.uint8)
    mr[:, :, 0] = 255
    mr[:, :, 1] = np.rint(rough * 255).astype(np.uint8)
    color.save(args.output / "basecolor.jpg", quality=95)
    normal.save(args.output / "normal.png")
    Image.fromarray(mr).save(args.output / "metallic-roughness.png")
    material = trimesh.visual.material.PBRMaterial(
        name="D2 satin wood",
        baseColorTexture=color,
        normalTexture=normal,
        metallicRoughnessTexture=Image.fromarray(mr),
        metallicFactor=0,
        roughnessFactor=1,
        baseColorFactor=[255, 255, 255, 255],
        alphaMode="OPAQUE",
    )
    assets = {}
    for index, (name, size) in enumerate(PANELS.items()):
        mesh = panel(size, index, material)
        path = args.output / (name + ".glb")
        mesh.export(path)
        assets[name] = dict(
            file=path.name,
            sha256=sha(path),
            bounds=mesh.bounds.tolist(),
            size_m=size,
            faces=len(mesh.faces),
        )
    manifest = dict(
        revision="d2-cabinet-v1",
        geometry="Authored dimensioned panels; 1.2 mm bevels; local Z up, metres",
        source=provenance,
        license="CC0-1.0 (wood textures); project-authored geometry",
        material="Source albedo and OpenGL normal; authored satin roughness, zero metal",
        collision="Unchanged analytic boards; bevels lie inside the colliders",
        assets=assets,
        textures={
            name: sha(args.output / name)
            for name in ["basecolor.jpg", "normal.png", "metallic-roughness.png"]
        },
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
