"""Oiled-walnut tea-bag stand visual for F1 (same footprint as its collision).

Geometry follows the physical holder exactly: a 64 mm x 20 mm open cup (4 mm
floor, 4 mm wall) and two 5 x 12 x 81 mm posts at x = +/-18 mm, with the
origin at the cup's mid-height. Only the round wall replaces the 16 flat
collision staves visually (within 0.4 mm). The photographed CC0 wood maps from
``station/appearance/piece-tray-wood-v1-*`` (Poly Haven
wood_table_001) are toned to a darker walnut; physics is not read or changed.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
SOURCE = ASSETS / "station/appearance/piece-tray-wood-v1"
DEST = ASSETS / "tasks/f1/teabag-v2"
TILE_M = 0.09  # art-directed grain scale on a small turned stand
MAP_PX = 512  # a 64 mm part; larger maps only inflate the web GLB


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def planar_uv(mesh):
    """Per-face planar projection in metres, grain along the longest extent."""
    triangles = mesh.triangles
    normals = mesh.face_normals
    uv = []
    for triangle, normal in zip(triangles, normals):
        grain = np.array([0.0, 0.0, 1.0])
        if abs(normal @ grain) > 0.9:
            grain = np.array([1.0, 0.0, 0.0])
        v = grain - normal * (normal @ grain)
        v /= np.linalg.norm(v)
        u = np.cross(v, normal)
        uv.extend(np.column_stack((triangle @ u, triangle @ v)) / TILE_M + 0.5)
    vertices = triangles.reshape(-1, 3)
    flat = trimesh.Trimesh(
        vertices, np.arange(len(vertices)).reshape(-1, 3), process=False
    )
    return flat, np.asarray(uv)


def geometry():
    ring = trimesh.creation.annulus(r_min=0.028, r_max=0.032, height=0.020, sections=96)
    floor = trimesh.creation.cylinder(radius=0.032, height=0.004, sections=96)
    floor.apply_translation([0, 0, -0.008])
    posts = []
    for x in (-0.018, 0.018):
        post = trimesh.creation.box(extents=[0.005, 0.012, 0.081])
        post.apply_translation([x, 0, 0.0405])
        posts.append(post)
    return trimesh.util.concatenate([ring, floor, *posts])


def main():
    DEST.mkdir(parents=True, exist_ok=True)

    def load(name):
        image = Image.open(f"{SOURCE}-{name}Texture.png").convert("RGB")
        return image.resize((MAP_PX, MAP_PX), Image.Resampling.LANCZOS)

    color = np.asarray(load("baseColor"), float)
    # Walnut: darker, warmer and slightly desaturated relative to the table.
    grey = color.mean(axis=2, keepdims=True)
    # Stretch the grain contrast so it reads on a small part.
    mean = grey.mean()
    grain = mean + 1.6 * (0.85 * color + 0.15 * grey - mean)
    walnut = grain * np.array([0.78, 0.58, 0.42])
    base = Image.fromarray(np.uint8(np.clip(walnut, 0, 255)))
    base.save(DEST / "holder-basecolor.png")
    normal = load("normal")
    normal.save(DEST / "holder-normal.png")
    rough = np.asarray(load("metallicRoughness"), float)
    # Oiled finish: a little rougher than the lacquered tray, still dielectric.
    rough[..., 1] = np.clip(rough[..., 1] * 1.25 + 20, 0, 255)
    rough[..., 2] = 0
    Image.fromarray(np.uint8(rough)).save(DEST / "holder-metallic-roughness.png")
    mesh, uv = planar_uv(geometry())
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.PBRMaterial(
            name="oiled walnut",
            baseColorTexture=base,
            normalTexture=normal,
            metallicRoughnessTexture=Image.open(DEST / "holder-metallic-roughness.png"),
            metallicFactor=1.0,
            roughnessFactor=1.0,
        ),
    )
    (DEST / "holder.glb").write_bytes(mesh.export(file_type="glb"))
    manifest_path = DEST / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    source = json.loads(
        (ASSETS / "station/appearance/piece-tray-wood-v1.json").read_text()
    )
    manifest["holder"] = {
        "script": "scripts/assets/prepare-f1-holder.py",
        "geometry": "64 x 20 mm open cup (4 mm floor/wall), posts 5 x 12 x 81 mm at x=+/-18 mm; origin at cup mid-height",
        "material": "Poly Haven wood_table_001 (CC0-1.0) via piece-tray-wood-v1, toned to walnut; oiled roughness; metallic 0",
        "uv_tile_m": TILE_M,
        "source": source["source"],
    }
    for name in [
        "holder.glb",
        "holder-basecolor.png",
        "holder-normal.png",
        "holder-metallic-roughness.png",
    ]:
        manifest["files"][name] = {"sha256": digest(DEST / name)}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in manifest["files"].items() if k.startswith("holder")},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
