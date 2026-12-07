"""Needle-punched felt mats: irregular fibres, matte PBR and a softened cut rim."""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sim_exam.core.assets import box_texture_mesh  # noqa: E402
from sim_exam.paths import asset_root  # noqa: E402
from sim_exam.tasks.p4.common import MAT_SIZE  # noqa: E402

FOLDER = "tasks/b4/felt"
TILE_M = 0.40
SIZE = 4096


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(values):
    return (values - values.mean()) / max(float(values.std()), 1e-8)


def felt_maps():
    rng = np.random.default_rng(41027)
    fibres = np.full((SIZE, SIZE), 128, np.uint8)
    # Visible surface fibres are 0.3–1.8 mm long; no woven grid. Wrap crossing
    # strands so tiling cannot introduce a straight boundary on the pad.
    for _ in range(320000):
        start = rng.uniform(0, SIZE, 2)
        angle = rng.uniform(0, 2 * np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)])
        end = start + direction * rng.uniform(0.0003, 0.0018) / TILE_M * SIZE
        midpoint = (start + end) / 2 + np.array(
            [-direction[1], direction[0]]
        ) * rng.normal(0, 1.2)
        points = np.rint([start, midpoint, end]).astype(np.int32)
        tone = int(rng.integers(55, 202))
        cv2.polylines(fibres, [points], False, tone, 1, cv2.LINE_AA)
        if np.all(points.min(axis=0) >= 0) and np.all(points.max(axis=0) < SIZE):
            continue
        for dx in (-SIZE, 0, SIZE):
            for dy in (-SIZE, 0, SIZE):
                if dx == dy == 0:
                    continue
                shifted = points + [dx, dy]
                if np.any(shifted.max(axis=0) < 0) or np.any(
                    shifted.min(axis=0) >= SIZE
                ):
                    continue
                cv2.polylines(fibres, [shifted], False, tone, 1, cv2.LINE_AA)
    fibres = normalized(gaussian_filter(fibres.astype(np.float32), 0.45, mode="wrap"))
    fine = normalized(
        gaussian_filter(
            rng.normal(size=(SIZE, SIZE)).astype(np.float32), 0.7, mode="wrap"
        )
    )
    nap = normalized(
        gaussian_filter(
            rng.normal(size=(SIZE, SIZE)).astype(np.float32), 20, mode="wrap"
        )
    )
    variation = np.clip(0.055 * fibres + 0.028 * fine + 0.020 * nap, -0.19, 0.19)
    base = np.array([111, 125, 138]) / 255 * (1 + variation[..., None])
    height = 0.000006 * fibres + 0.000003 * fine + 0.000020 * nap
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / (2 * TILE_M / SIZE)
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / (2 * TILE_M / SIZE)
    normal = np.stack([-dx, dy, np.ones_like(dx)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    roughness = np.clip(0.94 + 0.014 * fine + 0.01 * nap, 0.87, 0.99)
    return {
        "base-color": base,
        "normal": normal * 0.5 + 0.5,
        "metallic-roughness": np.stack(
            [np.ones_like(roughness), roughness, np.zeros_like(roughness)], axis=-1
        ),
    }


def rounded_mat(size):
    width, depth, thickness = size
    radius, bevel = 0.003, 0.0006
    rings = []
    for inset, z in [
        (bevel, -thickness / 2),
        (0, -thickness / 2 + bevel),
        (0, thickness / 2 - bevel),
        (bevel, thickness / 2),
    ]:
        points = []
        r = radius - inset
        for cx, cy, angle in [
            (width / 2 - radius, depth / 2 - radius, 0),
            (-width / 2 + radius, depth / 2 - radius, 90),
            (-width / 2 + radius, -depth / 2 + radius, 180),
            (width / 2 - radius, -depth / 2 + radius, 270),
        ]:
            for theta in np.deg2rad(np.linspace(angle, angle + 90, 13)):
                points.append([cx + r * np.cos(theta), cy + r * np.sin(theta), z])
        rings.append(np.asarray(points))
    n = len(rings[0])
    vertices = np.vstack([*rings, [0, 0, -thickness / 2], [0, 0, thickness / 2]])
    faces = []
    for ring in range(3):
        for i in range(n):
            j = (i + 1) % n
            a, b, c, d = (
                ring * n + i,
                ring * n + j,
                (ring + 1) * n + j,
                (ring + 1) * n + i,
            )
            faces.extend([[a, b, c], [a, c, d]])
    for i in range(n):
        j = (i + 1) % n
        faces.extend([[4 * n, j, i], [4 * n + 1, 3 * n + i, 3 * n + j]])
    mesh = trimesh.Trimesh(vertices, faces)
    mesh.fix_normals()
    return mesh


def main():
    root = asset_root()
    if (root / "RELEASE").exists():
        raise SystemExit("Use assets dev and SIM_EXAM_ASSETS; releases are read-only")
    out = root / FOLDER
    out.mkdir(parents=True, exist_ok=True)
    for name, values in felt_maps().items():
        Image.fromarray(np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)).save(
            out / f"{name}.png"
        )
    # Full-pad UVs fit inside [0, 1] in both the native cameras and Vulkan.
    for side, offset in [("left", [0.48, 0.48]), ("right", [0.52, 0.52])]:
        mesh = box_texture_mesh(
            rounded_mat(MAT_SIZE),
            {
                "image": f"{FOLDER}/base-color.png",
                "normal_map": f"{FOLDER}/normal.png",
                "metallic_roughness": f"{FOLDER}/metallic-roughness.png",
                "roughness": 1.0,
                "projection": {
                    "tile_m": [TILE_M, TILE_M],
                    "grain_axis": 0,
                    "offset": offset,
                },
            },
        )
        mesh.visual.material.name = "Dense needle-punched wool felt"
        mesh.export(out / f"{side}.glb")
    manifest = {
        "generator": "scripts/assets/prepare-b4-felt.py",
        "recipe_sha256": digest(Path(__file__)),
        "source": "Original deterministic procedural nonwoven fibre texture; no external images",
        "seed": 41027,
        "size_m": MAT_SIZE,
        "texture_tile_m": TILE_M,
        "resolution_px": SIZE,
        "normal_convention": "OpenGL +Y",
        "roughness_mean": 0.94,
        "visual_corner_radius_m": 0.003,
        "visual_edge_bevel_m": 0.0006,
        "collision_note": "Original flat 360 x 300 x 4 mm box; rounded visual rim stays inside its bounds; fibres are shading detail, not simulated deformation",
        "files": {
            p.name: digest(p)
            for p in sorted(out.iterdir())
            if p.suffix in {".png", ".glb"}
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
