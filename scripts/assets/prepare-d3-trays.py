"""Build D3's red reject and green accept trays as coloured anodised metal.

Same rounded profile and open compound contact shell as the D2 steel tray
(scripts/assets/prepare-d2-metal-tray.py), sized for D3's side and front target grids.

uv run --no-project --with trimesh --with scipy --with pillow --with networkx \
  python scripts/assets/prepare-d3-trays.py
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
OUTPUT = ASSETS / "tasks/d3/tray-anodized-v1"
RED, GREEN = (168, 36, 30), (38, 128, 72)
# Outer footprint (x, y). Side trays flank the L3 belt (3 x 2 grid); the small
# front pair sits where both arms reach (2 x 2 grid, mug handles along x).
TRAYS = {
    "reject": {"size": (0.28, 0.30), "color": RED},
    "accepted": {"size": (0.28, 0.30), "color": GREEN},
    "reject_front": {"size": (0.24, 0.19), "color": RED},
    "accepted_front": {"size": (0.24, 0.19), "color": GREEN},
}
CORNER = 0.02  # outer top corner radius, as in D2
ROUGHNESS = 0.30


def outer(z):
    if z <= 0.0015:
        return 0.014 + np.sqrt(max(0, 0.0015**2 - (z - 0.0015) ** 2))
    return 0.0155 + (z - 0.0015) * (0.020 - 0.0155) / (0.043 - 0.0015)


def inner(z):
    if z <= 0.005:
        return 0.0095 + np.sqrt(max(0, 0.003**2 - (z - 0.005) ** 2))
    return 0.0125 + (z - 0.005) * (0.017 - 0.0125) / (0.043 - 0.005)


def build(name, size, color):
    cx, cy = size[0] / 2 - CORNER, size[1] / 2 - CORNER
    centers = {
        f"{name}_floor": np.array([0, 0, 0.001]),
        f"{name}_x-1": np.array([-(cx + 0.016), 0, 0.0225]),
        f"{name}_x1": np.array([cx + 0.016, 0, 0.0225]),
        f"{name}_y-1": np.array([0, -(cy + 0.016), 0.0225]),
        f"{name}_y1": np.array([0, cy + 0.016, 0.0225]),
    }

    def ring(radius, z, steps):
        points, normals = [], []
        for x, y, start in [
            (cx, cy, 0),
            (-cx, cy, 90),
            (-cx, -cy, 180),
            (cx, -cy, 270),
        ]:
            for angle in np.deg2rad(np.linspace(start, start + 90, steps + 1)):
                normals.append([np.cos(angle), np.sin(angle)])
                points.append(
                    [x + radius * np.cos(angle), y + radius * np.sin(angle), z]
                )
        return np.asarray(points), np.asarray(normals)

    def side(point):
        if abs(point[0]) - cx >= abs(point[1]) - cy:
            return f"{name}_x1" if point[0] > 0 else f"{name}_x-1"
        return f"{name}_y1" if point[1] > 0 else f"{name}_y-1"

    def hull(points):
        p = np.asarray(points)
        m = trimesh.Trimesh(p, ConvexHull(p).simplices, process=False).convex_hull
        return {
            "shape": "convex",
            "vertices": m.vertices.tolist(),
            "faces": m.faces.tolist(),
        }

    profile = [
        [0.014 + 0.0015 * np.sin(t), 0.0015 * (1 - np.cos(t))]
        for t in np.linspace(0, np.pi / 2, 13)
    ]
    profile.append([0.020, 0.043])
    profile += [
        [0.0185 + 0.0015 * np.cos(t), 0.043 + 0.0015 * np.sin(t)]
        for t in np.linspace(0, np.pi, 33)[1:]
    ]
    profile.append([0.0125, 0.005])
    profile += [
        [0.0095 + 0.003 * np.cos(t), 0.005 - 0.003 * np.sin(t)]
        for t in np.linspace(0, np.pi / 2, 25)[1:]
    ]
    profile = np.asarray(profile)
    rings, radial = zip(*(ring(r, z, 48) for r, z in profile))
    rings = np.array(rings)
    count = len(rings[0])
    normals = []
    for i, (dr, dz) in enumerate(np.gradient(profile, axis=0)):
        n = np.c_[radial[i] * dz, np.full(count, -dr)]
        normals.append(n / np.linalg.norm(n, axis=1, keepdims=True))
    normals[0] = np.tile([0, 0, -1], (count, 1))
    normals[-1] = np.tile([0, 0, 1], (count, 1))
    vertices = np.r_[rings.reshape(-1, 3), [[0, 0, 0], [0, 0, 0.002]]]
    normals = np.r_[np.array(normals).reshape(-1, 3), [[0, 0, -1], [0, 0, 1]]]
    faces, assignments = [], []
    for j in range(len(rings) - 1):
        for i in range(count):
            k = (i + 1) % count
            for face in (
                [j * count + i, j * count + k, (j + 1) * count + i],
                [j * count + k, (j + 1) * count + k, (j + 1) * count + i],
            ):
                faces.append(face)
                assignments.append(side(vertices[face].mean(0)))
    last = (len(rings) - 1) * count
    for i in range(count):
        k = (i + 1) % count
        faces += [[k, i, len(vertices) - 2], [last + i, last + k, len(vertices) - 1]]
        assignments += [f"{name}_floor"] * 2
    faces, assignments = np.asarray(faces), np.asarray(assignments)
    tri = vertices[faces]
    crosses = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = np.einsum("ij,ij->i", crosses, normals[faces].mean(1)) < 0
    faces[flip] = faces[flip][:, ::-1]

    # One floor and radial wall sectors keep the tray mouth open.
    contacts = {part: [] for part in centers}
    contacts[f"{name}_floor"].append(
        hull(np.r_[ring(0.014, 0, 12)[0], ring(0.014, 0.002, 12)[0]])
    )
    bands = [
        [(r, z) for r, z in profile[:13]] + [(outer(0.002), 0.002), (0.0095, 0.002)]
    ]
    levels = sorted(
        [
            0.002,
            0.005 - 0.003 * np.sin(np.pi / 3),
            0.005 - 0.003 * np.sin(np.pi / 6),
            0.005,
        ]
    )
    for low, high in zip(levels[:-1], levels[1:]):
        bands.append(
            [
                (outer(low), low),
                (outer(high), high),
                (inner(high), high),
                (inner(low), low),
            ]
        )
    bands.append(
        [(outer(0.005), 0.005), (0.020, 0.043), (0.017, 0.043), (inner(0.005), 0.005)]
    )
    bands.append(
        [
            (0.0185 + 0.0015 * np.cos(t), 0.043 + 0.0015 * np.sin(t))
            for t in np.linspace(0, np.pi, 13)
        ]
    )
    for band in bands:
        rr = np.array([ring(r, z, 8)[0] for r, z in band])
        for i in range(rr.shape[1]):
            pts = rr[:, [i, (i + 1) % rr.shape[1]], :].reshape(-1, 3)
            contacts[side(pts.mean(0))].append(hull(pts))

    # Anodised aluminium: coloured metal with a faint brushed roughness grain.
    rng = np.random.default_rng(41)
    grain = rng.normal(0, 1, (256, 1))
    rough = np.clip(
        ROUGHNESS + grain * 0.008, ROUGHNESS - 0.03, ROUGHNESS + 0.03
    ) * np.ones((1, 256))
    packed = np.full((256, 256, 3), 255, np.uint8)
    packed[:, :, 1] = np.rint(rough * 255).astype(np.uint8)
    material = trimesh.visual.material.PBRMaterial(
        name=f"Anodised aluminium ({name})",
        baseColorTexture=Image.new("RGB", (8, 8), color),
        metallicRoughnessTexture=Image.fromarray(packed),
        metallicFactor=1.0,
        roughnessFactor=1.0,
        baseColorFactor=[255] * 4,
        doubleSided=False,
    )
    folder = OUTPUT / name
    folder.mkdir(parents=True, exist_ok=False)
    catalog = {}
    for part, origin in centers.items():
        selected = faces[assignments == part]
        mesh = trimesh.Trimesh(
            vertices=(vertices[selected] - origin).reshape(-1, 3),
            faces=np.arange(len(selected) * 3).reshape(-1, 3),
            vertex_normals=normals[selected].reshape(-1, 3),
            process=False,
        )
        uv = vertices[selected].reshape(-1, 3)[:, :2] / 0.06
        mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=material)
        path = folder / f"{part}.glb"
        mesh.export(path)
        local = [
            {**c, "vertices": (np.asarray(c["vertices"]) - origin).tolist()}
            for c in contacts[part]
        ]
        points = np.concatenate([np.asarray(c["vertices"]) for c in local])
        catalog[part] = {
            "file": f"{name}/{path.name}",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "center": origin.tolist(),
            "size_m": np.ptp(points, axis=0).tolist(),
            "bounds": [points.min(0).tolist(), points.max(0).tolist()],
            "preserve_vertex_normals": True,
            "collision": local,
            "faces": len(mesh.faces),
        }
    return {
        "size_m": [*size, 0.0445],
        "floor_top_m": 0.002,
        "inner_floor_half_size_m": [size[0] / 2 - 0.0105, size[1] / 2 - 0.0105],
        "base_color_srgb": list(color),
        "parts": catalog,
    }


def main():
    trays = {
        name: build(name, spec["size"], spec["color"]) for name, spec in TRAYS.items()
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(
            {
                "revision": "d3-tray-anodized-v1",
                "source": "Project-authored anodised trays; D2 steel-tray profile resized, shared by visuals and compound contact shell",
                "material": {
                    "metallic": 1.0,
                    "roughness_mean": ROUGHNESS,
                    "estimated": True,
                },
                "visual_corner_segments": 48,
                "collision_corner_segments": 8,
                "trays": trays,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        {
            n: sum(len(p["collision"]) for p in t["parts"].values())
            for n, t in trays.items()
        }
    )


if __name__ == "__main__":
    main()
