"""Build a smooth steel tray and its open, matching compound contact shell."""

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
OUTPUT = ASSETS / "tasks/d2/tray-steel-v3"
CENTERS = {
    "basket_floor": np.array([0, 0, 0.001]),
    "basket_x-1": np.array([-0.106, 0, 0.0225]),
    "basket_x1": np.array([0.106, 0, 0.0225]),
    "basket_y-1": np.array([0, -0.146, 0.0225]),
    "basket_y1": np.array([0, 0.146, 0.0225]),
}


def ring(radius, z, steps):
    points, normals = [], []
    for cx, cy, start in [
        (0.09, 0.13, 0),
        (-0.09, 0.13, 90),
        (-0.09, -0.13, 180),
        (0.09, -0.13, 270),
    ]:
        for angle in np.deg2rad(np.linspace(start, start + 90, steps + 1)):
            normals.append([np.cos(angle), np.sin(angle)])
            points.append([cx + radius * np.cos(angle), cy + radius * np.sin(angle), z])
    return np.asarray(points), np.asarray(normals)


def hull(points):
    p = np.asarray(points)
    m = trimesh.Trimesh(
        vertices=p, faces=ConvexHull(p).simplices, process=False
    ).convex_hull
    return {
        "shape": "convex",
        "vertices": m.vertices.tolist(),
        "faces": m.faces.tolist(),
    }


def side(point):
    if abs(point[0]) - 0.09 >= abs(point[1]) - 0.13:
        return "basket_x1" if point[0] > 0 else "basket_x-1"
    return "basket_y1" if point[1] > 0 else "basket_y-1"


def outer(z):
    if z <= 0.0015:
        return 0.014 + np.sqrt(max(0, 0.0015**2 - (z - 0.0015) ** 2))
    return 0.0155 + (z - 0.0015) * (0.020 - 0.0155) / (0.043 - 0.0015)


def inner(z):
    if z <= 0.005:
        return 0.0095 + np.sqrt(max(0, 0.003**2 - (z - 0.005) ** 2))
    return 0.0125 + (z - 0.005) * (0.017 - 0.0125) / (0.043 - 0.005)


def main():
    profile = []
    for t in np.linspace(0, np.pi / 2, 13):
        profile.append([0.014 + 0.0015 * np.sin(t), 0.0015 * (1 - np.cos(t))])
    profile.append([0.020, 0.043])
    for t in np.linspace(0, np.pi, 33)[1:]:
        profile.append([0.0185 + 0.0015 * np.cos(t), 0.043 + 0.0015 * np.sin(t)])
    profile.append([0.0125, 0.005])
    for t in np.linspace(0, np.pi / 2, 25)[1:]:
        profile.append([0.0095 + 0.003 * np.cos(t), 0.005 - 0.003 * np.sin(t)])
    profile = np.asarray(profile)
    rings, radial = zip(*(ring(r, z, 48) for r, z in profile))
    rings = np.array(rings)
    count = len(rings[0])
    tangents = np.gradient(profile, axis=0)
    normals = []
    for i, (dr, dz) in enumerate(tangents):
        n = np.c_[radial[i] * dz, np.full(count, -dr)]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        normals.append(n)
    normals[0] = np.tile([0, 0, -1], (count, 1))
    normals[-1] = np.tile([0, 0, 1], (count, 1))
    vertices = np.r_[rings.reshape(-1, 3), [[0, 0, 0], [0, 0, 0.002]]]
    normals = np.r_[np.array(normals).reshape(-1, 3), [[0, 0, -1], [0, 0, 1]]]
    faces, assignments = [], []
    for j in range(len(rings) - 1):
        for i in range(count):
            k = (i + 1) % count
            pair = [
                [j * count + i, j * count + k, (j + 1) * count + i],
                [j * count + k, (j + 1) * count + k, (j + 1) * count + i],
            ]
            for face in pair:
                faces.append(face)
                assignments.append(side(vertices[face].mean(0)))
    for i in range(count):
        k = (i + 1) % count
        faces.extend(
            [
                [k, i, len(vertices) - 2],
                [
                    (len(rings) - 1) * count + i,
                    (len(rings) - 1) * count + k,
                    len(vertices) - 1,
                ],
            ]
        )
        assignments.extend(["basket_floor", "basket_floor"])
    faces = np.asarray(faces)
    assignments = np.asarray(assignments)
    # Orient every triangle toward its authored surface normal.
    tri = vertices[faces]
    crosses = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = np.einsum("ij,ij->i", crosses, normals[faces].mean(1)) < 0
    faces[flip] = faces[flip][:, ::-1]

    # One floor and separate radial sectors keep the tray mouth empty.
    contacts = {name: [] for name in CENTERS}
    floor = hull(np.r_[ring(0.014, 0, 12)[0], ring(0.014, 0.002, 12)[0]])
    contacts["basket_floor"].append(floor)
    bands = []
    bands.append(
        [(r, z) for r, z in profile[:13]] + [(outer(0.002), 0.002), (0.0095, 0.002)]
    )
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
            name = side(pts.mean(0))
            contacts[name].append(hull(pts))

    # Subtle brushed steel; no broad bump pattern on the flat floor.
    rng = np.random.default_rng(39)
    grain = rng.normal(0, 1, (256, 1))
    rough = np.clip(0.32 + grain * 0.006, 0.30, 0.34) * np.ones((1, 256))
    packed = np.full((256, 256, 3), 255, np.uint8)
    packed[:, :, 1] = np.rint(rough * 255).astype(np.uint8)
    material = trimesh.visual.material.PBRMaterial(
        name="Satin brushed stainless steel",
        baseColorTexture=Image.new("RGB", (8, 8), (195, 198, 201)),
        metallicRoughnessTexture=Image.fromarray(packed),
        metallicFactor=1.0,
        roughnessFactor=1.0,
        baseColorFactor=[255] * 4,
        doubleSided=False,
    )
    OUTPUT.mkdir(parents=True, exist_ok=False)
    catalog = {}
    for name, origin in CENTERS.items():
        selected = faces[assignments == name]
        mesh = trimesh.Trimesh(
            vertices=(vertices[selected] - origin).reshape(-1, 3),
            faces=np.arange(len(selected) * 3).reshape(-1, 3),
            vertex_normals=normals[selected].reshape(-1, 3),
            process=False,
        )
        # Metric projected UVs are used only by the very subtle roughness grain.
        uv = vertices[selected].reshape(-1, 3)[:, :2] / 0.06
        mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=material)
        path = OUTPUT / f"{name}.glb"
        mesh.export(path)
        local = []
        for part in contacts[name]:
            local.append(
                {**part, "vertices": (np.asarray(part["vertices"]) - origin).tolist()}
            )
        points = np.concatenate([np.asarray(p["vertices"]) for p in local])
        bounds = [points.min(0).tolist(), points.max(0).tolist()]
        catalog[name] = {
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "center": origin.tolist(),
            "size_m": np.ptp(points, axis=0).tolist(),
            "bounds": bounds,
            "preserve_vertex_normals": True,
            "collision": local,
            "faces": len(mesh.faces),
        }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(
            {
                "revision": "d2-tray-steel-v3",
                "source": "Project-authored smooth steel tray; shared profile drives visuals and compound contact shell",
                "size_m": [0.22, 0.30, 0.0445],
                "floor_top_m": 0.002,
                "inner_floor_half_size_m": [0.0995, 0.1395],
                "material": {
                    "metallic": 1.0,
                    "roughness_mean": 0.32,
                    "estimated": True,
                },
                "visual_corner_segments": 48,
                "collision_corner_segments": 8,
                "assets": catalog,
            },
            indent=2,
        )
        + "\n"
    )
    print({n: len(a["collision"]) for n, a in catalog.items()})


if __name__ == "__main__":
    main()
