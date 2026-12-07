"""Fit hollow convex E4 contact patches to the imported visual surfaces.

Asset tooling: uv run --no-project --with trimesh --with scipy --with pillow
--with rtree python scripts/assets/prepare-e4-contact-assets.py
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
ASSETS = ASSETS / "tasks/e4"


def clip(mesh, origin, normal):
    """Clip triangles without extrapolating nearly coplanar edge intersections."""
    triangles = mesh.triangles
    distances = (triangles - origin) @ np.asarray(normal)
    inside = distances >= 0
    retained = list(triangles[np.all(inside, axis=1)])
    crossing = np.any(inside, axis=1) & ~np.all(inside, axis=1)
    for tri, distance in zip(triangles[crossing], distances[crossing]):
        polygon = []
        for i in range(3):
            j = (i + 1) % 3
            if distance[i] >= 0:
                polygon.append(tri[i])
            if (distance[i] >= 0) != (distance[j] >= 0):
                t = np.clip(distance[i] / (distance[i] - distance[j]), 0, 1)
                polygon.append(tri[i] + t * (tri[j] - tri[i]))
        retained.extend(
            [polygon[0], polygon[i], polygon[i + 1]] for i in range(1, len(polygon) - 1)
        )
    vertices = np.asarray(retained).reshape(-1, 3)
    return trimesh.Trimesh(
        vertices=vertices, faces=np.arange(len(vertices)).reshape(-1, 3), process=False
    )


def hull_part(mesh):
    vertices = np.unique(np.round(mesh.vertices, 12), axis=0)
    if len(vertices) < 4:
        return None
    # Solid meshes are unnecessary for input: use their sampled surface hull.
    if np.linalg.matrix_rank(vertices - vertices.mean(axis=0), tol=1e-9) < 3:
        return None
    indices = ConvexHull(vertices).vertices
    vertices = vertices[indices]
    hull = ConvexHull(vertices)
    faces = hull.simplices.copy()
    normals = np.cross(
        vertices[faces[:, 1]] - vertices[faces[:, 0]],
        vertices[faces[:, 2]] - vertices[faces[:, 0]],
    )
    flipped = np.sum(normals * hull.equations[:, :3], axis=1) < 0
    faces[flipped] = faces[flipped, ::-1]
    return dict(shape="convex", vertices=vertices.tolist(), faces=faces.tolist())


def prepare(name, size, offset, edges, *, floor=None):
    source = ASSETS / name / "visual.glb"
    mesh = trimesh.load(source, force="mesh", process=False)
    mesh.apply_scale(size)
    mesh.apply_translation(offset)
    parts = []
    if floor is not None:
        parts.append(hull_part(clip(mesh, [0, 0, floor], [0, 0, -1])))
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = clip(clip(mesh, [0, 0, lo], [0, 0, 1]), [0, 0, hi], [0, 0, -1])
        for angle in np.arange(24) * 2 * np.pi / 24:
            end = angle + 2 * np.pi / 24
            patch = clip(band, [0, 0, 0], [-np.sin(angle), np.cos(angle), 0])
            patch = clip(patch, [0, 0, 0], [np.sin(end), -np.cos(end), 0])
            part = hull_part(patch)
            if part:
                parts.append(part)
    if name == "red_ball":
        # A 128-vertex convex surface preserves the scanned ball's asymmetry.
        vertices = mesh.convex_hull.vertices
        selected = [int(np.argmax(vertices[:, 0]))]
        distance = np.full(len(vertices), np.inf)
        for _ in range(127):
            distance = np.minimum(
                distance, np.sum((vertices - vertices[selected[-1]]) ** 2, axis=1)
            )
            selected.append(int(np.argmax(distance)))
        parts = [hull_part(trimesh.Trimesh(vertices=vertices[selected], process=False))]
    colliders = [
        trimesh.Trimesh(vertices=p["vertices"], faces=p["faces"], process=False)
        for p in parts
    ]
    points = np.concatenate(
        [
            trimesh.sample.sample_surface(m, 120, seed=i)[0]
            for i, m in enumerate(colliders)
        ]
    )
    _, deviations, _ = trimesh.proximity.closest_point(mesh, points)
    vertices = np.concatenate([p["vertices"] for p in parts])
    if not (
        np.all(vertices >= mesh.bounds[0] - 1e-8)
        and np.all(vertices <= mesh.bounds[1] + 1e-8)
    ):
        raise ValueError("Contact clipping extrapolated outside visual bounds")
    if deviations.max() >= 0.002:
        raise ValueError(
            "Contact surface exceeds the 2 mm sampled approximation budget"
        )
    equations = [ConvexHull(p["vertices"]).equations for p in parts]
    probes = {
        "paper_cup": [[0, 0, -0.0275], [0, 0, 0], [0, 0, 0.048]],
        "glass_bowl": [[0, 0, 0], [0, 0, 0.025]],
        "red_ball": [],
    }[name]
    for point in probes:
        assert not any(np.max(e @ np.r_[point, 1]) <= 1e-8 for e in equations), point
    record = dict(
        source=str(source.relative_to(ASSETS)),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        size_m=size,
        offset_m=offset,
        method="convex hulls of visual surfaces clipped into 24 angular sectors and height bands; ball uses 128 surface vertices",
        parts=parts,
        empty_cavity_probes=probes,
        sampled_collision_surface_distance_m={
            "max": float(deviations.max()),
            "p95": float(np.quantile(deviations, 0.95)),
        },
        script="scripts/assets/prepare-e4-contact-assets.py",
    )
    (ASSETS / name / "collision.json").write_text(json.dumps(record, indent=2) + "\n")
    print(name, len(parts), record["sampled_collision_surface_distance_m"])


if __name__ == "__main__":
    prepare(
        "paper_cup",
        [0.07, 0.07, 0.092],
        [0, 0, 0.006],
        [-0.04001, -0.037, 0.0415, 0.0435, 0.05201],
    )
    prepare(
        "glass_bowl",
        [0.14, 0.14, 0.049],
        [0, 0, 0],
        [-0.0215, -0.012, 0, 0.014, 0.02451],
        floor=-0.0215,
    )
    prepare("red_ball", [0.025] * 3, [0, 0, 0], [])
