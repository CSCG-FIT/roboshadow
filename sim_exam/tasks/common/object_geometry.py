"""Small deterministic wooden solids shared by the P1 and P2 tasks.

Collision parts are real convex prisms, never filled bounding boxes for holes.
All coordinates are metres. Meshes are serialized into the scene descriptor.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

PALETTE = {
    "red": "#bc5146",
    "orange": "#d68c49",
    "yellow": "#d5b453",
    "green": "#548775",
    "blue": "#527cac",
    "purple": "#9274a1",
    "cream": "#cfb386",
    "near_red": "#b96550",
    "near_blue": "#617f9f",
}


def convex(vertices, *, friction=0.8):
    points = np.asarray(vertices, float)
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    normals = np.cross(
        points[faces[:, 1]] - points[faces[:, 0]],
        points[faces[:, 2]] - points[faces[:, 0]],
    )
    flip = np.einsum("ij,ij->i", normals, hull.equations[:, :3]) < 0
    faces[flip] = faces[flip][:, ::-1]
    mesh = trimesh.Trimesh(points, faces, process=False)
    return {
        "shape": "convex",
        "vertices": mesh.vertices.tolist(),
        "faces": mesh.faces.tolist(),
        "friction": friction,
    }


def prism(polygon, bottom, top, *, plane="xy"):
    """Convex extrusion with either a constant or vertex-wise top height."""
    polygon = np.asarray(polygon, float)
    top = np.broadcast_to(top, len(polygon))
    low = np.column_stack((polygon, np.full(len(polygon), bottom)))
    high = np.column_stack((polygon, top))
    points = np.concatenate((low, high))
    if plane == "xz":
        points = points[:, [0, 2, 1]]
    return convex(points)


def wood_asset(
    identity,
    parts,
    size,
    color="cream",
    *,
    split="test",
    mass=None,
    shape_name=None,
    **metadata,
):
    color_hex = PALETTE.get(color, color)
    from sim_exam.core.assets import geometry_mesh

    mesh = trimesh.util.concatenate([geometry_mesh(part) for part in parts])
    volume = float(mesh.volume)
    if volume <= 0:
        raise ValueError(f"Nonpositive wooden solid volume: {identity}")
    mass = float(mass if mass is not None else min(0.3, volume * 580))
    center = mesh.center_mass.copy()
    center[np.abs(center) < 1e-12] = 0
    inertia = mesh.moment_inertia * (mass / volume)
    inertia[np.abs(inertia) < np.max(np.abs(inertia)) * 1e-12] = 0
    return {
        "id": identity,
        "size": list(map(float, size)),
        "color": color_hex,
        "mass": mass,
        "center_of_mass": center.tolist(),
        "inertia": inertia.tolist(),
        "bounds": mesh.bounds.tolist(),
        "friction": 0.8,
        "torsional_friction": 0.003,
        "visual": parts,
        "collision": parts,
        "pool": split,
        "texture": {
            "image": f"common/textures/{split}-{color}.png",
            "normal_map": f"common/textures/{split}-normal.png",
        },
        "uv_scale": [8, 8],
        "shape_name": shape_name or identity,
        "provenance": {
            "kind": "procedural",
            "generator": "sim_exam.a1-b1.v1",
            "units": "m",
        },
        **metadata,
    }


def wooden_box(identity, size, color="cream", *, split="test", **metadata):
    part = {"shape": "box", "size": list(size)}
    return wood_asset(identity, [part], size, color, split=split, **metadata)


def regular_polygon(name, width):
    """Polygon fits the requested bounding square; star has 5 separate tips."""
    if name == "square":
        return np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * width / 2
    n = {"triangle": 3, "circle": 48, "star": 10, "hexagon": 6}[name]
    angles = np.arange(n) * 2 * np.pi / n + np.pi / 2
    radii = np.ones(n)
    if name == "star":
        radii[1::2] = 0.48
    p = np.column_stack((np.cos(angles), np.sin(angles))) * radii[:, None]
    p *= width / np.ptp(p, axis=0).max()
    if name == "triangle":
        # Small, manufacturable corner flats avoid an ideal zero-area jaw
        # contact at the tip. The overall requested outline size is preserved.
        chamfer = width * 0.045
        points = []
        for i, v in enumerate(p):
            for neighbor in [p[(i - 1) % 3], p[(i + 1) % 3]]:
                direction = neighbor - v
                points.append(v + direction / np.linalg.norm(direction) * chamfer)
        p = np.asarray(points)
        p *= width / np.ptp(p, axis=0).max()
    return p


def polygon_parts(polygon, height):
    """Convex profiles use one part; stars use five tips and a central pentagon."""
    p = np.asarray(polygon)
    if len(p) == 10:
        return [prism(p[1::2], -height / 2, height / 2)] + [
            prism(p[[(i - 1) % 10, i, (i + 1) % 10]], -height / 2, height / 2)
            for i in range(0, 10, 2)
        ]
    return [prism(p, -height / 2, height / 2)]
