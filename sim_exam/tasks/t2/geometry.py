"""Hollow collision fixtures for the F task feasibility scenes (metres)."""

import math

import numpy as np

from sim_exam.core.scene import primitive_asset


def rope_surface(points, radius=0.0008, sides=10):
    """A fixed-topology visual tube following measured string particle centers."""
    points = np.asarray(points, dtype=float)
    tangent = np.empty_like(points)
    tangent[0] = points[1] - points[0]
    tangent[-1] = points[-1] - points[-2]
    tangent[1:-1] = points[2:] - points[:-2]
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    reference = np.tile([0.0, 0.0, 1.0], (len(points), 1))
    reference[np.abs(tangent[:, 2]) > 0.9] = [1.0, 0.0, 0.0]
    first = np.cross(tangent, reference)
    first /= np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-9)
    second = np.cross(tangent, first)
    angle = np.arange(sides) * 2 * np.pi / sides
    normals = (
        first[:, None] * np.cos(angle)[None, :, None]
        + second[:, None] * np.sin(angle)[None, :, None]
    )
    vertices = points[:, None] + radius * normals
    triangles = []
    for i in range(len(points) - 1):
        for j in range(sides):
            a = i * sides + j
            b = i * sides + (j + 1) % sides
            c = a + sides
            d = b + sides
            triangles += [[a, b, c], [b, d, c]]
    return (
        vertices.reshape(-1, 3).astype(np.float32),
        np.array(triangles, np.uint32),
        normals.reshape(-1, 3).astype(np.float32),
    )


def box(size, position=(0, 0, 0)):
    return {"shape": "box", "size": list(size), "position": list(position)}


def vessel(identity, diameter, height, color, *, split="test", handle=False, mass=0.15):
    """Open vessel with twelve independent walls; never a filled convex hull."""
    radius, wall = diameter / 2, 0.004
    parts = [
        {
            "shape": "cylinder",
            "size": [diameter, diameter, wall],
            "position": [0, 0, -height / 2 + wall / 2],
        }
    ]
    for i in range(16):
        angle = i * math.tau / 16
        parts.append(
            {
                "shape": "box",
                "size": [wall, diameter * math.pi / 16 + 0.002, height],
                "position": [
                    (radius - wall / 2) * math.cos(angle),
                    (radius - wall / 2) * math.sin(angle),
                    0,
                ],
                "quaternion": [0, 0, math.sin(angle / 2), math.cos(angle / 2)],
            }
        )
    if handle:
        parts += [
            box([0.035, 0.012, 0.010], [radius + 0.010, 0, z]) for z in [-0.025, 0.025]
        ]
        parts.append(box([0.012, 0.012, 0.060], [radius + 0.028, 0, 0]))
    asset = primitive_asset(
        identity,
        [diameter + (0.068 if handle else 0), diameter, height],
        color,
        mass=mass,
        pool=split,
    )
    asset.update(
        visual=parts,
        collision=parts,
        friction=0.7,
        provenance={"kind": "procedural-proxy", "generated_asset": False},
        functional_parts={"opening_radius_m": radius - wall, "handle": handle},
    )
    if handle:
        asset["grasp_sites"] = [
            {
                "name": "handle",
                "position": [radius + 0.028, 0, 0],
                "closing_axis": [0, 1, 0],
                "width_m": 0.012,
                "tilts_deg": [0, 35, 65],
            }
        ]
    return asset
