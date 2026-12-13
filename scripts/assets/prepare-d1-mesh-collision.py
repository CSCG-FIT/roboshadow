"""Fit compound convex D1 colliders to the installed P2 visual meshes.

Run with optional asset tooling:
uv run --no-project --with coacd --with trimesh --with scipy --with pillow \
  --with networkx --with rtree python scripts/assets/prepare-d1-mesh-collision.py
The simulation consumes the generated JSON and does not import CoACD.
"""

import argparse
import hashlib
import json
from pathlib import Path

import coacd
import numpy as np
import trimesh
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
SOURCE = ASSETS / "tasks/d1/p2-reference-v1"
DEST = ASSETS / "tasks/d1/mesh-collision-v1"
NAMES = [
    "tableware-ceramic-cup",
    "stationery-tape-roll",
    "fruit-orange",
    "toiletries-small-bottle",
]


def convex(vertices):
    hull = ConvexHull(vertices)
    vertices = np.asarray(vertices)[hull.vertices]
    if len(vertices) > 96:
        selected = [int(np.argmax(vertices[:, 0]))]
        distance = np.full(len(vertices), np.inf)
        for _ in range(95):
            distance = np.minimum(
                distance, np.sum((vertices - vertices[selected[-1]]) ** 2, axis=1)
            )
            selected.append(int(np.argmax(distance)))
        vertices = vertices[selected]
    hull = ConvexHull(vertices)
    mesh = trimesh.Trimesh(
        vertices=vertices, faces=hull.simplices, process=False
    ).convex_hull
    return dict(
        shape="convex", vertices=mesh.vertices.tolist(), faces=mesh.faces.tolist()
    )


def contains(parts, point):
    return any(
        np.max(ConvexHull(p["vertices"]).equations @ np.r_[point, 1]) <= 1e-7
        for p in parts
    )


def prepare(name):
    path = SOURCE / (name + ".glb")
    mesh = trimesh.load(path, force="mesh", skip_materials=True, process=False)
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    mesh.process(validate=True)
    method = "convex hull of installed mesh"
    if name.startswith("shelf_") or name == "fruit-orange":
        parts = [convex(mesh.vertices)]
    elif name == "stationery-tape-roll":
        parts = []
        for angle in np.arange(24) * 2 * np.pi / 24:
            end = angle + 2 * np.pi / 24
            piece = mesh.slice_plane([0, 0, 0], [-np.sin(angle), np.cos(angle), 0])
            piece = piece.slice_plane([0, 0, 0], [np.sin(end), -np.cos(end), 0])
            parts.append(convex(piece.vertices))
        method = (
            "24 convex hulls of angularly clipped visual sectors; through-hole retained"
        )
    elif name == "toiletries-small-bottle":
        parts = []
        edges = [-0.501, -0.30, -0.05, 0.20, 0.285, 0.38, 0.501]
        for low, high in zip(edges[:-1], edges[1:]):
            piece = mesh.slice_plane([0, 0, low], [0, 0, 1])
            piece = piece.slice_plane([0, 0, high], [0, 0, -1])
            parts.append(convex(piece.vertices))
        method = "6 convex hulls of clipped height bands: body, shoulder, neck and cap"
    else:
        coacd.set_log_level("warn")
        raw = coacd.run_coacd(
            coacd.Mesh(mesh.vertices, mesh.faces),
            threshold=0.008,
            max_convex_hull=64 if name == NAMES[0] else 32,
            preprocess_mode="auto",
            preprocess_resolution=100,
            resolution=2000,
            mcts_nodes=15,
            mcts_iterations=75,
            mcts_max_depth=3,
            decimate=True,
            max_ch_vertex=64,
            seed=42,
        )
        parts = [convex(vertices) for vertices, _ in raw]
        method = "CoACD threshold .008 normalized longest dimension, preprocess 100, max 64 vertices per hull"
    empty = []
    grasp = []
    if name == NAMES[0]:
        # Fit the cup rim center away from the handle, which is below the rim.
        rim = mesh.vertices[mesh.vertices[:, 2] > 0.40]
        center = (rim.min(axis=0) + rim.max(axis=0)) / 2
        cx, cy = center[:2]
        empty = [
            dict(name="cup_interior", point=[float(cx), float(cy), 0.0]),
            dict(name="cup_mouth", point=[float(cx), float(cy), 0.46]),
            dict(name="handle_hole", point=[0.31, 0, 0]),
        ]
        section = mesh.section(plane_origin=[0, 0, 0], plane_normal=[0, 0, 1])
        handle = section.vertices[section.vertices[:, 0] > 0.34]
        low, high = handle.min(axis=0), handle.max(axis=0)
        grasp = [
            dict(
                name="handle",
                position=((low + high) / 2).tolist(),
                closing_axis=[0, 1, 0],
                width=float(high[1] - low[1]),
                tilts_deg=[65, 75, 85, 90, 50, 35, 0],
                component="outer vertical handle branch; pinch across Y, no hook attachment",
            )
        ]
    elif name == NAMES[1]:
        empty = [
            dict(name="tape_through_hole", point=[0, 0, float(z)])
            for z in [-0.15, 0, 0.15]
        ]
    for probe in empty:
        probe["empty"] = not contains(parts, probe["point"])
        if not probe["empty"]:
            raise ValueError(f"{name}: convex decomposition filled {probe['name']}")
    bounds = np.array(
        [
            np.min(np.concatenate([p["vertices"] for p in parts]), axis=0),
            np.max(np.concatenate([p["vertices"] for p in parts]), axis=0),
        ]
    )
    hulls = [ConvexHull(p["vertices"]) for p in parts]
    volumes = np.array([h.volume for h in hulls])
    centers = np.array(
        [
            trimesh.Trimesh(
                vertices=p["vertices"], faces=p["faces"], process=False
            ).center_mass
            for p in parts
        ]
    )
    com = np.average(centers, axis=0, weights=volumes)
    inertia = np.zeros((3, 3))
    for part, volume, center in zip(parts, volumes, centers):
        component = trimesh.Trimesh(
            vertices=part["vertices"], faces=part["faces"], process=False
        )
        d = center - com
        inertia += component.moment_inertia + volume * (
            np.dot(d, d) * np.eye(3) - np.outer(d, d)
        )
    inertia /= volumes.sum()
    info = dict(
        source=str(path.relative_to(ASSETS)),
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        units="source local coordinates; items normalized, shelf fragments metres",
        method=method,
        source_watertight=bool(mesh.is_watertight),
        parts=parts,
        bounds=bounds.tolist(),
        center_of_mass=com.tolist(),
        empty_space_probes=empty,
        grasp_sites=grasp,
        inertia_per_unit_mass=inertia.tolist(),
        notes="Mass centroid estimates sum hull volumes; overlaps may bias mass properties. No visual mesh change.",
    )
    if name == "tableware-ceramic-cup" and len(parts) >= 64:
        info["approximation_warning"] = (
            "64-hull cap reached; requested concavity is not guaranteed. "
            "Inspect the build log and validate the functional voids and contacts."
        )
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / (name + ".json")).write_text(json.dumps(info, separators=(",", ":")) + "\n")
    print(name, len(parts), "parts, empty cavities verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    names = args.names or [
        *NAMES,
        *[f"shelf_floor_{i}" for i in range(3)],
        "shelf_side_0",
        "shelf_side_1",
        "shelf_divider",
        "shelf_back",
    ]
    for name in names:
        prepare(name)
