"""Prepare the F2 L3 red ball and glass bowls from the imported E4 visuals.

F2 L3 throws a 50 mm ball between two glass bowls, so the E4 scans are reused at
F2 sizes: the same visual GLBs are copied under ``tasks/f2``
and hollow convex contacts are refitted at the new scale with the E4 helpers.

    .venv-sim/bin/python scripts/assets/prepare-f2-l3-props.py
"""

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
SOURCE = ASSETS / "tasks/e4"
DEST = ASSETS / "tasks/f2"

BALL_DIAMETER_M = 0.050
BOWL_DIAMETER_M = 0.150
BOWL_HEIGHT_M = 0.0525


def helpers():
    spec = importlib.util.spec_from_file_location(
        "e4_contact_assets", ROOT / "scripts/assets/prepare-e4-contact-assets.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.clip, module.hull_part


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_visual(name, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for filename in ["visual.glb", "manifest.json"]:
        shutil.copyfile(SOURCE / name / filename, folder / filename)
    return folder / "visual.glb"


def audit(mesh, parts):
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
    deviations = np.concatenate(
        [
            trimesh.proximity.closest_point_naive(mesh, points[i : i + 64])[1]
            for i in range(0, len(points), 64)
        ]
    )
    vertices = np.concatenate([p["vertices"] for p in parts])
    if not (
        np.all(vertices >= mesh.bounds[0] - 1e-8)
        and np.all(vertices <= mesh.bounds[1] + 1e-8)
    ):
        raise ValueError("Contact clipping extrapolated outside visual bounds")
    return {
        "max": float(deviations.max()),
        "p95": float(np.quantile(deviations, 0.95)),
    }


def prepare_ball():
    folder = DEST / "red-ball-v1"
    visual = copy_visual("red_ball", folder)
    _, hull_part = helpers()
    mesh = trimesh.load(visual, force="mesh", process=False)
    size = [BALL_DIAMETER_M] * 3
    mesh.apply_scale(size)
    vertices = mesh.convex_hull.vertices
    selected = [int(np.argmax(vertices[:, 0]))]
    distance = np.full(len(vertices), np.inf)
    for _ in range(127):
        distance = np.minimum(
            distance, np.sum((vertices - vertices[selected[-1]]) ** 2, axis=1)
        )
        selected.append(int(np.argmax(distance)))
    parts = [hull_part(trimesh.Trimesh(vertices=vertices[selected], process=False))]
    deviation = audit(mesh, parts)
    if deviation["max"] >= 0.002:
        raise ValueError("Ball hull exceeds the 2 mm budget")
    record = dict(
        source=str(visual.relative_to(ASSETS)),
        source_sha256=digest(visual),
        e4_visual_sha256=digest(SOURCE / "red_ball/visual.glb"),
        size_m=size,
        offset_m=[0, 0, 0],
        method="128 farthest-point surface vertices of the scanned ball's convex hull",
        parts=parts,
        empty_cavity_probes=[],
        sampled_collision_surface_distance_m=deviation,
        bounds_m=mesh.bounds.tolist(),
        script="scripts/assets/prepare-f2-l3-props.py",
    )
    (folder / "collision.json").write_text(json.dumps(record, indent=2) + "\n")
    print("red-ball-v1", len(parts), deviation, mesh.bounds.tolist())


def prepare_bowl():
    folder = DEST / "glass-bowl-v1"
    visual = copy_visual("glass_bowl", folder)
    clip, hull_part = helpers()
    mesh = trimesh.load(visual, force="mesh", process=False)
    size = [BOWL_DIAMETER_M, BOWL_DIAMETER_M, BOWL_HEIGHT_M]
    mesh.apply_scale(size)
    lo, hi = mesh.bounds[:, 2]
    # Solid floor slab, then 24 angular wall sectors in five height bands.
    floor = lo + 0.004
    parts = [hull_part(clip(mesh, [0, 0, floor], [0, 0, -1]))]
    edges = np.linspace(floor, hi, 6)
    for a, b in zip(edges[:-1], edges[1:]):
        band = clip(clip(mesh, [0, 0, a], [0, 0, 1]), [0, 0, b], [0, 0, -1])
        for angle in np.arange(24) * 2 * np.pi / 24:
            end = angle + 2 * np.pi / 24
            patch = clip(band, [0, 0, 0], [-np.sin(angle), np.cos(angle), 0])
            patch = clip(patch, [0, 0, 0], [np.sin(end), -np.cos(end), 0])
            part = hull_part(patch)
            if part:
                parts.append(part)
    deviation = audit(mesh, parts)
    if deviation["max"] >= 0.002:
        raise ValueError("Bowl contact surface exceeds the 2 mm budget")
    probes = [[0, 0, floor + 0.004], [0, 0, 0], [0, 0, hi - 0.005]]
    equations = [ConvexHull(p["vertices"]).equations for p in parts]
    for point in probes:
        if any(np.max(e @ np.r_[point, 1]) <= 1e-8 for e in equations):
            raise ValueError(f"Bowl cavity filled at {point}")
    record = dict(
        source=str(visual.relative_to(ASSETS)),
        source_sha256=digest(visual),
        e4_visual_sha256=digest(SOURCE / "glass_bowl/visual.glb"),
        size_m=size,
        offset_m=[0, 0, 0],
        method="floor slab plus convex hulls of visual wall surfaces clipped into 24 angular sectors and 5 height bands",
        parts=parts,
        empty_cavity_probes=probes,
        sampled_collision_surface_distance_m=deviation,
        bounds_m=mesh.bounds.tolist(),
        floor_top_z_m=float(floor),
        script="scripts/assets/prepare-f2-l3-props.py",
    )
    (folder / "collision.json").write_text(json.dumps(record, indent=2) + "\n")
    print("glass-bowl-v1", len(parts), deviation, mesh.bounds.tolist())


if __name__ == "__main__":
    prepare_ball()
    prepare_bowl()
