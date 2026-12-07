"""Import the supplied gold goblet with intact PBR and hollow rigid contacts."""

import argparse
import hashlib
import importlib.util
import json
import shutil
import struct
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
DEST = ASSETS / "tasks/e1/cup-v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contact_helpers():
    spec = importlib.util.spec_from_file_location(
        "e4_contact_assets", ROOT / "scripts/assets/prepare-e4-contact-assets.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.clip, module.hull_part


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    if raw[:4] != b"glTF":
        parser.error("Expected a binary glTF model")
    length = struct.unpack_from("<I", raw, 12)[0]
    document = json.loads(raw[20 : 20 + length])
    original_chunks = raw[20 + length :]
    attribution = document["asset"].get("extras", {})
    scene = trimesh.load(args.source, force="scene", process=False)
    nodes = list(scene.graph.nodes_geometry)
    if len(nodes) != 1:
        raise ValueError("Expected the supplied single-mesh goblet")
    transform, name = scene.graph[nodes[0]]
    mesh = scene.geometry[name].copy(include_cache=True)
    mesh.apply_transform(transform)
    upright = np.eye(4)
    upright[:3, :3] = Rotation.from_euler("x", 90, degrees=True).as_matrix()
    mesh.apply_transform(upright)
    source_bounds = mesh.bounds.copy()
    scale = 0.100 / mesh.extents[2]
    center = source_bounds.mean(axis=0)
    mesh.apply_translation(-center)
    mesh.apply_scale(scale)

    # Add an outer normalization node, retaining exact material JSON and every
    # original geometry, UV, normal and embedded image byte in the GLB.
    normalization = upright.copy()
    normalization[:3, :3] *= scale
    normalization[:3, 3] = -center * scale
    root_scene = document["scenes"][document.get("scene", 0)]
    document["nodes"].append(
        {
            "name": "RoboBench_E1_Z_up_100mm",
            "matrix": normalization.T.reshape(-1).tolist(),
            "children": root_scene["nodes"],
        }
    )
    root_scene["nodes"] = [len(document["nodes"]) - 1]
    encoded = json.dumps(document, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    DEST.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.source, DEST / "source.glb")
    visual = DEST / "visual.glb"
    visual.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 20 + len(encoded) + len(original_chunks))
        + struct.pack("<I4s", len(encoded), b"JSON")
        + encoded
        + original_chunks
    )

    clip, hull_part = contact_helpers()

    def z(value):
        return (value - center[2]) * scale

    def band(low, high):
        return clip(
            clip(mesh, [0, 0, z(low) - 1e-10], [0, 0, 1]),
            [0, 0, z(high) + 1e-10],
            [0, 0, -1],
        )

    # The base and stem are solid. Above the bowl floor, angular patches keep
    # the mouth open and preserve both sides of the flared wall.
    solid_edges = [
        0,
        0.0025,
        0.005,
        0.010,
        0.015,
        0.0225,
        0.0325,
        0.04313,
        0.050,
        0.055,
        0.060,
        0.06438,
        0.0675,
        0.07063,
        0.07460,
    ]
    parts = [hull_part(band(a, b)) for a, b in zip(solid_edges[:-1], solid_edges[1:])]
    wall_edges = [0.07460, 0.07925, 0.08969, 0.10556, 0.12445, source_bounds[1, 2]]
    for low, high in zip(wall_edges[:-1], wall_edges[1:]):
        wall = band(low, high)
        for angle in np.arange(16) * 2 * np.pi / 16:
            end = angle + 2 * np.pi / 16
            patch = clip(wall, [0, 0, 0], [-np.sin(angle), np.cos(angle), 0])
            patch = clip(patch, [0, 0, 0], [np.sin(end), -np.cos(end), 0])
            parts.append(hull_part(patch))
    parts = [part for part in parts if part is not None]
    samples = []
    for i, part in enumerate(parts):
        hull = trimesh.Trimesh(vertices=part["vertices"], faces=part["faces"])
        # Horizontal band caps are internal construction faces, not contact
        # approximation of the original exposed surface.
        sides = np.flatnonzero(abs(hull.face_normals[:, 2]) < 0.999)
        surface = hull.submesh([sides], append=True)
        samples.extend(trimesh.sample.sample_surface(surface, 32, seed=i)[0])
    samples = np.asarray(samples)
    deviation = np.concatenate(
        [
            trimesh.proximity.closest_point_naive(mesh, samples[i : i + 16])[1]
            for i in range(0, len(samples), 16)
        ]
    )
    vertices = np.concatenate([p["vertices"] for p in parts])
    if not (
        np.all(vertices >= mesh.bounds[0] - 1e-8)
        and np.all(vertices <= mesh.bounds[1] + 1e-8)
    ):
        raise ValueError("Contact clipping exceeded the visual bounds")
    if deviation.max() >= 0.002:
        raise ValueError("Contact surface approximation exceeds 2 mm")
    probes = [[0, 0, z(h)] for h in [0.080, 0.100, 0.130]]
    equations = [ConvexHull(part["vertices"]).equations for part in parts]
    if any(np.max(e @ np.r_[p, 1]) <= 1e-8 for p in probes for e in equations):
        raise ValueError("Cup cavity was filled by collision geometry")
    collision = DEST / "collision.json"
    collision.write_text(json.dumps({"parts": parts}, indent=2) + "\n")

    solid = mesh.copy()
    solid.merge_vertices(merge_tex=True, merge_norm=True)
    if not solid.is_watertight or solid.volume <= 0:
        raise ValueError("Source must enclose the metal shell for mass integration")
    solid.density = 0.120 / solid.volume
    stem = mesh.section(plane_origin=[0, 0, z(0.038)], plane_normal=[0, 0, 1])
    width = float(np.ptp(stem.vertices[:, :2], axis=0).max())
    manifest = {
        "revision": "e1-cup-v1",
        "source": "user attachment",
        "source_filename": args.source.name,
        "source_sha256": digest(args.source),
        "attribution": attribution,
        "script": "scripts/assets/import-e1-cup.py",
        "visual": {
            "file": "visual.glb",
            "sha256": digest(visual),
            "triangles": len(mesh.faces),
        },
        "collision": {
            "file": "collision.json",
            "sha256": digest(collision),
            "part_count": len(parts),
            "method": "14 solid base/stem bands and 16 angular sectors in 5 bowl wall bands, clipped from source mesh",
            "empty_cavity_probes": probes,
            "sampled_side_surface_deviation_m": {
                "max": float(deviation.max()),
                "p95": float(np.quantile(deviation, 0.95)),
            },
        },
        "size_m": mesh.extents.tolist(),
        "bounds_m": mesh.bounds.tolist(),
        "normalization": {
            "source_rotated_bounds": source_bounds.tolist(),
            "uniform_scale": scale,
            "height_m": 0.100,
            "source_up_to_world": "glTF +Y to scene +Z",
            "center": "bounding box midpoint",
        },
        "material": {
            "source_pbr_preserved": True,
            "original_binary_chunks_preserved": True,
            "description": "Original Gold metallic/roughness material, occlusion and normal maps; no legacy PBR conversion",
        },
        "mass_kg": 0.120,
        "center_of_mass_m": solid.center_mass.tolist(),
        "inertia_kg_m2": solid.moment_inertia.tolist(),
        "mass_note": "Estimated 120 g empty rigid goblet; uniform density integrated over the closed source metal shell, excluding the open cavity. No contents or deformation.",
        "grasp": {
            "name": "cup_stem",
            "position": [0, 0, z(0.038)],
            "width_m": width + 0.001,
        },
    }
    (DEST / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    (DEST / "ATTRIBUTION.md").write_text(
        f"# {attribution.get('title', 'Cup')}\n\n"
        f"Author: {attribution.get('author', 'Not specified')}\n\n"
        f"Source: {attribution.get('source', 'User attachment')}\n\n"
        f"License declared in the supplied GLB: {attribution.get('license', 'Not specified')}\n\n"
        "Changes: outer transform to Z-up, centered and uniformly scaled to 100 mm height. "
        "Original material, mesh data, UVs, normals and embedded maps retained exactly. "
        "Separate hollow convex collision approximation and estimated rigid mass properties added. "
        "Original file retained as source.glb.\n"
    )
    print(
        json.dumps(
            {
                "output": str(DEST),
                "size_m": manifest["size_m"],
                "grasp": manifest["grasp"],
                "collision": manifest["collision"],
            }
        )
    )


if __name__ == "__main__":
    main()
