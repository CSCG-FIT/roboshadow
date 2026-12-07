"""Import the supplied Thermos hydration bottle for F2 L1 as one Z-up PBR mesh.

The Sketchfab GLB is a Y-up assembly of eleven textured nodes sharing one
material. This script bakes the node transforms, merges the nodes into a single
mesh (keeping UVs, normals and the metallic/roughness, occlusion and normal
maps), centres the bottle on its axis, scales the body to a 50 mm diameter that
the Piper gripper can span, and fits hollow-free convex contact bands to the body
plus small hulls for the carry loop. Mass properties are integrated over the
contact hull volumes with a uniform density.

Run from the repository root with the simulation environment:

    .venv-sim/bin/python scripts/assets/import-f2-bottle.py \
        tasks/f2/thermos_-_hydration_bottle_24oz.glb
"""

import argparse
import hashlib
import importlib.util
import json
import struct
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
DEST = ASSETS / "tasks/f2/bottle-v1"
BODY_DIAMETER_M = 0.050
MASS_KG = 0.12
MAX_TEXTURE = 2048

# Source node roles (Sketchfab names). The bottle axis is the source Y axis.
REVOLVED = {
    "Cylinder_Thermos_0": "base",
    "Cylinder.001_Thermos_0": "body",
    "Cylinder.002_Thermos_0": "shoulder",
    "Cylinder.004_Thermos_0": "cap",
    "Cylinder.019_Thermos_0": "spout",
    "Cube.007_Thermos_0": "cap_button",
    "Cube.010_Thermos_0": "side_button",
}
HANDLE = {"Cube.005_Thermos_0": "loop", "Cylinder.005_Thermos_0": "loop_root"}
DECOR = {"Plane_Thermos_0", "Plane.001_Thermos_0"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contact_helpers():
    spec = importlib.util.spec_from_file_location(
        "e4_contact_assets", ROOT / "scripts/assets/prepare-e4-contact-assets.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.clip, module.hull_part


def shrink(image):
    if image is None:
        return None
    if max(image.size) <= MAX_TEXTURE:
        return image
    ratio = MAX_TEXTURE / max(image.size)
    size = tuple(max(1, round(s * ratio)) for s in image.size)
    return image.resize(size, Image.LANCZOS)


def band(clip, mesh, low, high):
    return clip(clip(mesh, [0, 0, low], [0, 0, 1]), [0, 0, high], [0, 0, -1])


MAX_HULL_VERTICES = 96


def compact(part):
    """Farthest-point subsample dense hulls; keeps sub-millimetre band accuracy."""
    if part is None or len(part["vertices"]) <= MAX_HULL_VERTICES:
        return part
    vertices = np.asarray(part["vertices"])
    selected = [int(np.argmax(vertices[:, 2]))]
    distance = np.full(len(vertices), np.inf)
    for _ in range(MAX_HULL_VERTICES - 1):
        distance = np.minimum(
            distance, np.sum((vertices - vertices[selected[-1]]) ** 2, axis=1)
        )
        selected.append(int(np.argmax(distance)))
    hull = ConvexHull(vertices[selected])
    points = vertices[selected][hull.vertices]
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    for face, equation in zip(faces, hull.equations):
        a, b, c = points[face]
        if np.dot(np.cross(b - a, c - a), equation[:3]) < 0:
            face[1], face[2] = face[2], face[1]
    return dict(shape="convex", vertices=points.tolist(), faces=faces.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    if raw[:4] != b"glTF":
        parser.error("Expected a binary glTF model")
    length = struct.unpack_from("<I", raw, 12)[0]
    document = json.loads(raw[20 : 20 + length])
    attribution = document["asset"].get("extras", {})
    if len(document.get("materials", [])) != 1:
        raise ValueError("Expected the single shared Thermos material")

    scene = trimesh.load(args.source, force="scene", process=False)
    named = {}
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name].copy(include_cache=True)
        mesh.apply_transform(transform)
        named[name] = mesh
    expected = set(REVOLVED) | set(HANDLE) | DECOR
    if set(named) != expected:
        raise ValueError(f"Unexpected node set: {sorted(named)}")

    # Y-up source to Z-up world, then yaw so the carry loop (source -Z) points
    # to +X: away from both arms' finger sweeps at the pick and handoff poses.
    upright = np.eye(4)
    upright[:3, :3] = (
        Rotation.from_euler("z", -90, degrees=True)
        * Rotation.from_euler("x", 90, degrees=True)
    ).as_matrix()
    for mesh in named.values():
        mesh.apply_transform(upright)
    body = named["Cylinder.001_Thermos_0"]
    body_diameter = float(np.ptp(body.vertices[:, 0]))
    scale = BODY_DIAMETER_M / body_diameter
    everything = trimesh.util.concatenate(list(named.values()))
    bounds = everything.bounds
    # Centre on the revolution axis (source X/Z origin) and at mid-height.
    center = np.array([0.0, 0.0, bounds[:, 2].mean()])
    for mesh in named.values():
        mesh.apply_translation(-center)
        mesh.apply_scale(scale)

    # One mesh, one material: concatenate UVs and reuse the first PBR material.
    order = list(named)
    vertices, faces, uvs, normals = [], [], [], []
    offset = 0
    for name in order:
        mesh = named[name]
        vertices.append(mesh.vertices)
        faces.append(mesh.faces + offset)
        uvs.append(mesh.visual.uv)
        normals.append(mesh.vertex_normals)
        offset += len(mesh.vertices)
    source_material = named[order[0]].visual.material
    material = trimesh.visual.material.PBRMaterial(
        name="Thermos",
        baseColorTexture=shrink(source_material.baseColorTexture),
        metallicRoughnessTexture=shrink(source_material.metallicRoughnessTexture),
        normalTexture=shrink(source_material.normalTexture),
        occlusionTexture=shrink(source_material.occlusionTexture),
        baseColorFactor=source_material.baseColorFactor,
        metallicFactor=source_material.metallicFactor,
        roughnessFactor=source_material.roughnessFactor,
        doubleSided=True,
    )
    merged = trimesh.Trimesh(
        vertices=np.vstack(vertices),
        faces=np.vstack(faces),
        vertex_normals=np.vstack(normals),
        process=False,
    )
    merged.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.vstack(uvs), material=material
    )
    DEST.mkdir(parents=True, exist_ok=True)
    visual = DEST / "visual.glb"
    visual.write_bytes(merged.export(file_type="glb"))
    reloaded = trimesh.load(visual, force="scene", process=False)
    if len(list(reloaded.graph.nodes_geometry)) != 1:
        raise ValueError("Export must produce a single mesh node")
    check = next(iter(reloaded.geometry.values()))
    for slot in ["baseColorTexture", "metallicRoughnessTexture", "normalTexture"]:
        if getattr(check.visual.material, slot) is None:
            raise ValueError(f"Exported material lost {slot}")

    clip, hull_part = contact_helpers()
    revolved = trimesh.util.concatenate(
        [named[n] for n in REVOLVED if n not in {"Cube.010_Thermos_0"}]
    )
    zmin, zmax = float(revolved.bounds[0, 2]), float(revolved.bounds[1, 2])
    body_top = float(named["Cylinder.001_Thermos_0"].bounds[1, 2])
    body_bottom = float(named["Cylinder.001_Thermos_0"].bounds[0, 2])
    shoulder_top = float(named["Cylinder.002_Thermos_0"].bounds[1, 2])
    cap_top = float(named["Cylinder.004_Thermos_0"].bounds[1, 2])
    edges = [
        zmin,
        body_bottom,
        body_bottom + (body_top - body_bottom) / 3,
        body_bottom + 2 * (body_top - body_bottom) / 3,
        body_top,
        shoulder_top,
        (shoulder_top + cap_top) / 2,
        cap_top,
        zmax,
    ]
    parts = []
    roles = []
    for low, high in zip(edges[:-1], edges[1:]):
        part = compact(hull_part(band(clip, revolved, low - 1e-9, high + 1e-9)))
        if part is not None:
            parts.append(part)
            roles.append(f"revolved z {low:.4f}..{high:.4f}")
    # The carry loop is split into a coarse grid so the hole stays open.
    loop = trimesh.util.concatenate([named[n] for n in HANDLE])
    lb = loop.bounds
    xs = np.linspace(lb[0, 0], lb[1, 0], 5)
    zs = np.linspace(lb[0, 2], lb[1, 2], 4)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        for z0, z1 in zip(zs[:-1], zs[1:]):
            cell = clip(
                clip(loop, [x0 - 1e-9, 0, 0], [1, 0, 0]), [x1 + 1e-9, 0, 0], [-1, 0, 0]
            )
            cell = band(clip, cell, z0 - 1e-9, z1 + 1e-9)
            # Drop the portion already covered by the revolved cap bands.
            cell = clip(cell, [BODY_DIAMETER_M / 2 * 0.9, 0, 0], [1, 0, 0])
            part = compact(hull_part(cell))
            if part is not None:
                parts.append(part)
                roles.append(f"loop x {x0:.4f}..{x1:.4f} z {z0:.4f}..{z1:.4f}")

    all_vertices = np.concatenate([p["vertices"] for p in parts])
    full = merged
    if not (
        np.all(all_vertices >= full.bounds[0] - 1e-8)
        and np.all(all_vertices <= full.bounds[1] + 1e-8)
    ):
        raise ValueError("Contact hulls exceed the visual bounds")
    samples = []
    for i, part in enumerate(parts[: len(edges) - 1]):
        hull = trimesh.Trimesh(vertices=part["vertices"], faces=part["faces"])
        sides = np.flatnonzero(abs(hull.face_normals[:, 2]) < 0.999)
        surface = hull.submesh([sides], append=True)
        samples.extend(trimesh.sample.sample_surface(surface, 48, seed=i)[0])
    samples = np.asarray(samples)
    deviation = np.concatenate(
        [
            trimesh.proximity.closest_point_naive(revolved, samples[i : i + 16])[1]
            for i in range(0, len(samples), 16)
        ]
    )

    hull_meshes = [
        trimesh.Trimesh(vertices=p["vertices"], faces=p["faces"], process=False)
        for p in parts
    ]
    volumes = np.array([abs(m.volume) for m in hull_meshes])
    density = MASS_KG / volumes.sum()
    com = sum(m.center_mass * v for m, v in zip(hull_meshes, volumes)) / volumes.sum()
    inertia = np.zeros((3, 3))
    for m, v in zip(hull_meshes, volumes):
        m.density = density
        d = m.center_mass - com
        inertia += m.moment_inertia + m.mass * (
            np.dot(d, d) * np.eye(3) - np.outer(d, d)
        )
    collision = DEST / "collision.json"
    collision.write_text(json.dumps({"parts": parts, "roles": roles}) + "\n")

    def probe_inside(point):
        return any(
            np.max(ConvexHull(p["vertices"]).equations @ np.r_[point, 1]) <= 1e-8
            for p in parts
        )

    loop_hole = [(lb[0, 0] + lb[1, 0]) / 2 + 0.006, 0, (lb[0, 2] + lb[1, 2]) / 2]
    manifest = {
        "revision": "f2-bottle-v1",
        "source": "user attachment in tasks/f2",
        "source_filename": args.source.name,
        "source_sha256": digest(args.source),
        "attribution": attribution,
        "script": "scripts/assets/import-f2-bottle.py",
        "visual": {
            "file": "visual.glb",
            "sha256": digest(visual),
            "triangles": len(merged.faces),
            "textures_max_px": MAX_TEXTURE,
        },
        "collision": {
            "file": "collision.json",
            "sha256": digest(collision),
            "part_count": len(parts),
            "method": "8 convex bands of the revolved base/body/shoulder/cap plus a 4x3 hull grid over the carry loop, clipped from the scaled source mesh; hulls farthest-point subsampled to at most 96 vertices",
            "sampled_side_surface_deviation_m": {
                "max": float(deviation.max()),
                "p95": float(np.quantile(deviation, 0.95)),
            },
            "loop_hole_probe_m": loop_hole,
            "loop_hole_open": not probe_inside(np.array(loop_hole)),
        },
        "size_m": merged.extents.tolist(),
        "bounds_m": merged.bounds.tolist(),
        "body_diameter_m": BODY_DIAMETER_M,
        "body_z_range_m": [body_bottom, body_top],
        "normalization": {
            "source_body_diameter_units": body_diameter,
            "uniform_scale": scale,
            "source_up_to_world": "glTF +Y to scene +Z, then -90 deg yaw; carry loop toward +X",
            "center": "revolution axis; mid-height of the full bounding box",
        },
        "material": {
            "source_pbr_preserved": True,
            "merged_nodes": len(order),
            "description": "Original metallic/roughness, occlusion and normal maps re-encoded on one merged mesh; textures capped at 2048 px",
        },
        "mass_kg": MASS_KG,
        "center_of_mass_m": com.tolist(),
        "inertia_kg_m2": inertia.tolist(),
        "mass_note": "120 g rigid proxy (matches the previous F2 L1 bottle); uniform density over the contact hull volumes.",
    }
    (DEST / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    (DEST / "ATTRIBUTION.md").write_text(
        f"# {attribution.get('title', 'Bottle')}\n\n"
        f"Author: {attribution.get('author', 'Not specified')}\n\n"
        f"Source: {attribution.get('source', 'User attachment')}\n\n"
        f"License: {attribution.get('license', 'Not specified')}\n\n"
        "Changes: eleven source nodes merged into one Z-up mesh, centred and "
        f"uniformly scaled to a {BODY_DIAMETER_M * 1000:.0f} mm body diameter; "
        "textures capped at 2048 px. Separate convex contact approximation and "
        "estimated rigid mass properties added. The original file is kept "
        f"alongside as `{args.source.name}`.\n"
    )
    print(
        json.dumps(
            {
                "size_m": manifest["size_m"],
                "bounds_m": manifest["bounds_m"],
                "body_z_range_m": manifest["body_z_range_m"],
                "collision": manifest["collision"],
                "visual_bytes": visual.stat().st_size,
                "com": manifest["center_of_mass_m"],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
