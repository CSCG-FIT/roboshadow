"""Import the supplied calligraphy brush and build a hollow wood PBR holder."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
DEST = ASSETS / "tasks/c1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    if args.source.resolve() != (DEST / "source-brush.glb").resolve():
        shutil.copyfile(args.source, DEST / "source-brush.glb")
    source = trimesh.load(args.source, force="scene", process=False)
    mesh = source.to_mesh()
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("x", 90, degrees=True).as_matrix()
    mesh.apply_transform(transform)
    bounds = mesh.bounds.copy()
    center = bounds.mean(axis=0)
    scale = 0.20 / mesh.extents[2]
    mesh.apply_translation(-center)
    mesh.apply_scale(scale)
    # Merge source material groups into a texture atlas without replacing the
    # supplied artwork. The source file remains available losslessly.
    mesh.visual = (
        mesh.visual.to_texture() if mesh.visual.kind != "texture" else mesh.visual
    )
    mesh.visual.material.metallicFactor = 0.0
    mesh.visual.material.roughnessFactor = 0.5
    mesh.export(DEST / "brush.glb")
    collision = []
    for node in source.graph.nodes_geometry:
        tf, name = source.graph[node]
        part = source.geometry[name].copy()
        if name == "Object_4":  # soft black hair; evaluated by the brush mechanism
            continue
        part.apply_transform(tf)
        part.apply_transform(transform)
        part.apply_translation(-center)
        part.apply_scale(scale)
        # Retain the shaft's authored facets too, so MuJoCo's multiccd uses
        # contact patches on the supplied surface instead of a smooth proxy.
        hull = part.convex_hull
        collision.append(
            {
                "shape": "convex",
                "vertices": hull.vertices.tolist(),
                "faces": hull.faces.tolist(),
                "friction": 0.9,
            }
        )
    (DEST / "brush-collision.json").write_text(json.dumps(collision, indent=2) + "\n")

    # A closed bottom and an open annular wall; convex physics sectors leave
    # the same cavity open. Its dimensions are defined in metres.
    radius, inside, height, floor = 0.026, 0.021, 0.060, 0.005
    wall = trimesh.creation.annulus(
        r_min=inside, r_max=radius, height=height - floor, sections=96
    )
    wall.apply_translation([0, 0, floor / 2])
    bottom = trimesh.creation.cylinder(radius=radius, height=floor, sections=96)
    bottom.apply_translation([0, 0, -height / 2 + floor / 2])
    holder = trimesh.util.concatenate([wall, bottom])
    vertices = holder.triangles.reshape(-1, 3)
    uv = np.empty((len(vertices), 2))
    for i, (tri, normal) in enumerate(zip(holder.triangles, holder.face_normals)):
        if abs(normal[2]) > 0.9:
            coords = tri[:, :2] / 0.14 + [0.2, 0.6]
        else:
            angle = np.arctan2(tri[:, 1], tri[:, 0]) / (2 * np.pi)
            if np.ptp(angle) > 0.5:
                angle[angle < 0] += 1
            coords = np.column_stack((angle * 0.8, tri[:, 2] / 0.20)) + [0.1, 0.5]
        uv[i * 3 : i * 3 + 3] = coords
    holder = trimesh.Trimesh(
        vertices=vertices,
        faces=np.arange(len(vertices)).reshape(-1, 3),
        vertex_normals=holder.vertex_normals[holder.faces].reshape(-1, 3),
        process=False,
    )
    wood = ASSETS / "station/appearance"
    maps = {
        key: Image.open(wood / f"piece-tray-wood-v1-{key}.png").copy()
        for key in ["baseColorTexture", "normalTexture", "metallicRoughnessTexture"]
    }
    holder.visual = trimesh.visual.texture.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.PBRMaterial(
            name="C1 satin wood brush holder",
            baseColorFactor=[1.0, 1.0, 1.0, 1.0],
            roughnessFactor=1.0,
            metallicFactor=0.0,
            **maps,
        ),
    )
    holder_name = f"holder-{round(height * 1000)}mm.glb"
    holder.export(DEST / holder_name)
    holder_collision = [
        {
            "shape": "cylinder",
            "size": [radius * 2, radius * 2, floor],
            "position": [0, 0, -height / 2 + floor / 2],
        }
    ]
    for i in range(24):
        angles = np.array([i, i + 1]) * (2 * np.pi / 24)
        points = np.array(
            [
                [r * np.cos(a), r * np.sin(a), z]
                for z in [-height / 2 + floor, height / 2]
                for r in [inside, radius]
                for a in angles
            ]
        )
        hull = trimesh.convex.convex_hull(points)
        holder_collision.append(
            {
                "shape": "convex",
                "vertices": hull.vertices.tolist(),
                "faces": hull.faces.tolist(),
            }
        )
    (DEST / "holder-collision.json").write_text(
        json.dumps(holder_collision, indent=2) + "\n"
    )
    manifest = {
        "source": "user attachment",
        "source_filename": args.source.name,
        "source_sha256": digest(args.source),
        "license": "not supplied; no license inferred",
        "brush": {
            "length_m": 0.20,
            "tip_local_m": [0, 0, -0.10],
            "normalization": "source Y axis -> +Z; bounds centered; uniform 200mm length",
            "rotated_source_bounds": bounds.tolist(),
            "uniform_scale": scale,
            "size_m": mesh.extents.tolist(),
            "materials": "source textures and colors atlased by trimesh; dielectric roughness 0.5",
            "collision": "rigid source component convex hulls, including the authored faceted shaft; soft hair excluded",
        },
        "holder": {
            "visual_file": holder_name,
            "outer_radius_m": radius,
            "inner_radius_m": inside,
            "height_m": height,
            "floor_m": floor,
            "wood_source": json.loads((wood / "piece-tray-wood-v1.json").read_text()),
            "collision": "bottom cylinder and 24 hollow wall sectors",
        },
        "outputs": {
            name: digest(DEST / name)
            for name in [
                "brush.glb",
                "brush-collision.json",
                holder_name,
                "holder-collision.json",
            ]
        },
        "generator": "scripts/assets/prepare-c1-brush.py",
    }
    (DEST / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps({"brush_size_m": mesh.extents.tolist(), "holder_height_m": height})
    )


if __name__ == "__main__":
    main()
