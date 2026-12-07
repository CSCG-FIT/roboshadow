"""Import the supplied rattan coaster for F2 L1 as one Z-up PBR mesh.

The Sketchfab GLB is a Y-up assembly of 37 nodes sharing one material. Nodes
are merged into a single textured mesh, centred, turned Z-up and scaled to a
110 mm diameter; contact is a flat disc of the measured thickness.

    .venv-sim/bin/python scripts/assets/import-f2-coaster.py tasks/f2/coaster.glb
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
DEST = ASSETS / "tasks/f2/coaster-v1"
DIAMETER_M = 0.110
MASS_KG = 0.040
MAX_TEXTURE = 2048


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shrink(image):
    if image is None or max(image.size) <= MAX_TEXTURE:
        return image
    ratio = MAX_TEXTURE / max(image.size)
    return image.resize(
        tuple(max(1, round(s * ratio)) for s in image.size), Image.LANCZOS
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    length = struct.unpack_from("<I", raw, 12)[0]
    document = json.loads(raw[20 : 20 + length])
    attribution = document["asset"].get("extras", {})
    scene = trimesh.load(args.source, force="scene", process=False)
    upright = np.eye(4)
    upright[:3, :3] = Rotation.from_euler("x", 90, degrees=True).as_matrix()
    meshes = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name].copy(include_cache=True)
        mesh.apply_transform(upright @ transform)
        meshes.append(mesh)
    everything = trimesh.util.concatenate(meshes)
    bounds = everything.bounds
    center = np.array([bounds[:, 0].mean(), bounds[:, 1].mean(), bounds[0, 2]])
    scale = DIAMETER_M / float(max(everything.extents[:2]))
    vertices, faces, uvs, normals = [], [], [], []
    offset = 0
    for mesh in meshes:
        vertices.append((mesh.vertices - center) * scale)
        faces.append(mesh.faces + offset)
        uvs.append(mesh.visual.uv)
        normals.append(mesh.vertex_normals)
        offset += len(mesh.vertices)
    source_material = meshes[0].visual.material
    material = trimesh.visual.material.PBRMaterial(
        name="coaster",
        baseColorTexture=shrink(source_material.baseColorTexture),
        metallicRoughnessTexture=shrink(source_material.metallicRoughnessTexture),
        normalTexture=shrink(source_material.normalTexture),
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
    # Sit the coaster's underside exactly on z=0 of the asset frame.
    merged.apply_translation([0, 0, -merged.bounds[0, 2]])
    thickness = float(merged.extents[2])
    DEST.mkdir(parents=True, exist_ok=True)
    visual = DEST / "visual.glb"
    visual.write_bytes(merged.export(file_type="glb"))
    reloaded = trimesh.load(visual, force="scene", process=False)
    if len(list(reloaded.graph.nodes_geometry)) != 1:
        raise ValueError("Export must produce a single mesh node")
    collision = [
        {
            "shape": "cylinder",
            "size": [DIAMETER_M, DIAMETER_M, thickness],
            "position": [0, 0, thickness / 2],
        }
    ]
    manifest = {
        "revision": "f2-coaster-v1",
        "source": "user attachment in tasks/f2",
        "source_filename": args.source.name,
        "source_sha256": digest(args.source),
        "attribution": attribution,
        "script": "scripts/assets/import-f2-coaster.py",
        "visual": {
            "file": "visual.glb",
            "sha256": digest(visual),
            "triangles": len(merged.faces),
            "textures_max_px": MAX_TEXTURE,
        },
        "collision": {
            "parts": collision,
            "method": "flat disc of the mesh's outer diameter and measured thickness; the weave relief is visual only",
        },
        "size_m": merged.extents.tolist(),
        "bounds_m": merged.bounds.tolist(),
        "thickness_m": thickness,
        "normalization": {
            "uniform_scale": scale,
            "source_up_to_world": "glTF +Y to scene +Z",
            "origin": "disc centre on the underside",
        },
        "mass_kg": MASS_KG,
        "mass_note": "40 g rattan coaster estimate; used as a static fixture",
    }
    (DEST / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    (DEST / "ATTRIBUTION.md").write_text(
        f"# {attribution.get('title', 'Coaster')}\n\nAuthor: {attribution.get('author', 'Not specified')}\n\n"
        f"Source: {attribution.get('source', 'User attachment')}\n\nLicense: {attribution.get('license', 'Not specified')}\n\n"
        f"Changes: 37 source nodes merged into one Z-up mesh, centred and uniformly scaled to a {DIAMETER_M * 1000:.0f} mm "
        "diameter; textures capped at 2048 px. Flat disc contact added. The original file is kept alongside as "
        f"`{args.source.name}`.\n"
    )
    print(
        json.dumps(
            {
                "size_m": manifest["size_m"],
                "thickness_m": thickness,
                "triangles": len(merged.faces),
                "bytes": visual.stat().st_size,
            }
        )
    )


if __name__ == "__main__":
    main()
