"""Give the existing chess tray CC0 wood PBR maps without changing its shape."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
DEST = ASSETS / "station/appearance"
SOURCE = ASSETS / "render/offline-materials/source/wood_table_001"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    provenance = json.loads((SOURCE / "provenance.json").read_text())
    maps = {}
    for entry in provenance["maps"]:
        path = SOURCE / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Source map checksum mismatch: {path}")
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        maps[entry["role"]] = (
            cv2.cvtColor(raw, cv2.COLOR_BGR2RGB).astype(np.float32)
            / np.iinfo(raw.dtype).max
        )

    normal = maps["nor_gl"] * 2 - 1
    normal[..., :2] *= 0.25
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    rough = np.clip(0.29 + 0.18 * maps["rough"].mean(axis=2), 0.29, 0.47)
    packed = np.stack([np.ones_like(rough), rough, np.zeros_like(rough)], axis=2)

    def image(value):
        return Image.fromarray(np.rint(np.clip(value, 0, 1) * 255).astype(np.uint8))

    textures = {
        "baseColorTexture": image(maps["diff"]),
        "normalTexture": image(normal * 0.5 + 0.5),
        "metallicRoughnessTexture": image(packed),
    }
    for name, texture in textures.items():
        texture.save(DEST / f"piece-tray-wood-v1-{name}.png")

    old = trimesh.load(DEST / "piece_tray.glb", force="mesh")
    # The old palette exporter unrolled all triangles. Weld only for finding
    # the five existing wooden boards; positions and triangle surfaces stay exact.
    old.merge_vertices(merge_tex=True, merge_norm=True)
    parts = sorted(old.split(), key=lambda m: tuple(m.bounds.mean(axis=0)))
    if len(parts) != 5:
        raise ValueError("Expected the original floor and four rim boards")
    scene = trimesh.Scene()
    for index, part in enumerate(parts):
        part = trimesh.graph.smooth_shade(part)
        grain = np.eye(3)[np.argmax(part.extents)]
        uv = []
        for triangle, face_normal in zip(part.triangles, part.face_normals):
            # Stable box projection, aligned with each board's long grain.
            # Dominant-axis normals avoid seams on coplanar triangulations.
            dominant = np.argmax(abs(face_normal))
            n = np.eye(3)[dominant] * np.sign(face_normal[dominant])
            v = grain - n * np.dot(grain, n)
            if np.linalg.norm(v) < 0.1:
                v = np.eye(3)[(dominant + 1) % 3]
            u = np.cross(v, n)
            uv.extend(
                np.column_stack((triangle @ u, triangle @ v)) / 0.65
                + [0.22 + 0.11 * index, 0.45]
            )
        mesh = trimesh.Trimesh(
            vertices=part.triangles.reshape(-1, 3),
            faces=np.arange(len(part.faces) * 3).reshape(-1, 3),
            vertex_normals=part.vertex_normals[part.faces].reshape(-1, 3),
            process=False,
        )
        mesh.visual = trimesh.visual.texture.TextureVisuals(
            uv=np.asarray(uv),
            material=trimesh.visual.material.PBRMaterial(
                name="Satin finished brown wood",
                baseColorFactor=[1.0, 1.0, 1.0, 1.0],
                metallicFactor=0.0,
                roughnessFactor=1.0,
                **textures,
            ),
        )
        scene.add_geometry(mesh, node_name=f"wood_board_{index}")
    output = DEST / "piece_tray-wood-v1.glb"
    scene.export(output)
    manifest = {
        "source": provenance,
        "source_geometry": "piece_tray.glb",
        "source_geometry_sha256": digest(DEST / "piece_tray.glb"),
        "output": output.name,
        "sha256": digest(output),
        "generator": "scripts/assets/prepare-chess-tray.py",
        "derivation": {
            "base_color": "Original photographed wood diffuse; no painted highlights",
            "normal_xy_scale": 0.25,
            "roughness": "0.29 + 0.18 * source roughness; dielectric metallic=0",
            "uv_tile_m": 0.65,
            "uv_note": "Art-directed fine grain; source tile is 1.5m, not metrologically calibrated",
            "geometry": "Original five boards and rounded edges retained; crease normals rebuilt",
        },
        "physics": "No collider, dimensions, poses, mass, friction or scoring changes",
    }
    (DEST / "piece-tray-wood-v1.json").write_text(json.dumps(manifest, indent=2))
    print(output)


if __name__ == "__main__":
    main()
