"""Build a wooden two-cradle rack with open space for a direct brush grasp."""

import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
DEST = ASSETS / "tasks/c1"


def main():
    parts = []

    def box(size, position):
        parts.append({"shape": "box", "size": size, "position": position})

    box([0.132, 0.052, 0.008], [0.028, 0, 0.004])
    for x, top, gap in [(-0.018, 0.115, 0.013), (0.080, 0.117, 0.010)]:
        box([0.010, 0.034, top - 0.008], [x, 0, (top + 0.008) / 2])
        for sign in [-1, 1]:
            box([0.010, 0.006, 0.014], [x, sign * (gap / 2 + 0.003), top + 0.007])
    meshes = []
    for part in parts:
        mesh = trimesh.creation.box(extents=part["size"])
        mesh.apply_translation(part["position"])
        meshes.append(mesh)
    joined = trimesh.util.concatenate(meshes)
    vertices = joined.triangles.reshape(-1, 3)
    uv = np.empty((len(vertices), 2))
    for i, (tri, normal) in enumerate(zip(joined.triangles, joined.face_normals)):
        axes = [j for j in range(3) if j != np.argmax(np.abs(normal))]
        uv[i * 3 : i * 3 + 3] = tri[:, axes] / 0.16 + [0.2, 0.4]
    mesh = trimesh.Trimesh(
        vertices=vertices, faces=np.arange(len(vertices)).reshape(-1, 3), process=False
    )
    wood = ASSETS / "station/appearance"
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.PBRMaterial(
            name="C1 satin wood brush rack",
            baseColorFactor=[1.0] * 4,
            metallicFactor=0.0,
            roughnessFactor=1.0,
            **{
                key: Image.open(wood / f"piece-tray-wood-v1-{key}.png").copy()
                for key in [
                    "baseColorTexture",
                    "normalTexture",
                    "metallicRoughnessTexture",
                ]
            },
        ),
    )
    mesh.export(DEST / "rack.glb")
    (DEST / "rack-collision.json").write_text(json.dumps(parts, indent=2) + "\n")
    manifest = {
        "generator": "scripts/assets/prepare-c1-rack.py",
        "geometry": "original two open cradles; metric coordinates; base origin on tabletop",
        "wood_source": json.loads((wood / "piece-tray-wood-v1.json").read_text()),
        "outputs": {
            name: hashlib.sha256((DEST / name).read_bytes()).hexdigest()
            for name in ["rack.glb", "rack-collision.json"]
        },
    }
    (DEST / "rack-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
