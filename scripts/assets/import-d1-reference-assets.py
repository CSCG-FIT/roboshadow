"""Install D1 P2 reference materials, partitioning the cabinet over existing bodies.

All source triangles are retained. Cabinet fragments reassemble at the original
board poses; collision bodies and task coordinates need no changes.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
SOURCE = ASSETS / "tasks/d1/sources/p2-reference-materials"
DEST = ASSETS / "tasks/d1/p2-reference-v1"
NAMES = [
    "cabinet-open-oak",
    "tableware-ceramic-cup",
    "stationery-tape-roll",
    "fruit-orange",
    "toiletries-small-bottle",
]


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    # Cabinet source -X is its back; the D1 cabinet back faces world +X.
    rotation = Rotation.from_euler("z", 180, degrees=True) * Rotation.from_euler(
        "x", 90, degrees=True
    )
    transform = np.eye(4)
    transform[:3, :3] = rotation.as_matrix()
    manifest = {
        "version": "d1-p2-reference-v1",
        "assets": {},
        "license": "User-requested Tripo P2.0 output; provider terms apply.",
        "collision": "Original task-authored bodies and shapes retained.",
    }
    for name in NAMES:
        src = SOURCE / name / "model.glb"
        mesh = trimesh.load(src, force="mesh", process=False)
        mesh.apply_transform(transform)
        center = mesh.bounds.mean(axis=0)
        mesh.apply_translation(-center)
        source_triangles = len(mesh.faces)
        exports = {}
        if name == NAMES[0]:
            mesh.apply_scale(np.array([0.22, 0.434, 0.376]) / mesh.extents)
            boards = [
                (f"shelf_floor_{i}", [0, 0, height - 0.188], [0.22, 0.434, 0.018])
                for i, height in enumerate([0.011, 0.189, 0.367])
            ]
            boards += [
                (f"shelf_side_{i}", [0, y, 0], [0.22, 0.018, 0.376])
                for i, y in enumerate([-0.208, 0.208])
            ]
            boards += [
                ("shelf_divider", [0, 0, 0], [0.22, 0.018, 0.376]),
                ("shelf_back", [0.101, 0, 0], [0.018, 0.434, 0.376]),
            ]
            distances = []
            for _, position, size in boards:
                delta = np.abs(mesh.triangles_center - position) - np.asarray(size) / 2
                distances.append(np.linalg.norm(np.maximum(delta, 0), axis=1))
            assignment = np.argmin(distances, axis=0)
            for i, (identity, position, _) in enumerate(boards):
                fragment = mesh.copy()
                fragment.update_faces(assignment == i)
                fragment.remove_unreferenced_vertices()
                fragment.apply_translation(-np.asarray(position))
                assert len(fragment.faces)
                exports[identity] = fragment
            assert sum(len(m.faces) for m in exports.values()) == source_triangles
        else:
            # Unit longest dimension, not unit cube: retain P2 shape proportions.
            mesh.apply_scale(1 / mesh.extents.max())
            exports[name] = mesh
        for identity, output in exports.items():
            path = DEST / (identity + ".glb")
            output.export(path)
            material = output.visual.material
            info = {
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "bounds": output.bounds.tolist(),
                "triangles": len(output.faces),
                "source_asset": name,
                "source_glb_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                "material_manifest": json.loads(
                    (SOURCE / name / "manifest.json").read_text()
                ),
                "textures": {
                    key: list(getattr(material, key).size)
                    for key in [
                        "baseColorTexture",
                        "normalTexture",
                        "metallicRoughnessTexture",
                    ]
                },
            }
            manifest["assets"][identity] = info
            print(identity, len(output.faces), flush=True)
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
