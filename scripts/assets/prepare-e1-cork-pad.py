"""Bake ambientCG Cork004 CC0 PBR maps onto the 140 mm E1 coaster."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
DEST = ASSETS / "tasks/e1/cork-pad-v2"


def main():
    source = DEST / "source"
    provenance = json.loads((source / "provenance.json").read_text())
    for item in provenance["files"]:
        assert (
            hashlib.sha256((source / item["file"]).read_bytes()).hexdigest()
            == item["sha256"]
        )
    color = np.asarray(
        Image.open(source / "Cork004_1K-PNG_Color.png").convert("RGB"), float
    )
    # Keep the photographed flakes and pores; mute orange to sit beside the wood.
    grey = color.mean(axis=2, keepdims=True)
    color = (0.78 * color + 0.22 * grey) * np.array([0.91, 0.94, 0.96])
    normal = (
        np.asarray(
            Image.open(source / "Cork004_1K-PNG_NormalGL.png").convert("RGB"), float
        )
        / 127.5
        - 1
    )
    normal[:, :, :2] *= 0.55
    normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-6)
    rough = (
        np.asarray(
            Image.open(source / "Cork004_1K-PNG_Roughness.png").convert("L"), float
        )
        / 255
    )
    rough = np.clip(0.55 + rough * 0.4, 0.6, 0.95)
    maps = {
        "basecolor": np.concatenate([color, color * 0.88], axis=1),
        "normal": np.concatenate([(normal + 1) * 127.5] * 2, axis=1),
        "metallic-roughness": np.tile(
            np.stack(
                [np.full_like(rough, 255), rough * 255, np.zeros_like(rough)], axis=-1
            ),
            (1, 2, 1),
        ),
    }
    images = {}
    for name, pixels in maps.items():
        images[name] = Image.fromarray(
            np.rint(np.clip(pixels, 0, 255)).astype(np.uint8)
        )
        images[name].save(DEST / f"{name}.png")
    material = trimesh.visual.material.PBRMaterial(
        name="natural_cork_Cork004",
        baseColorTexture=images["basecolor"],
        normalTexture=images["normal"],
        metallicRoughnessTexture=images["metallic-roughness"],
        metallicFactor=0.0,
        roughnessFactor=1.0,
        baseColorFactor=[255] * 4,
    )
    spec = importlib.util.spec_from_file_location(
        "pad_geometry", ROOT / "scripts/assets/prepare-e1-pad.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    mesh = module.pad_mesh(material)
    mesh.apply_scale([1.4, 1.4, 1])
    side = mesh.visual.uv[:, 0] > 0.5
    mesh.visual.uv[side, 1] = 0.45 + mesh.visual.uv[side, 1] * (0.004 / 0.14)
    mesh.export(DEST / "visual.glb")
    manifest = {
        "revision": "e1-cork-pad-v2",
        "generator": "scripts/assets/prepare-e1-cork-pad.py",
        "provenance": provenance,
        "size_m": [0.14, 0.14, 0.004],
        "texture_coverage_m": 0.14,
        "normal_strength": 0.55,
        "collision_note": "140 x 140 x 4 mm flat support; cosmetic edge rounding inside the box, central support plane identical.",
        "files": {
            p.name: {
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "bytes": p.stat().st_size,
            }
            for p in sorted(DEST.iterdir())
            if p.suffix in {".png", ".glb"}
        },
    }
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(DEST)


if __name__ == "__main__":
    main()
