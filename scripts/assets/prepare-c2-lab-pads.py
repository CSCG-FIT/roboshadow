"""Author round laboratory silicone pads with a fine moulded drainage grid."""

import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
DEST = ASSETS / "tasks/c2/lab-pad-v1"
DIAMETER, THICKNESS = 0.11, 0.002


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    n = 1024
    rng = np.random.default_rng(924)
    x, y = np.meshgrid(
        np.linspace(-DIAMETER / 2, DIAMETER / 2, n),
        np.linspace(DIAMETER / 2, -DIAMETER / 2, n),
    )
    grain = gaussian_filter(rng.normal(size=(n, n)), 0.65)
    grain /= grain.std()
    grid = np.maximum(
        np.exp(-0.5 * ((x + 0.002) % 0.004 - 0.002) ** 2 / 0.00015**2),
        np.exp(-0.5 * ((y + 0.002) % 0.004 - 0.002) ** 2 / 0.00015**2),
    )
    radius = np.hypot(x, y)
    grid *= radius < 0.049
    rim = np.exp(-0.5 * ((radius - 0.051) / 0.00025) ** 2)
    height = grain * 0.000002 - grid * 0.00007 - rim * 0.00004
    dy, dx = np.gradient(height, DIAMETER / (n - 1))
    normal = np.stack([-dx, dy, np.ones_like(dx)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    base = np.array([57, 76, 82]) + (grain * 0.6 - grid * 3)[..., None]
    rough = np.clip(0.83 + grain * 0.012, 0.75, 0.90)
    images = {}
    for name, pixels in {
        "basecolor": base,
        "normal": (normal + 1) * 127.5,
        "metallic-roughness": np.stack(
            [np.full_like(rough, 255), rough * 255, np.zeros_like(rough)], axis=-1
        ),
    }.items():
        images[name] = Image.fromarray(
            np.clip(np.rint(pixels), 0, 255).astype(np.uint8)
        )
        images[name].save(DEST / f"{name}.png")
    material = trimesh.visual.material.PBRMaterial(
        name="laboratory_moulded_silicone",
        baseColorTexture=images["basecolor"],
        normalTexture=images["normal"],
        metallicRoughnessTexture=images["metallic-roughness"],
        baseColorFactor=[255] * 4,
        roughnessFactor=1.0,
        metallicFactor=0.0,
    )
    # All visible geometry fits inside the physical 110 mm x 2 mm cylinder.
    profile = np.array(
        [
            [0, -0.001],
            [0.0546, -0.001],
            [0.055, -0.0006],
            [0.055, 0.0006],
            [0.0546, 0.001],
            [0, 0.001],
        ]
    )
    mesh = trimesh.creation.revolve(profile, sections=128)
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=mesh.vertices[:, :2] / DIAMETER + 0.5, material=material
    )
    mesh.export(DEST / "visual.glb")
    manifest = {
        "revision": "c2-lab-pad-v1",
        "generator": "scripts/assets/prepare-c2-lab-pads.py",
        "provenance": "Procedurally authored geometry and PBR maps; no external textures.",
        "size_m": [DIAMETER, DIAMETER, THICKNESS],
        "surface": "Dark blue-grey silicone, 4 mm moulded grid and fine matte grain.",
        "collision": "Flat cylindrical support. Shallow grid is visual normal detail only; no elastic deformation model.",
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(DEST.iterdir())
            if p.suffix in {".glb", ".png"}
        },
    }
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(DEST)


if __name__ == "__main__":
    main()
