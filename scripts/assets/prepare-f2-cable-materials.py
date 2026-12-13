"""Author deterministic, metre-scaled PVC grain and restrained jacket printing."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_path, asset_root  # noqa: E402

ASSETS = asset_root()
DEST = ASSETS / "tasks/f2/cable-pvc-v1"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    width, height = 2048, 256
    rng = np.random.default_rng(4502)
    grain = gaussian_filter(rng.normal(size=(height, width)), 0.7, mode="wrap")
    grain /= grain.std()
    extrusion = gaussian_filter(rng.normal(size=(height, width)), (1, 14), mode="wrap")
    extrusion /= extrusion.std()
    rgb = np.clip(49 + 1.1 * grain + 0.6 * extrusion, 0, 255).astype(np.uint8)
    base = Image.fromarray(np.repeat(rgb[:, :, None], 3, axis=2))
    # Small grey ink, not a claim of a particular category or certification.
    printing = Image.new("L", (width, height))
    draw = ImageDraw.Draw(printing)
    font = ImageFont.truetype(str(asset_path("fonts/DejaVuSans.ttf")), 10)
    draw.text((550, 92), "PATCH CORD", font=font, fill=90, stroke_width=0)
    ink = np.asarray(printing, dtype=float) / 255
    pixels = np.array(base, float)
    pixels += ink[:, :, None] * 48
    Image.fromarray(pixels.astype(np.uint8)).save(DEST / "basecolor.png")
    # Subtle orange-peel PVC and extrusion marks in a tangent-space normal map.
    relief = grain + 0.35 * extrusion
    du = np.roll(relief, -1, axis=1) - np.roll(relief, 1, axis=1)
    dv = np.roll(relief, -1, axis=0) - np.roll(relief, 1, axis=0)
    normals = np.stack([-0.035 * du, -0.035 * dv, np.ones_like(relief)], axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    Image.fromarray(np.uint8(np.clip(normals * 0.5 + 0.5, 0, 1) * 255)).save(
        DEST / "normal.png"
    )
    rough = np.uint8(
        np.clip(0.34 + 0.025 * grain + 0.018 * extrusion, 0.24, 0.46) * 255
    )
    packed = np.stack([np.full_like(rough, 255), rough, np.zeros_like(rough)], axis=-1)
    Image.fromarray(packed).save(DEST / "metallic-roughness.png")
    manifest = {
        "revision": "f2-cable-pvc-v1",
        "source": "procedural PVC micrograin and generic PATCH CORD marking; no external images",
        "script": "scripts/assets/prepare-f2-cable-materials.py",
        "repeat_length_m": 0.16,
        "circumference_m": 2 * (0.0088 - 0.0025) + np.pi * 0.0025,
        "base_color_texture": "basecolor.png",
        "normal_texture": "normal.png",
        "metallic_roughness_texture": "metallic-roughness.png",
        "roughness_factor": 1.0,
        "metallic_factor": 0.0,
        "sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in DEST.glob("*.png")
        },
    }
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(DEST)


if __name__ == "__main__":
    main()
