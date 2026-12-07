"""Deterministic CC0-photo-derived PBR maps; no simulation geometry is changed."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from sim_exam.paths import asset_path, asset_root

ORIGIN = asset_root() / "render/offline-materials"
parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, default=ORIGIN)
options = parser.parse_args()
ROOT = options.output.resolve()
ROOT.mkdir(parents=True, exist_ok=True)
SOURCE = ROOT / "source" / "wood_table_001"
SIZE = 2048


def read_map(name):
    value = cv2.imread(str(SOURCE / name), cv2.IMREAD_UNCHANGED)
    if value is None:
        raise ValueError(name)
    maximum = np.iinfo(value.dtype).max
    return cv2.cvtColor(value, cv2.COLOR_BGR2RGB).astype(np.float32) / maximum


def periodic(value):
    """Remove the smooth component responsible for a tile's boundary jump."""
    rows, cols = value.shape
    boundary = np.zeros_like(value, dtype=np.float64)
    boundary[0, :] = value[-1, :] - value[0, :]
    boundary[-1, :] = -boundary[0, :]
    boundary[:, 0] += value[:, -1] - value[:, 0]
    boundary[:, -1] -= value[:, -1] - value[:, 0]
    yy, xx = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    denominator = (
        2 * np.cos(2 * np.pi * yy / rows) + 2 * np.cos(2 * np.pi * xx / cols) - 4
    )
    denominator[0, 0] = 1
    spectrum = np.fft.fft2(boundary) / denominator
    spectrum[0, 0] = 0
    return (value - np.fft.ifft2(spectrum).real).astype(np.float32)


def normalized(value):
    value = value - np.mean(value)
    return np.clip(value / max(float(value.std()), 1e-6), -3, 3)


def normal_rgb(xy):
    magnitude = np.sum(xy * xy, axis=2)
    z = np.sqrt(np.maximum(1 - magnitude, 0.01))
    n = np.dstack([xy, z])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n * 0.5 + 0.5


def save_rgb(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.round(np.clip(value, 0, 1) * 255).astype(np.uint8)).save(path)


def pack_maps(name, albedo, normals, roughness, scale):
    folder = ROOT / name
    folder.mkdir(exist_ok=True)
    save_rgb(folder / "base_color.png", albedo)
    save_rgb(folder / "normal_gl.png", normals)
    save_rgb(
        folder / "metallic_roughness.png",
        np.dstack([np.ones_like(roughness), roughness, np.zeros_like(roughness)]),
    )
    save_rgb(folder / "roughness.png", np.repeat(roughness[..., None], 3, axis=2))
    return {
        "base_color_texture": str((folder / "base_color.png").relative_to(ROOT)),
        "normal_texture": str((folder / "normal_gl.png").relative_to(ROOT)),
        "metallic_roughness_texture": str(
            (folder / "metallic_roughness.png").relative_to(ROOT)
        ),
        "roughness": 1.0,
        "texture_scale_m": scale,
        "normal_convention": "OpenGL +Y",
        "normal_scale": 1.0,
        "metallic": 0.0,
        "tint_with_asset_color": True,
        "grain_uv_axis": "v",
        "mean_baked_roughness": float(roughness.mean()),
        "mean_base_color_srgb": albedo.mean(axis=(0, 1), dtype=np.float64).tolist(),
    }


diff = read_map("wood_table_001_diff_2k.jpg")
normal = read_map("wood_table_001_nor_gl_2k.png") * 2 - 1
rough = read_map("wood_table_001_rough_2k.png").mean(axis=2)
luminance = diff @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
# 512 pixels correspond to 0.375 m of the calibrated 1.5 m source tile.
crop = (slice(512, 1024), slice(128, 640))
photo = periodic(luminance[crop] - gaussian_filter(luminance[crop], 12, mode="reflect"))
photo = cv2.resize(normalized(photo), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
rng = np.random.default_rng(20260920)
noise = normalized(
    gaussian_filter(rng.normal(size=(SIZE, SIZE)).astype(np.float32), 1.2, mode="wrap")
)
neutral = np.clip(0.960 + 0.008 * photo + 0.0015 * noise, 0.93, 0.99)
paint_xy = (
    np.stack(
        [
            cv2.resize(
                periodic(normal[crop][..., i]),
                (SIZE, SIZE),
                interpolation=cv2.INTER_CUBIC,
            )
            for i in [0, 1]
        ],
        axis=2,
    )
    * 0.18
)
paint_xy[..., 0] += 0.0012 * (np.roll(noise, -1, axis=1) - np.roll(noise, 1, axis=1))
paint_xy[..., 1] += 0.0012 * (np.roll(noise, -1, axis=0) - np.roll(noise, 1, axis=0))
paint_rough = cv2.resize(
    periodic(rough[crop] - gaussian_filter(rough[crop], 12)),
    (SIZE, SIZE),
    interpolation=cv2.INTER_CUBIC,
)
paint_rough = np.clip(
    0.52 + 0.013 * normalized(paint_rough) + 0.003 * noise, 0.47, 0.57
)
paint = pack_maps(
    "painted_wood",
    np.repeat(neutral[..., None], 3, axis=2),
    normal_rgb(paint_xy),
    paint_rough,
    0.375,
)
# Neutral table wood allows the original warm tabletop/fixture colour to tint
# real grain, without changing the authored colour semantics.
table_luma = np.clip(0.90 + 0.055 * normalized(luminance), 0.70, 0.985)
table_rough = np.clip(0.4 + 0.4 * rough, 0.4, 0.59)
table = pack_maps(
    "table_wood",
    np.repeat(table_luma[..., None], 3, axis=2),
    normal_rgb(normal[..., :2] * 0.40),
    table_rough,
    1.5,
)
manifest = {
    "schema": "robobench.offline-materials.v1",
    "painted_wood": paint,
    "table_wood": table,
    "provenance": "source/wood_table_001/provenance.json",
    "derivation": {
        "generator": "scripts/assets/generate-pbr-materials.py",
        "seed": 20260920,
        "paint_crop_pixels": {"x": 128, "y": 512, "width": 512, "height": 512},
        "resolution_px": SIZE,
        "paint_normal_xy_scale": 0.18,
        "table_normal_xy_scale": 0.40,
        "geometry_displacement_m": 0.0,
        "colour_policy": "Both neutral base maps multiply the existing asset colour; no colour label or physical asset is changed.",
    },
    "colour_spaces": {
        "base_color": "sRGB",
        "normal": "linear",
        "metallic_roughness": "linear; R=1, G=perceptual roughness, B=0",
    },
}
(ROOT / "materials.json").write_text(json.dumps(manifest, indent=2))
files = {
    str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
    for folder in ["painted_wood", "table_wood"]
    for p in (ROOT / folder).glob("*.png")
}
(ROOT / "generated-sha256.json").write_text(json.dumps(files, indent=2))
font = ImageFont.truetype(str(asset_path("fonts/DejaVuSans.ttf")), 20)
canvas = Image.new("RGB", (1200, 740), "#eee9de")
draw = ImageDraw.Draw(canvas)
for row, (name, item) in enumerate([("painted_wood", paint), ("table_wood", table)]):
    for col, (label, key) in enumerate(
        [
            ("Neutral albedo", "base_color_texture"),
            ("OpenGL normal", "normal_texture"),
            ("Roughness", "roughness_texture"),
        ]
    ):
        file = ROOT / (item[key] if key in item else f"{name}/roughness.png")
        tile = Image.open(file).resize((360, 320), Image.Resampling.LANCZOS)
        canvas.paste(tile, (20 + col * 400, 40 + row * 370))
        draw.text(
            (20 + col * 400, 10 + row * 370),
            name + " / " + label,
            font=font,
            fill="#22382c",
        )
canvas.save(ROOT / "map-preview.png")
print(
    json.dumps(
        {
            "manifest": str(ROOT / "materials.json"),
            "paint_roughness": float(paint_rough.mean()),
            "table_roughness": float(table_rough.mean()),
            "generated_files": len(files),
        },
        indent=2,
    )
)
