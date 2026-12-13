"""Bake reference-photo materials onto unchanged D1 Tripo P2 geometry and UVs.

Requires numpy, scipy, Pillow and trimesh from .venv-sim. Outputs are visual
review assets, not dimensioned collision assets. Reference detail is resampled
at 8K; PBR values are authored estimates, not measured material properties.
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
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
SOURCE = ASSETS / "tasks/d1/sources/tripo-p2-8k"
REFERENCES = ASSETS / "tasks/d1/sources/reference-design"
OUTPUT = ASSETS / "tasks/d1/sources/p2-reference-materials"
NAMES = [
    "cabinet-open-oak",
    "tableware-ceramic-cup",
    "stationery-tape-roll",
    "fruit-orange",
    "toiletries-small-bottle",
]
# Reference, crop (normalized), target sRGB, retained photo contrast, roughness.
PATCHES = {
    "oak": (0, (0.26, 0.26, 0.43, 0.39), (191, 158, 112), 0.85, 0.51),
    "ceramic": (1, (0.30, 0.35, 0.64, 0.64), (231, 224, 205), 0.9, 0.30),
    "foot": (1, (0.45, 0.84, 0.53, 0.85), (190, 169, 138), 0.5, 0.74),
    "tape": (2, (0.24, 0.61, 0.42, 0.73), (211, 171, 88), 0.5, 0.36),
    "paper": (2, (0.42, 0.30, 0.55, 0.38), (181, 158, 122), 0.8, 0.83),
    "orange": (3, (0.30, 0.32, 0.65, 0.62), (232, 118, 21), 0.45, 0.55),
    "plastic": (4, (0.45, 0.50, 0.56, 0.65), (229, 226, 211), 0.3, 0.44),
    "cap": (4, (0.39, 0.18, 0.44, 0.25), (120, 143, 114), 0.25, 0.52),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_glb(path):
    raw = path.read_bytes()
    length = struct.unpack_from("<I", raw, 12)[0]
    tree = json.loads(raw[20 : 20 + length])
    start = 20 + length
    size, kind = struct.unpack_from("<I4s", raw, start)
    assert kind == b"BIN\0"
    return tree, raw[start + 8 : start + 8 + size]


def patch(name):
    index, crop, target, contrast, rough = PATCHES[name]
    photo = Image.open(REFERENCES / (NAMES[index] + ".png")).convert("RGB")
    region = photo.crop(tuple(round(v * photo.size[i % 2]) for i, v in enumerate(crop)))
    region.save(OUTPUT / (name + "-sample.png"))
    rgb = np.asarray(region, dtype=np.float32)
    # Remove broad baked illumination while preserving photo-derived grain/pores.
    low = ndimage.gaussian_filter(
        rgb, (max(4, rgb.shape[0] / 9), max(4, rgb.shape[1] / 9), 0)
    )
    rgb = np.asarray(target) + (rgb - low) * contrast
    return rgb.astype(np.float32), rough


def sample(rgb, u, v):
    # Reflected tiles meet continuously without a hard repeat seam.
    u = 1 - np.abs(np.mod(u, 2) - 1)
    v = 1 - np.abs(np.mod(v, 2) - 1)
    coords = [v * (rgb.shape[0] - 1), u * (rgb.shape[1] - 1)]
    return np.stack(
        [ndimage.map_coordinates(rgb[:, :, c], coords, order=1) for c in range(3)],
        axis=-1,
    )


def bake(name):
    out = OUTPUT / name
    out.mkdir(parents=True, exist_ok=True)
    source = SOURCE / name / "model.glb"
    tree, binary = read_glb(source)
    mesh = trimesh.load(source, force="mesh", process=False)
    spec = importlib.util.spec_from_file_location(
        "e3_materials", ROOT / "scripts/assets/prepare-e3-prop-materials.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    positions, normals = module.surface_atlas(mesh, np.ones(3))
    low, high = mesh.bounds
    positions = (positions - low) / (high - low)
    patches = {key: patch(key) for key in PATCHES}
    size = 8192
    color = np.empty((size, size, 3), dtype=np.uint8)
    roughness = np.empty((size, size), dtype=np.uint8)
    # Interpolate the position atlas in strips to bound working memory.
    for start in range(0, size, 256):
        yy, xx = np.meshgrid(
            np.linspace(0, 2047, size)[start : start + 256],
            np.linspace(0, 2047, size),
            indexing="ij",
        )
        p = np.stack(
            [
                ndimage.map_coordinates(positions[:, :, c], [yy, xx], order=1)
                for c in range(3)
            ],
            axis=-1,
        )
        n = np.stack(
            [
                ndimage.map_coordinates(normals[:, :, c], [yy, xx], order=0)
                for c in range(3)
            ],
            axis=-1,
        )
        x, y, z = p.transpose(2, 0, 1)
        if name == NAMES[0]:
            # Width is local Z; depth is local X. Vertical boards run along Y.
            vertical = np.abs(n[:, :, 2]) > 0.65
            u = np.where(vertical, y * 1.2, z * 1.5)
            v = np.where(
                vertical, x * 2.2, np.where(np.abs(n[:, :, 1]) > 0.6, x * 2.2, y * 8)
            )
            rgb = sample(patches["oak"][0], u, v)
            rough = np.full(x.shape, 0.51)
        else:
            angle = np.arctan2(z - 0.5, x - 0.5) / (2 * np.pi)
            u, v = angle * 4, y * 2.5
            key = {
                NAMES[1]: "ceramic",
                NAMES[2]: "tape",
                NAMES[3]: "orange",
                NAMES[4]: "plastic",
            }[name]
            rgb = sample(patches[key][0], u, v)
            rough = np.full(x.shape, patches[key][1])
            if name == NAMES[1]:
                mask = y < 0.047
                rgb[mask] = sample(patches["foot"][0], u, v)[mask]
                rough[mask] = 0.74
            elif name == NAMES[2]:
                radius = np.sqrt((x - 0.5) ** 2 + (z - 0.5) ** 2)
                core = radius < 0.305
                rgb[core] = sample(patches["paper"][0], u, v)[core]
                rough[core] = 0.83
                # Exposed wound edges have very fine concentric striations.
                edge = (np.abs(n[:, :, 1]) > 0.65) & ~core
                rings = np.sin(radius * 2400) * 1.8
                rgb[edge] += rings[edge, None]
                rough[edge] = 0.46
            elif name == NAMES[3]:
                # Triplanar sampling avoids cylindrical pinching at the poles.
                weights = np.abs(n) ** 4
                weights /= np.maximum(weights.sum(axis=2, keepdims=True), 1e-8)
                rgb = (
                    sample(patches["orange"][0], z * 3, y * 3) * weights[:, :, 0, None]
                    + sample(patches["orange"][0], x * 3, z * 3)
                    * weights[:, :, 1, None]
                    + sample(patches["orange"][0], x * 3, y * 3)
                    * weights[:, :, 2, None]
                )
                stem = (y > 0.98) & ((x - 0.5) ** 2 + (z - 0.5) ** 2 < 0.007)
                rgb[stem] = [105, 95, 36]
                rough[stem] = 0.8
            else:
                mask = y > 0.785
                rgb[mask] = sample(patches["cap"][0], u, v)[mask]
                rough[mask] = 0.52
        detail = rgb.mean(axis=2) - ndimage.gaussian_filter(rgb.mean(axis=2), 2)
        rough += np.clip(detail * 0.0015, -0.025, 0.025)
        color[start : start + 256] = np.clip(rgb, 0, 255).astype(np.uint8)
        roughness[start : start + 256] = np.clip(rough * 255, 0, 255).astype(np.uint8)
    Image.fromarray(color).save(out / "basecolor-8k.png", compress_level=3)
    small = np.asarray(
        Image.fromarray(color).resize((4096, 4096), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    height = small.mean(axis=2) / 255
    dy, dx = np.gradient(ndimage.gaussian_filter(height, 0.65))
    strength = 1.7 if name == NAMES[3] else 0.65
    # Reject gradients at UV island/material borders: they are not surface relief.
    border = (np.abs(dx) + np.abs(dy)) > 0.035
    dx[border] = 0
    dy[border] = 0
    normal = np.stack([-dx * strength, dy * strength, np.ones_like(dx)], axis=-1)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    Image.fromarray(np.rint((normal + 1) * 127.5).astype(np.uint8)).save(
        out / "normal-4k.png", compress_level=3
    )
    rough = np.asarray(
        Image.fromarray(roughness).resize((4096, 4096), Image.Resampling.LANCZOS)
    )
    packed = np.stack([np.full_like(rough, 255), rough, np.zeros_like(rough)], axis=-1)
    Image.fromarray(packed).save(out / "metallic-roughness-4k.png", compress_level=3)
    files = ["basecolor-8k.png", "metallic-roughness-4k.png", "normal-4k.png"]
    # Append images; original geometry/accessor buffer bytes remain identical.
    result = bytearray(binary)
    for i, filename in enumerate(files):
        result.extend(b"\0" * ((-len(result)) % 4))
        payload = (out / filename).read_bytes()
        view = len(tree["bufferViews"])
        tree["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(result), "byteLength": len(payload)}
        )
        tree["images"][i] = {
            "bufferView": view,
            "mimeType": "image/png",
            "name": filename,
        }
        result.extend(payload)
    for material in tree["materials"]:
        pbr = material["pbrMetallicRoughness"]
        pbr.update(baseColorFactor=[1, 1, 1, 1], metallicFactor=0, roughnessFactor=1)
        material["normalTexture"]["scale"] = 1
        material["alphaMode"] = "OPAQUE"
    tree["buffers"][0]["byteLength"] = len(result)
    result.extend(b"\0" * ((-len(result)) % 4))
    encoded = json.dumps(tree, separators=(",", ":")).encode()
    encoded += b" " * ((-len(encoded)) % 4)
    glb = (
        struct.pack("<4sII", b"glTF", 2, 28 + len(encoded) + len(result))
        + struct.pack("<I4s", len(encoded), b"JSON")
        + encoded
        + struct.pack("<I4s", len(result), b"BIN\0")
        + result
    )
    (out / "model.glb").write_bytes(glb)
    check, check_bin = read_glb(out / "model.glb")
    original, _ = read_glb(source)
    assert check_bin[: len(binary)] == binary
    for field in ["meshes", "accessors", "nodes", "scenes"]:
        assert check[field] == original[field]
    info = dict(
        asset=name,
        source=str(source),
        source_sha256=digest(source.read_bytes()),
        output_sha256=digest(glb),
        geometry_uv_bytes_identical=True,
        reference=str(REFERENCES / (name + ".png")),
        reference_sha256=digest((REFERENCES / (name + ".png")).read_bytes()),
        metallic=0,
        albedo_size=8192,
        other_maps_size=4096,
        texture_detail="Resampled reference crops; authored PBR, not measured",
        patches=PATCHES,
        textures={f: digest((out / f).read_bytes()) for f in files},
    )
    (out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(name, "done; original geometry/UV binary verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", metavar="ASSET")
    args = parser.parse_args()
    if any(name not in NAMES for name in args.names):
        parser.error("Unknown asset; choose from: " + ", ".join(NAMES))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name in args.names or NAMES:
        bake(name)
