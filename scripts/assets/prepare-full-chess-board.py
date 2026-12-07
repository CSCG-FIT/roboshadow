"""Rebuild a continuous PBR board surface; retain the original mesh and grid."""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sim_exam.io import atomic_bytes, atomic_json  # noqa: E402
from sim_exam.paths import asset_root, source_path  # noqa: E402
from sim_exam.tasks.s1.geometry import FILE_PIXELS, RANK_PIXELS  # noqa: E402


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="New texture review directory"
    )
    args = parser.parse_args()
    root = asset_root()
    if (root / "RELEASE").exists():
        raise ValueError("Use assets dev; published releases are read-only")
    args.output.mkdir(parents=True, exist_ok=False)
    dest = root / "tasks/a3/chinese_chess"
    original = source_path("tasks/a3/chinese_chess/source.glb")
    manifest = json.loads((dest / "manifest.json").read_text())
    if digest(original) != manifest["source_sha256"]:
        raise ValueError("Chess source checksum mismatch")
    supplied = trimesh.load(original, force="scene")
    board = supplied.geometry["checkerboard_chinese_chess_0"].copy()
    material = copy.deepcopy(board.visual.material)
    original_color = np.asarray(material.baseColorTexture.convert("RGB"), float)
    size = 2048

    source = source_path("render/offline-materials/source/wood_table_001")
    provenance = json.loads((source / "provenance.json").read_text())
    maps = {}
    # One uninterrupted photograph crop for the entire playing surface. No
    # circular repair masks, repeated short strips or source-piece shading.
    crop = [64, 192, 512, 1024]
    x, y, width, height = crop
    for entry in provenance["maps"]:
        path = source / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Wood source checksum mismatch: {path}")
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        pixels = (
            cv2.cvtColor(raw, cv2.COLOR_BGR2RGB).astype(float) / np.iinfo(raw.dtype).max
        )
        maps[entry["role"]] = cv2.resize(
            pixels[y : y + height, x : x + width], (size, size)
        )
    luma = maps["diff"] @ [0.2126, 0.7152, 0.0722]
    grain = np.log(np.maximum(luma, 0.01))
    grain -= gaussian_filter(grain, 70)
    grain = np.clip(grain / grain.std(), -3, 3)
    color = np.array([0.63, 0.445, 0.30]) * (1 + 0.065 * grain[..., None])

    # Redraw the exact scoring grid. River glyphs are extracted as ink only;
    # no old wood, highlights, normals or baked shadows survive underneath.
    ink_image = Image.new("L", (size, size))
    draw = ImageDraw.Draw(ink_image)
    xs, ys = sorted(FILE_PIXELS), list(RANK_PIXELS)
    for yy in ys:
        draw.line((xs[0], yy, xs[-1], yy), fill=255, width=5)
    for xx in xs:
        for a, b in [(ys[0], ys[4]), (ys[5], ys[-1])]:
            draw.line((xx, a, xx, b), fill=255, width=5)
    for a, b in [(0, 2), (7, 9)]:
        draw.line((xs[3], ys[a], xs[5], ys[b]), fill=255, width=5)
        draw.line((xs[5], ys[a], xs[3], ys[b]), fill=255, width=5)
    ink = np.asarray(ink_image, float) / 255
    original_luma = original_color @ [0.2126, 0.7152, 0.0722]
    river = np.zeros_like(ink)
    river[955:1088, 230:1810] = np.clip(
        (80 - original_luma[955:1088, 230:1810]) / 50, 0, 1
    )
    ink = np.maximum(ink, river)

    # A continuous wooden outer frame, with a narrow dark inlay. Its border
    # sits outside all playable intersections, including the two back ranks.
    frame_image = Image.new("L", (size, size))
    frame_draw = ImageDraw.Draw(frame_image)
    frame_draw.rectangle((42, 42, 2005, 2005), outline=255, width=13)
    frame = np.asarray(frame_image, float) / 255
    ink = np.maximum(ink, frame)
    color = (
        color * (1 - ink[..., None]) + np.array([0.17, 0.105, 0.065]) * ink[..., None]
    )

    normal = maps["nor_gl"] * 2 - 1
    normal[..., :2] *= 0.13
    # A shallow 30 micrometre engraving, not token-shaped relief. Image rows
    # run opposite glTF's V axis, hence the Y-gradient sign below.
    engraving = gaussian_filter(ink, 1) * -0.00003
    dy, dx = np.gradient(engraving, 0.5 / size)
    normal[..., 0] -= dx
    normal[..., 1] += dy
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    source_rough = maps["rough"].mean(2)
    wood_rough = np.clip(
        0.44 + 0.24 * (source_rough - source_rough.mean()) - 0.009 * grain, 0.32, 0.56
    )
    # The dark lines and lettering are lacquer over the wood: dielectric
    # highlights are tighter than the satin wooden surface, without metallic
    # colour or highlights baked into the base texture.
    lacquer_rough = np.clip(0.17 + 0.015 * grain, 0.13, 0.22)
    rough = wood_rough * (1 - ink) + lacquer_rough * ink
    packed = np.stack([np.ones_like(rough), rough, np.zeros_like(rough)], -1)
    textures = {
        "baseColorTexture": color,
        "normalTexture": normal * 0.5 + 0.5,
        "metallicRoughnessTexture": packed,
    }
    for name, pixels in textures.items():
        image = Image.fromarray(np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8))
        setattr(material, name, image)
        image.save(args.output / f"{name}.png")
    material.baseColorFactor = [1.0, 1.0, 1.0, 1.0]
    material.metallicFactor = 0.0
    material.roughnessFactor = 1.0
    material.occlusionTexture = None
    rotation = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)
    board.vertices = np.asarray(board.vertices) @ rotation.T
    board.vertices -= board.bounds.mean(0)
    board.vertices /= board.extents
    board.visual.material = material
    board.export(dest / "board-full.glb")
    manifest["board_derivation"] = (
        "Original normalized full-board mesh; continuous photographed wood PBR with exact grid and source river ink."
    )
    manifest["full_board"] = {
        "file": "board-full.glb",
        "sha256": digest(dest / "board-full.glb"),
        "method": "Continuous wood over the whole board, exact redrawn grid, extracted river ink, rebuilt normals, satin wood and glossier nonmetallic lacquer lines; no baked-piece patch repair.",
        "finish": {
            "wood_roughness": [0.32, 0.56],
            "lacquer_roughness": [0.13, 0.22],
            "metallic": 0,
        },
        "file_pixels": xs,
        "rank_pixels": ys,
        "texture_resolution": [size, size],
        "wood_source": provenance,
        "wood_crop_xywh": crop,
        "generator": "scripts/assets/prepare-full-chess-board.py",
        "recipe_sha256": digest(Path(__file__)),
    }
    atomic_json(dest / "manifest.json", manifest)
    atomic_bytes(
        dest / "LICENSE.md",
        (
            "# Chinese Chess\n\n"
            "Original mesh and piece artwork by chung_the_artist, CC BY 4.0.\n\n"
            f"Source: {manifest['source']}\n\n"
            "License: https://creativecommons.org/licenses/by/4.0/\n\n"
            "Changes: extracted pieces, normalized dimensions and cropped piece PBR atlases. "
            "The full-board mesh and UVs are retained, with continuous photographed wood, "
            "redrawn grid and original river lettering extracted as ink. "
            "The old token textures and their patch repairs are not used on the board.\n\n"
            "Board wood: wood_table_001 by Dimitrios Savva and Rico Cilliers, Poly Haven, CC0.\n\n"
            "https://polyhaven.com/a/wood_table_001\n\n"
            "https://creativecommons.org/publicdomain/zero/1.0/legalcode\n"
        ).encode(),
    )
    atomic_json(args.output / "manifest.json", manifest["full_board"])
    print(dest / "board-full.glb")


if __name__ == "__main__":
    main()
