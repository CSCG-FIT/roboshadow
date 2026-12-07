"""Build A1/B4 satin paint, coloured stain and clear-finished wood PBR maps.

``--a1`` builds only the base-colour maps of A1's own paint colours
(task.yaml ``paint_colors``) into ``tasks/a1/paint/<split>/`` with the same
recipe; the shared maps under ``common/wood-pbr`` are left untouched.
"""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sim_exam.paths import asset_root, source_path  # noqa: E402
from sim_exam.tasks.common.object_geometry import PALETTE  # noqa: E402
from sim_exam.tasks.common.wood_appearance import FOLDER  # noqa: E402


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, pixels):
    Image.fromarray(np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8)).save(path)


PAINT = ("paint", 0.018, 0.06, 0.38)


def split_crops():
    """Provenance, crop rectangles and per split (resized maps, fibre grain)."""
    source = source_path("render/offline-materials/source/wood_table_001")
    provenance = json.loads((source / "provenance.json").read_text())
    maps = {}
    for entry in provenance["maps"]:
        path = source / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Source checksum mismatch: {path}")
        pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        maps[entry["role"]] = (
            cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB).astype(np.float32)
            / np.iinfo(pixels.dtype).max
        )
    # Separate, joint-free board crops retain real irregular fibres. The source
    # colour/lighting is removed; each task keeps its existing colour vocabulary.
    crops = {"train": [64, 192, 512, 1024], "test": [1472, 768, 512, 1024]}
    result = {}
    for split, (x, y, width, height) in crops.items():
        crop = {
            key: cv2.resize(
                value[y : y + height, x : x + width],
                (1024, 1024),
                interpolation=cv2.INTER_AREA,
            )
            for key, value in maps.items()
        }
        luma = crop["diff"] @ np.array([0.2126, 0.7152, 0.0722])
        grain = np.log(np.maximum(luma, 0.01))
        grain -= gaussian_filter(grain, 40)
        grain = np.clip(grain / max(float(grain.std()), 1e-6), -2.5, 2.5)
        result[split] = (crop, grain)
    return provenance, crops, result


def main():
    if "--a1" in sys.argv[1:]:
        return a1_paints()
    root = asset_root()
    if (root / "RELEASE").exists():
        raise SystemExit("Use assets dev and SIM_EXAM_ASSETS; releases are read-only")
    provenance, crops, splits = split_crops()
    dest = root / FOLDER
    dest.mkdir(parents=True, exist_ok=True)
    records = {}
    for split, (crop, grain) in splits.items():
        source_rough = crop["rough"].mean(axis=2)
        source_rough -= source_rough.mean()
        for finish, contrast, normal_strength, roughness in [
            PAINT,
            ("stain", 0.035, 0.09, 0.43),
            ("wood", 0.045, 0.12, 0.46),
        ]:
            folder = dest / split / finish
            folder.mkdir(parents=True, exist_ok=True)
            normal = crop["nor_gl"] * 2 - 1
            normal[..., :2] *= normal_strength
            normal /= np.linalg.norm(normal, axis=2, keepdims=True)
            save(folder / "normal.png", normal * 0.5 + 0.5)
            rough = np.clip(roughness + 0.12 * source_rough - 0.007 * grain, 0, 1)
            save(
                folder / "metallic-roughness.png",
                np.stack([np.ones_like(rough), rough, np.zeros_like(rough)], axis=-1),
            )
            colors = {"cream": PALETTE["cream"]} if finish == "wood" else PALETTE
            for name, color in colors.items():
                rgb = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255
                save(folder / f"{name}.png", rgb * (1 + contrast * grain[..., None]))
            for path in sorted(folder.glob("*.png")):
                records[str(path.relative_to(dest))] = digest(path)
    manifest = {
        "generator": "scripts/assets/prepare-wood-materials.py",
        "recipe_sha256": digest(Path(__file__)),
        "source": provenance,
        "crops_xywh": crops,
        "resolution_px": [1024, 1024],
        "normal_convention": "OpenGL +Y",
        "colour_spaces": {
            "base": "sRGB",
            "normal": "linear",
            "roughness": "linear G; metallic B=0",
        },
        "geometry_displacement_m": 0.0,
        "derivation": "Photographed fibres under satin paint/stain/clear finish; separate train/test crops; no baked shadows",
        "files": records,
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {len(records)} PBR maps: {dest}")


def a1_paints():
    """Satin paint maps of A1's own colours, from the shared recipe and crops."""
    from sim_exam.tasks.p1.objects import PAINT_COLORS, PAINT_FOLDER

    root = asset_root()
    if (root / "RELEASE").exists():
        raise SystemExit("Use assets dev and SIM_EXAM_ASSETS; releases are read-only")
    provenance, crops, splits = split_crops()
    dest = root / PAINT_FOLDER
    records = {}
    _, contrast, _, _ = PAINT
    for split, (_, grain) in splits.items():
        folder = dest / split
        folder.mkdir(parents=True, exist_ok=True)
        for name, color in PAINT_COLORS.items():
            rgb = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255
            path = folder / f"{name}.png"
            save(path, rgb * (1 + contrast * grain[..., None]))
            records[str(path.relative_to(dest))] = digest(path)
    manifest = {
        "generator": "scripts/assets/prepare-wood-materials.py --a1",
        "recipe_sha256": digest(Path(__file__)),
        "source": provenance,
        "crops_xywh": crops,
        "resolution_px": [1024, 1024],
        "colour_space": "sRGB",
        "colours": PAINT_COLORS,
        "finish": "paint (normal and roughness: common/wood-pbr/<split>/paint)",
        "files": records,
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {len(records)} A1 paint maps: {dest}")


if __name__ == "__main__":
    main()
