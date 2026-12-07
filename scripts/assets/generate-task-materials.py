"""Deterministic A1/B1 painted-wood textures, with separate train/test grain."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from PIL import Image

from sim_exam.paths import asset_root  # noqa: E402
from sim_exam.tasks.common.object_geometry import PALETTE

ASSETS = asset_root()


def main():
    out = ASSETS / "common/textures"
    out.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[:256, :256] / 256
    for split, seed in [("train", 17), ("test", 91)]:
        rng = np.random.default_rng(seed)
        grain = (
            0.035 * np.sin((x * 35 + 0.7 * np.sin(y * 7)) * np.pi)
            + 0.017 * np.sin((x * 170 + y * 2) * np.pi)
            + rng.normal(0, 0.009, (256, 256))
        )
        dy, dx = np.gradient(grain)
        normal = np.stack([-dx * 8, -dy * 8, np.ones_like(grain)], axis=-1)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        Image.fromarray(np.uint8(np.clip((normal + 1) * 127.5, 0, 255))).save(
            out / f"{split}-normal.png"
        )
        for name, color in PALETTE.items():
            rgb = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)])
            pixels = np.clip(
                rgb[None, None, :] * (1 + grain[:, :, None]), 0, 255
            ).astype(np.uint8)
            Image.fromarray(pixels).save(out / f"{split}-{name}.png")
    print(out)


if __name__ == "__main__":
    main()
