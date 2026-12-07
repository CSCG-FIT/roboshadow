"""Fit the house3 blocks' first and last poses in the calibrated top camera.

  python scripts/assets/fit-r1-house3-poses.py SOURCE [--write]

SOURCE is the extracted recording (see import-r1-house3.py); the top frames
of ``fit.first_frames`` (blocks not yet touched) and ``fit.last_frames`` (the
house standing, arms clear) are used, the loss averaged over each set. Each block is
drawn as the 2-D hull of its projected convex collision parts (the shapes of
``r1-house3.json``, taken from the R3 import) through the real top camera of
``real-rig-calibration.json``, distortion included, far to near, and compared
with the block pixels: those that differ from the other frame (where the block
is not), split into teal and orange by hue.

First frame: every block rests on the table, so only x, y and the heading are
fitted, one block at a time near its seed pixel. Last frame: the house is fitted
as one: both pillars on the table, the arch on the pillar tops and the roof on
the arch, each with its own x, y and heading. Prints the poses and each fit's
loss (1 - IoU, summed over the colours in its window); ``--write`` stores them in
``r1-house3.json``. The fit is a visual estimate, not a measurement.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

RECIPE = Path(__file__).with_name("r1-house3.json")
RIG = ROOT / "sim_exam/tasks/common/real-rig-calibration.json"
COLOURS = {"teal": 1, "orange": 2}


def _module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "import_r1_house3", Path(__file__).with_name("import-r1-house3.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Camera:
    def __init__(self):
        spec = json.loads(RIG.read_text())["cameras"]["top"]
        i = spec["intrinsics"]
        self.matrix = np.array(
            [[i["fx"], 0, i["cx"]], [0, i["fy"], i["cy"]], [0, 0, 1]]
        )
        self.distortion = np.array(spec["distortion"]["coeffs"])
        self.world_to_camera = np.linalg.inv(np.array(spec["station_from_camera"]))

    def project(self, points):
        optical = points @ self.world_to_camera[:3, :3].T + self.world_to_camera[:3, 3]
        pixels, _ = cv2.projectPoints(
            optical, np.zeros(3), np.zeros(3), self.matrix, self.distortion
        )
        return pixels.reshape(-1, 2), float(optical[:, 2].mean())


def block_masks(image, background, threshold=28.0):
    """Teal and orange block pixels: unlike ``background`` and of block hue."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(float)
    other = cv2.cvtColor(background, cv2.COLOR_BGR2LAB).astype(float)
    changed = (np.linalg.norm(lab - other, axis=2) > threshold).astype(np.uint8)
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, saturation = hsv[:, :, 0], hsv[:, :, 1]
    return {
        # Shaded teal faces turn grey-green (hue down to ~45, low saturation).
        "teal": changed & (hue >= 40) & (hue <= 110),
        "orange": changed & (hue >= 3) & (hue <= 26) & (saturation >= 90),
    }


def render(camera, bodies, window):
    """Colour labels of ``bodies`` [(colour, parts, (p, R))] inside ``window``."""
    x0, y0, x1, y1 = window
    drawn = []
    for colour, parts, (position, rotation) in bodies:
        for vertices in parts:
            pixels, depth = camera.project(rotation.apply(vertices) + position)
            hull = cv2.convexHull(pixels.astype(np.float32)).reshape(-1, 2)
            drawn.append((depth, COLOURS[colour], hull))
    label = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for _, code, hull in sorted(drawn, key=lambda item: -item[0]):
        cv2.fillPoly(label, [np.round(hull - [x0, y0]).astype(np.int32)], code)
    return label


def loss(label, observed, window):
    x0, y0, x1, y1 = window
    total = 0.0
    for colour, code in COLOURS.items():
        seen = observed[colour][y0:y1, x0:x1]
        drawn = label == code
        union = np.logical_or(seen, drawn).sum()
        if union:
            total += 1 - np.logical_and(seen, drawn).sum() / union
    return float(total)


def minimise(objective, start, scales, rounds=3):
    """Nelder-Mead from ``start`` with an explicit simplex, shrinking per round."""
    x = np.asarray(start, float)
    scales = np.asarray(scales, float)
    value = objective(x)
    for _ in range(rounds):
        simplex = np.vstack([np.zeros(len(x)), np.eye(len(x))])
        result = minimize(
            lambda u, base=x: objective(base + u * scales),
            np.zeros(len(x)),
            method="Nelder-Mead",
            options={
                "initial_simplex": simplex,
                "xatol": 1e-3,
                "fatol": 1e-6,
                "maxfev": 6000,
            },
        )
        x, value = x + result.x * scales, float(result.fun)
        scales = scales / 3
    return x, value


def ray_to_plane(camera, pixel, height):
    normalized = cv2.undistortPoints(
        np.asarray(pixel, float).reshape(1, 1, 2), camera.matrix, camera.distortion
    ).reshape(2)
    camera_to_world = np.linalg.inv(camera.world_to_camera)
    ray = camera_to_world[:3, :3] @ np.r_[normalized, 1.0]
    origin = camera_to_world[:3, 3]
    return origin + ray * (height - origin[2]) / ray[2]


def pose(params, z):
    return np.array([params[0], params[1], z]), Rotation.from_euler("z", params[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    recipe = json.loads(RECIPE.read_text())
    helper = _module()
    camera = Camera()
    shapes = {
        name: helper.block_shape(spec)[0] for name, spec in recipe["blocks"].items()
    }
    parts = {
        name: [np.asarray(part["vertices"]) for part in shape["collision"]]
        for name, shape in shapes.items()
    }
    height = {name: shape["bounds"][1][2] for name, shape in shapes.items()}
    colour = {name: spec["paint"] for name, spec in recipe["blocks"].items()}
    fit = recipe["fit"]
    first, last = fit["first_frames"][0], fit["last_frames"][-1]
    frames = args.source / "frames"

    def image(index):
        names = [frames / f"cam_head-{index:05d}.{ext}" for ext in ("png", "jpg")]
        return cv2.imread(str(next(path for path in names if path.exists())))

    # Blocks differ from a frame where they are elsewhere: the house is not
    # yet built in the first frames, and every block has left its start in the
    # last ones.
    background = {"first": image(last), "last": image(first)}
    observed = {
        key: [
            block_masks(image(index), background[key]) for index in fit[f"{key}_frames"]
        ]
        for key in ("first", "last")
    }
    result = {
        "first": {"frame": first, "fitted_frames": fit["first_frames"]},
        "last": {"frame": last, "fitted_frames": fit["last_frames"]},
    }
    losses = {}

    # First frame: each block alone on the table near its seed pixel.
    for name, seed in fit["first_seed_px"].items():
        window = (seed[0] - 90, seed[1] - 90, seed[0] + 90, seed[1] + 90)
        alone = [
            {
                c: (masks[c] if c == colour[name] else np.zeros_like(m))
                for c, m in masks.items()
            }
            for masks in observed["first"]
        ]
        best = None
        start = ray_to_plane(camera, seed, height[name] / 2)[:2]
        for heading in np.deg2rad(np.arange(0, 180, 30)):

            def objective(p, name=name, window=window, alone=alone):
                label = render(
                    camera, [(colour[name], parts[name], pose(p, 0.0))], window
                )
                return float(np.mean([loss(label, masks, window) for masks in alone]))

            params, value = minimise(objective, [*start, heading], [0.004, 0.004, 0.3])
            if best is None or value < best[1]:
                best = (params, value)
        params, value = best
        result["first"][name] = {
            "position_m": [round(float(params[0]), 5), round(float(params[1]), 5), 0.0],
            "yaw_deg": round(float(np.rad2deg(params[2])), 2),
        }
        losses[f"first/{name}"] = round(value, 4)

    # Last frame: the house, with its stacking heights from the CAD shapes.
    seed = fit["last_seed_px"]
    window = (seed[0] - 130, seed[1] - 110, seed[0] + 130, seed[1] + 110)
    pillar_top = max(height["teal_pillar"], height["orange_pillar"])
    roof_z = pillar_top + height["arch"]
    centre = ray_to_plane(camera, seed, pillar_top)[:2]
    order = ["teal_pillar", "orange_pillar", "arch", "roof"]
    heights = {
        "teal_pillar": 0.0,
        "orange_pillar": 0.0,
        "arch": pillar_top,
        "roof": roof_z,
    }

    def house(p):
        return [
            (colour[name], parts[name], pose(p[3 * i : 3 * i + 3], heights[name]))
            for i, name in enumerate(order)
        ]

    def objective(p):
        label = render(camera, house(p), window)
        return float(
            np.mean([loss(label, masks, window) for masks in observed["last"]])
        )

    # Coarse: one rigid house (centre, heading, pillar spacing); fine: every
    # block free, so a block cannot settle turned against the rest.
    def rigid(q):
        cx, cy, heading, spacing = q
        along = np.array([np.cos(heading), np.sin(heading)]) * spacing / 2
        return np.array(
            [
                cx + along[0],
                cy + along[1],
                heading,
                cx - along[0],
                cy - along[1],
                heading,
                cx,
                cy,
                heading,
                cx,
                cy,
                heading,
            ]
        )

    best = None
    for heading in np.deg2rad(fit["last_heading_seeds_deg"]):
        for spacing in fit["last_pillar_spacings_m"]:
            q, value = minimise(
                lambda q: objective(rigid(q)),
                [*centre, heading, spacing],
                [0.004, 0.004, 0.1, 0.004],
            )
            if best is None or value < best[1]:
                best = (q, value)
    params, value = minimise(objective, rigid(best[0]), [0.002, 0.002, 0.05] * 4)
    for i, name in enumerate(order):
        p = params[3 * i : 3 * i + 3]
        result["last"][name] = {
            "position_m": [
                round(float(p[0]), 5),
                round(float(p[1]), 5),
                round(heights[name], 5),
            ],
            "yaw_deg": round(float(np.rad2deg(p[2])), 2),
        }
    losses["last/house"] = round(value, 4)
    result["fit_loss"] = losses
    print(json.dumps(result, indent=1))
    if args.write:
        recipe["poses"] = {**recipe["poses"], **result}
        RECIPE.write_text(json.dumps(recipe, indent=2) + "\n")


if __name__ == "__main__":
    main()
