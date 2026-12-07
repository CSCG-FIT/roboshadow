"""M1 procedural mug/bowl pool: selection by seed and scene assets."""

import json
from functools import lru_cache

import numpy as np

from sim_exam.paths import asset_root

POOL = "tasks/d3/vessels-v1"
GEOMETRIC = ("chip", "handle_broken", "handle_missing")
APPEARANCE = ("stain", "crack")


@lru_cache(maxsize=1)
def manifest():
    return json.loads((asset_root() / POOL / "manifest.json").read_text())


def pool(split):
    return [r for r in manifest()["items"] if r["split"] == split]


def select(rng, split, count, defects, allowed):
    """Pick ``defects`` defective items of the allowed classes, rest acceptable."""
    items = pool(split)
    bad = [r for r in items if r["defect"] in allowed]
    good = [r for r in items if r["defect"] == "none"]
    if defects > len(bad) or count - defects > len(good):
        raise ValueError("M1 vessel pool is too small for this scene")
    chosen = [bad[i] for i in rng.choice(len(bad), defects, replace=False)]
    chosen += [good[i] for i in rng.choice(len(good), count - defects, replace=False)]
    order = rng.permutation(count)
    return [chosen[i] for i in order]


def vessel_asset(record, *, hidden, mug_grasp_angles=None):
    """Scene asset: authored PBR visual, compact convex contacts, grasp hints."""
    mug = record["kind"] == "mug"
    chip_depth = record.get("chip_depth_below_rim_m", 0.0)
    # Grip height hint: the intact wall below any chip, near the centre of
    # mass so gravity barely twists the grip.
    from_top = max(0.028, chip_depth + 0.005) if mug else max(0.016, chip_depth + 0.004)
    # Quantization must keep the entire safety gap below the damaged rim.
    from_top = np.ceil(from_top * 10000 - 1e-10) / 10000
    path = f"{POOL}/{record['file']}"
    return {
        "id": record["id"],
        "size": record["size_m"],
        "bounds": record["bounds_m"],
        "color": "#e4e0d3",
        # A 50 g bowl slid ahead of the first finger into an off-centre grip.
        "mass": 0.09 if mug else 0.08,
        "visual": [
            {
                "shape": "mesh",
                "path": path,
                "sha256": record["sha256"],
                "preserve_material": True,
                "preserve_vertex_normals": True,
            }
        ],
        "preserve_material": True,
        "collision": [
            {"shape": "convex", "vertices": c["vertices"], "faces": c["faces"]}
            for c in record["collision"]
        ],
        "pool": record["split"],
        "provenance": {
            "kind": "procedural_d3_vessel",
            "manifest": f"{POOL}/manifest.json",
            "generator": record["generator"],
            "measured_defect": record["measured"],
            "pixel_qualification": "pending",
        },
        "kind": record["kind"],
        "defect": record["defect"],
        "requires_active_view": hidden,
        "contact_dimension": 6,
        # Glazed ceramic on the rubber finger pads; 0.8 let 6 N grips slip.
        "friction": 1.0,
        # Resists the piece pivoting about the jaw axis (the contact normal):
        # at 0.003 m mugs and bowls swung ~40 deg in the grip and were set
        # down tilted. ~0.01 m matches a pad patch of a few millimetres.
        "torsional_friction": 0.01,
        # Grasp hints stored with the asset (part of the recorded scene, not
        # used in scoring): a moderate preload reached by a slow, fine closure,
        # grip height, tilts, directions and sites.
        "grasp_preload_n": 6.0,
        "grasp_opening_step_m": 0.0001,
        "grasp_close_steps": 200,
        "grasp_from_top_m": round(float(from_top), 4),
        "grasp_tilts_deg": [65, 75, 85, 50] if mug else [85, 75, 65, 50, 35],
        "grasp_ik_attempts": 6,
        "grasp_clearance_check_m": 0.10,
        "grasp_joint_margin_rad": 0.10,
        # Both fingers away from the handle along local +x (or along the
        # level's mug_grasp_angles_deg chords).
        "grasp_directions": _mug_directions(mug_grasp_angles)
        if mug
        else _bowl_directions(record),
        "grasp_sites": _sites(record, from_top, mug, mug_grasp_angles),
        **({} if mug else {"orientation_symmetries": _z_symmetries(12)}),
    }


def _z_symmetries(steps):
    return [
        [0.0, 0.0, float(np.sin(a / 2)), float(np.cos(a / 2))]
        for a in np.arange(steps) * 2 * np.pi / steps
    ]


def _mug_directions(angles):
    if angles is None:
        return [[0, 1, 0]]
    return [
        [0.0, 1.0, 0.0]
        if angle == 90
        else [float(np.cos(np.deg2rad(angle))), float(np.sin(np.deg2rad(angle))), 0.0]
        for angle in angles
    ]


def _sites(record, from_top, mug, mug_grasp_angles=None):
    """Contact-centre grasp sites on the axis at the grip height."""
    z = record["rim_height_above_origin_m"] - from_top
    axes = [[0.0, 1.0, 0.0]] if mug else _bowl_directions(record)
    if mug and mug_grasp_angles is not None:
        axes = _mug_directions(mug_grasp_angles)
    tilts = [65, 75, 85, 50] if mug else [85, 75, 65, 50, 35]
    return [
        {
            "position": [0.0, 0.0, round(float(z), 5)],
            "closing_axis": axis,
            "width_m": float(record["grasp_width_m"]),
            "tilts_deg": tilts,
            "approach_signs": [-1, 1],
            "tcp_depth_m": 0.0 if mug else 0.010,
            # Open just wider than the piece.
            "opening_m": min(0.07, float(record["grasp_width_m"]) + 0.012),
        }
        for axis in axes
    ]


def _bowl_directions(record):
    """Closing axes through opposite 45 deg collision sectors' centres, so a
    finger never presses on a seam between two pieces (that drew >50 N
    internal contact forces). A chipped bowl keeps both fingers >= 45 deg from
    the notch, where a finger wedged between the fracture faces."""
    angles = (np.arange(4) + 0.5) * np.pi / 4
    if record["defect"] == "chip":
        chip = np.radians(record["measured"]["azimuth_deg"])
        gap = np.abs(np.angle(np.exp(1j * 2 * (angles - chip)))) / 2
        angles = angles[gap >= np.pi / 4]
    return [[float(np.cos(a)), float(np.sin(a)), 0.0] for a in angles]
