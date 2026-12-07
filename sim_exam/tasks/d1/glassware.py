"""Supplied laboratory vessels, calibrated in metres and millilitres."""

import json
from functools import lru_cache

import numpy as np

from sim_exam.core.fluid_volume import fill_height, inside, sample_water, volume_curve
from sim_exam.paths import asset_root
from sim_exam.tasks.common.object_geometry import convex

FOLDER = "tasks/c2/glassware-v2"
# Re-exported for existing D1 callers.
__all__ = ["catalog", "fill_height", "inside", "sample_water", "vessel", "volume_curve"]


@lru_cache(maxsize=1)
def catalog():
    return json.loads((asset_root() / FOLDER / "manifest.json").read_text())


def vessel(kind, split):
    source = catalog()
    info = source["vessels"][kind]
    profile = np.asarray(info["profile"])
    # Rigid contacts use hollow annular convex sectors. Water uses the complete
    # authored triangle shell; a single convex hull would seal the opening.
    parts = [
        {
            "shape": "cylinder",
            "size": [2 * profile[0, 2]] * 2 + [info["floor_m"]],
            "position": [0, 0, info["floor_m"] / 2],
            "collision_mode": "rigid",
        }
    ]
    heights = np.unique(np.r_[profile[0, 0], np.linspace(0.008, profile[-1, 0], 13)])
    inner = np.interp(heights, profile[:, 0], profile[:, 1])
    outer = np.interp(heights, profile[:, 0], profile[:, 2])
    for i in range(len(heights) - 1):
        for angle in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            vertices = [
                [r * np.cos(a), r * np.sin(a), h]
                for h, ri, ro in [
                    (heights[i], inner[i], outer[i]),
                    (heights[i + 1], inner[i + 1], outer[i + 1]),
                ]
                for a in [angle - np.pi / 24, angle + np.pi / 24]
                for r in [ri, ro]
            ]
            parts.append({**convex(vertices), "collision_mode": "rigid"})
    mesh = {
        "shape": "mesh",
        "path": f"{FOLDER}/{kind}.glb",
    }
    parts.append(
        {**mesh, "triangle_mesh": True, "collision_mode": "fluid", "friction": 0.0}
    )
    # The TCP is at the fingertip; the contact pad extends toward the wrist.
    # Put that pad around the straight neck, below the rolled rim. Pinching
    # the tapered 250 mL band instead pushes the flask down during lifting.
    grasp_z = info["rim_m"] - 0.017 if kind == "erlenmeyer" else info["rim_m"] * 0.6
    contact_z = grasp_z
    width = 2 * float(np.interp(contact_z, profile[:, 0], profile[:, 2]))
    return {
        "id": f"c2-water-{kind}-v2-{split}",
        "size": info["size_m"],
        "bounds": info["bounds_m"],
        "color": "#dceaf0",
        "mass": 0.13 if kind == "erlenmeyer" else 0.10,
        "center_of_mass": info["center_of_mass_m"],
        "inertia": (
            np.asarray(info["unit_mass_inertia_m2"])
            * (0.13 if kind == "erlenmeyer" else 0.10)
        ).tolist(),
        "pool": split,
        "visual": [{**mesh, "preserve_material": True}],
        "preserve_material": True,
        "material_extensions": info["material_extensions"],
        "collision": parts,
        "friction": 0.65,
        "torsional_friction": 0.004,
        "contact_dimension": 4,
        "grasp_preload_n": 8.0,
        "cavity_profile": info["profile"],
        "marks_ml": info["marks_ml"],
        "label_heading_rad": info["label_heading_rad"],
        "cavity": {
            "radius_m": info["mouth_radius_m"],
            "bottom_m": info["floor_m"],
            "top_m": info["rim_m"],
        },
        "grasp_sites": [
            {
                "name": "body_y",
                "position": [0, 0, grasp_z],
                "closing_axis": [0, 1, 0],
                "width_m": width,
                "tilts_deg": [0, 15, 30, 45, 60, 75],
                "tcp_depth_m": 0.012 if kind == "erlenmeyer" else 0.0,
            }
        ],
        "provenance": {
            "source": source["source_archive"],
            "sha256": source["source_archive_sha256"],
            "license": source["license"],
            "mesh_sha256": info["mesh_sha256"],
            "calibration": source["calibration"],
        },
    }
