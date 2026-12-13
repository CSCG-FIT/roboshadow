"""T2 bail-handle kettle: the pouring vessel of the L3 water step.

Imported by ``scripts/assets/import-f1-kettle.py`` from the Sketchfab "Soviet
Kettle" (CC-BY-4.0) with its bail handle stood upright. The gripper pinches
the bail bar from above, across its thickness, so the loaded kettle hangs
below the pinch; tilting it for the pour turns the bar in the pads about their
normal, which pad friction resists. Rigid contacts use solid convex parts;
water contacts use the hollow cavity shell only.
"""

import json
from functools import lru_cache

from sim_exam.paths import asset_root

FOLDER = "tasks/f1/kettle-v1"


@lru_cache(maxsize=1)
def catalog():
    return json.loads((asset_root() / FOLDER / "manifest.json").read_text())


@lru_cache(maxsize=1)
def _collision():
    return json.loads((asset_root() / FOLDER / "kettle-collision.json").read_text())[
        "parts"
    ]


def kettle_asset(split):
    info = catalog()
    path = f"{FOLDER}/kettle.glb"
    shell = f"{FOLDER}/kettle-water-shell.glb"
    bar = info["bail_bar_center_m"]
    bar_size = info["bail_bar_size_m"]
    return {
        "id": f"f1-{split}-kettle",
        "size": info["size_m"],
        "bounds": info["bounds_m"],
        "color": "#d9dde0",
        "mass": info["mass_kg"],
        "center_of_mass": info["center_of_mass_m"],
        "inertia": info["inertia_kg_m2"],
        "pool": split,
        "friction": 1.0,
        "contact_dimension": 6,
        # Hanging 0.4 kg from a 12 mm bar by pad friction: the pads ratcheted
        # 11 mm along the bar during a 7 cm lift with the default soft contact,
        # so the bar uses the stiff reference of T1's lifted pan, a finite
        # torsional patch and the maximum pad preload.
        "torsional_friction": 0.02,
        "contact_solref": [0.005, 1.0],
        "contact_solref_mode": "raw",
        "visual": [
            {
                "shape": "mesh",
                "path": path,
                "mesh_sha256": info["files"]["kettle.glb"]["sha256"],
                "preserve_material": True,
            }
        ],
        "collision": [dict(p) for p in _collision()]
        + [
            {
                "shape": "mesh",
                "path": shell,
                "triangle_mesh": True,
                "collision_mode": "fluid",
                "friction": 0.0,
            }
        ],
        "preserve_material": True,
        "provenance": {
            "kind": "imported",
            "manifest": f"{FOLDER}/manifest.json",
            "source": info["source"],
            "license": info["license"],
        },
        "visual_collision_alignment": info["collision_note"],
        "cavity_profile": info["profile"],
        "grasp_preload_n": 9.5,
        "grasp_release_force_n": 11.0,
        "grasp_opening_step_m": 0.0002,
        "grasp_close_steps": 200,
        "grasp_require_open_clearance": True,
        "cartesian_carry_step_m": 0.0015,
        "grasp_sites": [
            {
                # Across the bail bar (bar along X, pads on its +/-Y faces),
                # from above; tcp_depth_m puts the fingertips 22 mm below the
                # bar centre, 2 mm clear of the lid knob.
                "name": "bail_bar",
                "position": bar,
                "closing_axis": [0, 1, 0],
                "width_m": bar_size[1],
                "opening_m": 0.040,
                "tcp_depth_m": 0.022,
                "tilts_deg": [35, 40, 20, 0],
            }
        ],
        "functional_parts": {
            "spout_outlet_m": info["spout_outlet_m"],
            "spout_outlet_radius_m": info["spout_outlet_radius_m"],
            "spout_direction": info["spout_direction"],
            "base_radius_m": info["base_radius_m"],
            "capacity_ml": info["capacity_ml"],
            "rim_m": info["rim_m"],
            # With 300 mL the level reaches the spout at 10 deg (manifest
            # pour_start_angle_deg).
            "pour_tilt_deg": 30.0,
            # Torsion creep in the grip lets the kettle lag a stopped hand by
            # ~10 deg, so it keeps pouring ~3 mL/s for a moment.
            "pour_stop_lead_s": 1.5,
            "bail_bar_center_m": bar,
            "bail_bar_size_m": bar_size,
        },
    }


def resting_z(table_z):
    return table_z - catalog()["bounds_m"][0][2]
