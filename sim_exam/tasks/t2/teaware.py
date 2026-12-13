"""Blue-and-white porcelain teacup and saucer (CC-BY-4.0, Sami Ullah).

Visual GLBs keep the source texture. Collision parts, cavity profiles and
mass properties come from ``scripts/assets/import-f1-teaware.py``.
"""

import json
from functools import lru_cache

import numpy as np

from sim_exam.paths import asset_root

FOLDER = "tasks/f1/teaware-v1"


def calibrate_pad_grasp_sites(scene, asset):
    """Authored rim points locate finger contact-face centres, not the TCP."""
    from sim_exam.core.station import robot_link_poses

    robot = scene.robots[0]
    frames = robot_link_poses(robot)
    flange_inverse = np.linalg.inv(frames["link6"])
    centres = [
        (flange_inverse @ frames[link] @ np.r_[face["center_in_finger_m"], 1])[:3]
        for link, face in robot["finger_pad_contact_faces"].items()
    ]
    pad_centre_in_tcp = (
        np.mean(centres, axis=0) - scene.config["control"]["tcp_offset_m"]
    )
    for site in asset["grasp_sites"]:
        site["tcp_offset_m"] = (-pad_centre_in_tcp).tolist()
    asset["grasp_contact_reference"] = "Centres of the fingertip contact faces"


@lru_cache(maxsize=1)
def catalog():
    return json.loads((asset_root() / FOLDER / "manifest.json").read_text())


@lru_cache(maxsize=4)
def _collision(name):
    return json.loads((asset_root() / FOLDER / f"{name}-collision.json").read_text())[
        "parts"
    ]


@lru_cache(maxsize=4)
def _mesh(name):
    path = f"{FOLDER}/{name}.glb"
    return {
        "shape": "mesh",
        "path": path,
        "mesh_sha256": catalog()["files"][f"{name}.glb"]["sha256"],
        "preserve_material": True,
    }


def _provenance():
    source = catalog()["source"]
    return {
        "manifest": f"{FOLDER}/manifest.json",
        "source_sha256": source["sha256"],
        "author": source.get("author"),
        "license": source.get("license"),
        "source": source.get("source"),
        "title": source.get("title"),
    }


def _base(identity, name, info, color, **extra):
    return {
        "id": identity,
        "size": info["size_m"],
        "bounds": info["bounds_m"],
        "color": color,
        "visual": [_mesh(name)],
        "collision": [dict(p) for p in _collision(name)],
        "preserve_material": True,
        "pool": "fixture",
        "provenance": _provenance(),
        "visual_collision_alignment": catalog()["collision_note"],
        **extra,
    }


def teacup_asset(split):
    info = catalog()["teacup"]
    profile = np.asarray(info["profile"])
    rim = info["rim_m"]
    # Rim grasp site 12.5 mm below the rim, across the measured wall thickness.
    grip_z = rim - 0.0125
    inner = float(np.interp(grip_z, profile[:, 0], profile[:, 1]))
    outer = float(np.interp(grip_z, profile[:, 0], profile[:, 2]))
    radius = (inner + outer) / 2
    sites = [
        {
            "name": "rim_near_right",
            "position": [0, -radius, grip_z],
            "closing_axis": [0, 1, 0],
            "width_m": outer - inner,
            "opening_m": 0.018,
            "tilts_deg": [0, 20, 35, 50],
        },
        {
            "name": "rim_near_base",
            "position": [-radius, 0, grip_z],
            "closing_axis": [1, 0, 0],
            "width_m": outer - inner,
            "opening_m": 0.018,
            "tilts_deg": [0, 20, 35, 50],
        },
    ]
    # Wider fingers sometimes need a larger initial aperture to pass the rim;
    # each candidate still undergoes the same full 2 mm collision clearance.
    for opening in [0.040, 0.055, 0.070]:
        sites += [
            {
                **site,
                "name": site["name"] + f"_open_{opening:.3f}",
                "opening_m": opening,
            }
            for site in sites[:2]
        ]
    return _base(
        f"f1-{split}-teacup",
        "teacup",
        info,
        "#e9eef4",
        pool=split,
        mass=info["mass_kg"],
        center_of_mass=info["center_of_mass_m"],
        inertia=info["inertia_kg_m2"],
        friction=0.7,
        contact_dimension=6,
        grasp_release_force_n=8.0,
        grasp_low_force_samples=3,
        cartesian_carry_step_m=0.002,
        grasp_require_open_clearance=True,
        grasp_sites=sites,
        cavity_profile=info["profile"],
        functional_parts={
            "opening_radius_m": float(profile[-1, 1]),
            "floor_m": info["floor_m"],
            "rim_m": rim,
            "handle": True,
        },
    )


def saucer_asset(index):
    info = catalog()["saucer"]
    return _base(
        f"f1-saucer-{index}",
        "saucer",
        info,
        "#e9eef4",
        mass=0.15,
        friction=0.7,
        functional_parts={"well_top_m": info["well_top_m"]},
    )


def cup_on_saucer_z(saucer_z):
    """Cup-origin height when its foot rests in the saucer's well."""
    cup, saucer = catalog()["teacup"], catalog()["saucer"]
    return saucer_z + saucer["well_top_m"] - cup["bounds_m"][0][2]


def resting_z(name, table_z):
    """Origin height of a teaware piece standing on a surface at ``table_z``."""
    return table_z - catalog()[name]["bounds_m"][0][2]
