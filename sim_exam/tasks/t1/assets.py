"""User-supplied T1 broom, dustpan, bins and snack debris (see prepare-c3-assets.py)."""

import copy
import json
from functools import lru_cache

from sim_exam.core.scene import primitive_asset
from sim_exam.paths import asset_root

DIRECTORY = "tasks/c3/v2"


@lru_cache(maxsize=1)
def catalog():
    return json.loads((asset_root() / DIRECTORY / "manifest.json").read_text())


def _mesh_asset(identity, info, color, *, mass, source, **extra):
    path = f"{DIRECTORY}/{info['visual']['file']}"
    asset = primitive_asset(identity, info["size_m"], color, mass=mass)
    asset.update(
        visual=[
            {
                "shape": "mesh",
                "path": path,
                "mesh_sha256": info["visual"]["sha256"],
                "preserve_material": True,
                "preserve_material_groups": True,
            }
        ],
        preserve_material=True,
        collision=copy.deepcopy(info["collision"]),
        bounds=copy.deepcopy(info["bounds_m"]),
        provenance={
            "manifest": f"{DIRECTORY}/manifest.json",
            "revision": catalog()["revision"],
            **catalog()["sources"][source]["attribution"],
        },
        **extra,
    )
    return asset


def dustpan_asset():
    info = catalog()["dustpan"]
    handle = info["handle"]
    return _mesh_asset(
        "c3_dustpan",
        info,
        "#3f6fa0",
        # A light plastic pan. At 0.13 kg the loaded pan's drag and lift
        # twisted its stem out of a pinch.
        mass=0.08,
        source="dustpan",
        # Grasp site: the 8.7 mm flat of the cranked stem (it stands 80 deg),
        # pinched from above, so the loaded pan's pitch is a couple along the
        # pads.
        grasp_sites=[
            {
                "name": "handle",
                "position": handle["grip_position"],
                "closing_axis": handle["grip_normal"],
                "width_m": handle["size_m"][2],
                "tilts_deg": [0, 20, 35],
            }
        ],
        contact_dimension=6,
        # Torsional friction is a length: mu times the effective radius of the
        # contact patch. A rubber finger pad (~26 mm wide) pinching the 9 mm
        # handle side makes a ~26 x 9 mm patch whose mean distance from its
        # centre is ~7-9 mm; with rubber-on-plastic mu ~1.7 that is ~0.015 m.
        # The former 0.003 m (a ~3 mm patch) let a 10 N pinch hold only
        # 0.06 N m, less than the 0.14 N m the pan's own weight puts on a grip
        # behind its back wall, so a lifted pan pivoted in the jaws.
        torsional_friction=0.015,
        contact_solref=[0.005, 1.0],
        contact_solref_mode="raw",
        grasp_opening_step_m=0.00005,
        grasp_low_force_samples=3,
        grasp_release_force_n=4.0,
    )


def broom_asset():
    info = catalog()["broom"]
    return _mesh_asset(
        "c3_broom",
        info,
        "#b98c55",
        mass=0.08,
        source="broom",
        # Grasp site: the flat rubber grip cap across its 13 mm thickness,
        # from above. Sweeping drag acts along the head depth (local Y, the
        # closing axis), so its moment is a couple along the 30 mm pads, not
        # torsional friction.
        grasp_sites=[
            {
                "name": "grip_top",
                "position": [0, 0, info["grip"]["center_z_m"]],
                "closing_axis": [0, 1, 0],
                "width_m": info["grip"]["size_m"][1],
                # Tilted a little: the Piper cannot point straight down over
                # the far spill.
                "tilts_deg": [25, 15, 35],
            }
        ],
        contact_dimension=6,
        grasp_ik_attempts=6,
        grasp_clearance_check_m=0.025,
        grasp_joint_margin_rad=0.06,
        # Firm jaw force: the sweeping load twists the handle (6 N slipped;
        # 9 N was not reached within the closing budget).
        grasp_preload_n=7.5,
        grasp_close_steps=250,
        # Rubber pads on the 28 x 45 mm flat cap: a patch of ~8 mm mean radius
        # (as for the dustpan stem). At 0.003 m the brush pitched about the
        # closing axis and fell out of the pads while turning.
        torsional_friction=0.015,
        # The last ~5 mm of jaw command after contact builds the preload; at
        # 0.05 mm per sample that took 10 s.
        grasp_opening_step_m=0.0002,
        grasp_low_force_samples=3,
        grasp_release_force_n=9.5,
    )


def rack_asset():
    info = catalog()["rack"]
    asset = _mesh_asset("c3_broom_rack", info, "#836649", mass=0.3, source="broom")
    asset["provenance"] = {
        "kind": "procedural wooden broom stand",
        "manifest": f"{DIRECTORY}/manifest.json",
        "wood_source": info["wood_source"],
    }
    return asset


DEBRIS_COLORS = {"bean": "#4a2c1a", "peanut": "#c9a06a", "chip": "#e3b85a"}


def debris_asset(kind, split):
    info = catalog()["debris"][kind]
    family = kind.split("-")[0]
    return _mesh_asset(
        f"c3_{kind}",
        info,
        DEBRIS_COLORS[family],
        mass=info["mass_kg"],
        source="coffee_beans"
        if family == "bean"
        else {"peanut": "peanut", "chip": "chips"}[family],
        pool=split,
        friction=0.5,
        torsional_friction=0.002,
    )


def wastebasket_asset():
    info = catalog()["wastebasket"]
    return _mesh_asset(
        "c3_wastebasket",
        info,
        "#1b1b1b",
        mass=0.4,
        source="wastebasket",
        friction=0.7,
        # Stiff like the dustpan: with the default soft contact, poured beans
        # pressed into the thin staves by up to 3.7 mm (bin drop fixture).
        contact_solref=[0.002, 1.0],
        contact_solref_mode="raw",
    )


def dumpster_assets():
    info = catalog()["dumpster"]
    body = _mesh_asset(
        "c3_dumpster_body", info["body"], "#27471f", mass=1.5, source="dumpster"
    )
    lid = _mesh_asset(
        "c3_dumpster_lid",
        info["lid"],
        "#27471f",
        mass=0.12,
        source="dumpster",
        center_of_mass=info["lid"]["center_of_mass_m"],
        grasp_sites=[
            {
                "name": "lid_handle",
                "position": info["lid"]["handle_center_m"],
                "closing_axis": [0, 0, 1],
                "width_m": 0.008,
                "tilts_deg": [0, 20, 35, 50, 65],
            }
        ],
    )
    return body, lid, info
