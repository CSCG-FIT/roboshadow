"""T2 Tea Making: a tetrahedral tea bag on a flexible string, lifted by its tag."""

from copy import deepcopy
from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.contacts import held_by
from sim_exam.core.fluid_volume import inside
from sim_exam.core.reward import tolerance_kernel
from sim_exam.core.scene import Checkpoint, Scene, add_body, primitive_asset
from sim_exam.core.station import TABLE_TOP_Z as Z
from sim_exam.core.station import add_station, reference_view
from sim_exam.tasks import config
from sim_exam.tasks.common.randomization import jitter_xy, record, stream
from sim_exam.tasks.t2.geometry import box, vessel
from sim_exam.tasks.t2.kettle import kettle_asset
from sim_exam.tasks.t2.kettle import resting_z as kettle_resting_z
from sim_exam.tasks.t2.teaware import (
    calibrate_pad_grasp_sites,
    cup_on_saucer_z,
    resting_z,
    saucer_asset,
    teacup_asset,
)

# tea_door: the door counts as opened once its largest angle reached
# DOOR_OPEN_DEG, and as closed within DOOR_CLOSED_DEG of shut.
DOOR_OPEN_DEG = 80
DOOR_CLOSED_DEG = 3
# cup_served: the released cup must stay still this long.
CUP_SETTLE_S = 1
# Jaw pressure per metre of opening deficit that the cup's closing-step
# budget (grasp_close_steps) is written for.
AUTHORED_JAW_STIFFNESS_N_M = 1500.0


def bag_inside(ev, state):
    from scipy.spatial.transform import Rotation

    cup = state["bodies"]["cup"]
    measured = state.get("mechanisms", {}).get("soft_teabag", {})
    points = np.asarray(measured.get("bag_positions", []), dtype=float)
    if points.shape != (189, 3) or not measured.get("finite", False):
        return False
    relative = (
        Rotation.from_quat(cup["quaternion"]).inv().apply(points - cup["position"])
    )
    # Every material point must be inside the measured teacup cavity, not merely
    # the tag, mesh centroid or rigid proxy. Preserve the release requirement.
    asset = ev.scene.assets[
        next(b["asset_id"] for b in ev.scene.bodies if b["id"] == "cup")
    ]
    profile = np.asarray(asset["cavity_profile"])
    # The measured profile stops ~1 mm under the rounded lip; up to the rim
    # plane a point must stay within the topmost inner radius.
    rim = asset["functional_parts"]["rim_m"]
    lip = (
        (relative[:, 2] > profile[-1, 0])
        & (relative[:, 2] <= rim)
        & (np.linalg.norm(relative[:, :2], axis=1) < profile[-1, 1])
    )
    return bool(
        np.all(inside(relative, profile) | lip) and held_by("teabag", state) is None
    )


def cup_served(ev, state):
    cup = state["bodies"]["cup"]
    target = ev.goal["targets"][-1]
    return bool(
        np.linalg.norm(np.subtract(cup["position"], target["position"]))
        < ev.tolerance["position_m"]
        and ev.stable(["cup"], CUP_SETTLE_S, state, released=True)
    )


def door_state(ev, state, opened=False):
    angles = state["mechanisms"].get("tea_cabinet", {})
    return (
        angles.get("max_angle_deg", 0) >= DOOR_OPEN_DEG
        if opened
        else abs(angles.get("angle_deg", 999)) <= DOOR_CLOSED_DEG
    )


def _vessel_upright(ev, state):
    """The pouring vessel stands within the settled tilt: the pour is over.

    Filled to 300 mL the kettle starts to pour at 10 deg (manifest
    ``pour_start_angle_deg``), so once the vessel is back within the goal's
    settled tilt no more water leaves the spout and the cup volume is final. The vessel need not be set back down.
    """
    vessel = ev.scene.metadata["tea_water"]["vessel"]
    up = Rotation.from_quat(state["bodies"][vessel]["quaternion"]).apply([0, 0, 1])
    return up[2] >= np.cos(np.radians(ev.goal["water_settled_tilt_deg"]))


def water_level(ev, state):
    measured = state.get("mechanisms", {}).get("tea_water")
    if not measured or not measured.get("finite", False):
        return False
    target = ev.goal["water_target_ml"]
    within = abs(measured["cup_ml"] - target) / target <= ev.goal["water_tolerance"]
    return within and _vessel_upright(ev, state)


def water_spill(ev, state):
    """Spilled water within the goal's limit (a fraction of all water)."""
    measured = state.get("mechanisms", {}).get("tea_water")
    if not measured or not measured.get("finite", False):
        return False
    return measured["spilled_ml"] <= ev.goal["water_spill_limit"] * measured["total_ml"]


def quality(ev, state):
    distance = np.linalg.norm(
        np.subtract(
            state["bodies"]["cup"]["position"], ev.goal["targets"][-1]["position"]
        )
    )
    metrics = {
        "soft_bag_integrated": True,
        "bag_material_inside": bag_inside(ev, state),
    }
    if ev.scene.level < 3:
        return tolerance_kernel(distance, ev.tolerance["position_m"]), metrics
    measured = state.get("mechanisms", {}).get("tea_water", {})
    if not measured.get("finite", False):
        return 0.0, metrics
    target = ev.goal["water_target_ml"]
    relative_error = abs(measured["cup_ml"] - target) / target
    spilled_fraction = measured["spilled_ml"] / measured["total_ml"]
    metrics.update(
        water_in_cup_ml=measured["cup_ml"],
        water_relative_error=relative_error,
        spilled_fraction=spilled_fraction,
    )
    return (
        tolerance_kernel(relative_error, ev.goal["water_tolerance"])
        * (1 - spilled_fraction),
        metrics,
    )


CONFIG = config.load(__file__)
LAYOUT = CONFIG["layout"]
# Tea cabinet position; y is its lateral offset from the robot midline.
CABINET_X, CABINET_Y = LAYOUT["cabinet_xy_m"]
KETTLE_YAW_DEG = LAYOUT["kettle_yaw_deg"]
KETTLE_WATER_ML = LAYOUT["kettle_water_ml"]


def cabinet_visual(name):
    """Oak cabinet/door appearance; the physical boxes stay the collision."""
    path = f"tasks/f1/cabinet-v1/{name}.glb"
    return {
        "shape": "mesh",
        "path": path,
        "preserve_material": True,
        "preserve_material_groups": True,
    }


def build(level_config, seed, split, rng):
    scene = Scene(
        "T2", level_config["level"], seed, split, level_config["name"], level_config
    )
    add_station(scene)
    level = scene.level
    layout = config.level_layout(CONFIG, level)
    cabinet_sign = 1
    if "side_choices" in layout:
        tag_side = str(
            stream(seed, "T2", level, "tag_side").choice(layout["side_choices"])
        )
        if (tag_side == "right") != (layout["teabag_stand_xy_m"][1] < 0):
            for key in ("cup_xy_m", "teabag_stand_xy_m"):
                layout[key][1] *= -1
            layout["saucers_xy_m"] = [[x, -y] for x, y in layout["saucers_xy_m"]]
            if "tea_station_xy_m" in layout:
                layout["tea_station_xy_m"][1] *= -1
                cabinet_sign = -1
        record(scene, tag_side=tag_side)
    positions = {}
    for key in ("cup_xy_m", "teabag_stand_xy_m", "kettle_xy_m", "tea_station_xy_m"):
        if key == "tea_station_xy_m" and "side_choices" not in layout:
            continue
        if key in layout and (key != "kettle_xy_m" or level == 3):
            layout[key] = jitter_xy(
                stream(seed, "T2", level, key), layout[key], layout["position_jitter_m"]
            )
            positions[key] = layout[key]
    layout["saucers_xy_m"] = [
        jitter_xy(
            stream(seed, "T2", level, f"saucer_{i}"), xy, layout["position_jitter_m"]
        )
        for i, xy in enumerate(layout["saucers_xy_m"])
    ]
    positions["saucers_xy_m"] = layout["saucers_xy_m"]
    target_ml, band = layout["water_target_ml"], layout["water_tolerance"]
    wording = {
        "side": "left" if layout["saucers_xy_m"][0][1] > 0 else "right",
        "settle_s": CUP_SETTLE_S,
        "door_open_deg": DOOR_OPEN_DEG,
        "door_closed_deg": DOOR_CLOSED_DEG,
        "water_ml": target_ml,
        "water_low_ml": round(target_ml * (1 - band), 6),
        "water_high_ml": round(target_ml * (1 + band), 6),
        "spill_ml": round(layout["water_spill_limit"] * KETTLE_WATER_ML, 6),
        "kettle_tilt_deg": layout["water_settled_tilt_deg"],
    }
    record(scene, positions=positions)
    cup = teacup_asset(split)
    closure = layout["cup_closure"]
    contact_step = closure["opening_step_m"]
    unopposed_step = closure["unopposed_opening_step_m"]
    preload = closure["preload_n"]
    # Budget each travel regime separately. The PD squeeze after opposed
    # contact needs at most preload/stiffness of jaw travel; no force or
    # held predicate is changed. Four samples allow the final command to settle.
    aperture = max(site["opening_m"] for site in cup["grasp_sites"])
    cup.update(
        grasp_opening_step_m=contact_step,
        grasp_unopposed_opening_step_m=unopposed_step,
        grasp_preload_n=preload,
        grasp_close_steps=int(
            np.ceil(aperture / 0.002)
            + np.ceil(aperture / unopposed_step)
            + np.ceil(preload / AUTHORED_JAW_STIFFNESS_N_M / contact_step)
            + 4
        ),
    )
    if "side_choices" in layout:
        # The layout can be mirrored: mirror the near-side rim grasp sites
        # to +Y as well.
        cup["grasp_sites"] += [
            {
                **site,
                "name": site["name"].replace("right", "left"),
                "position": [
                    site["position"][0],
                    -site["position"][1],
                    site["position"][2],
                ],
            }
            for site in cup["grasp_sites"]
            if "rim_near_right" in site["name"]
        ]
    rim = cup["grasp_sites"][0]
    radius = float(np.linalg.norm(rim["position"][:2]))
    apertures = sorted({site["opening_m"] for site in cup["grasp_sites"]})
    for angle in layout.get("cup_rim_extra_angles_deg", []):
        axis = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle)), 0])
        cup["grasp_sites"].extend(
            {
                **rim,
                "name": f"rim_angle_{angle}_open_{opening:.3f}",
                "position": [*(radius * axis[:2]), rim["position"][2]],
                "closing_axis": axis.tolist(),
                "opening_m": opening,
            }
            for opening in apertures
        )
    if level >= 2:
        # Grasp hints for the cup inside the 244 mm-high cabinet: steeper
        # rim tilts and a band 2 mm higher.
        for site in cup["grasp_sites"]:
            site["tilts_deg"] = [*site["tilts_deg"], 65, 80]
        profile = np.asarray(cup["cavity_profile"])
        higher_sites = []
        for site in cup["grasp_sites"]:
            height = site["position"][2] + 0.002
            inner = float(np.interp(height, profile[:, 0], profile[:, 1]))
            outer = float(np.interp(height, profile[:, 0], profile[:, 2]))
            position = -np.asarray(site["closing_axis"]) * (inner + outer) / 2
            position[2] = height
            higher_sites.append(
                {
                    **site,
                    "name": f"{site['name']}_higher",
                    "position": position.tolist(),
                    "width_m": outer - inner,
                }
            )
        cup["grasp_sites"] += higher_sites
        scene.metadata["tea_station"] = {
            "position": [*layout["tea_station_xy_m"], resting_z("teacup", Z)],
            "quaternion": [0, 0, 0, 1],
        }
        cup["grasp_low_force_samples"] = 1
        if level == 3:
            cup["grasp_close_steps"] = 300
            cup["grasp_opening_step_m"] = 0.0003
    # L2/L3 store the cup on the tea cabinet's 18 mm floor board.
    cup_pos = [
        *layout["cup_xy_m"],
        resting_z("teacup", Z if level == 1 else Z + 0.018),
    ]
    calibrate_pad_grasp_sites(scene, cup)
    add_body(scene, "cup", cup, cup_pos)
    tag_size = [0.034, 0.003, 0.018]
    tag_density = 900.0  # A stiff laminated polypropylene tag, not a resin block.
    tag_mass = float(np.prod(tag_size) * tag_density)
    tag_visual = "tasks/f1/teabag-v2/tag.glb"
    tag = primitive_asset(
        f"f1-{split}-hard-tag",
        tag_size,
        "#efe9dc",
        mass=tag_mass,
        pool=split,
        # Printed card of exactly the physical box size; collision stays the box.
        visual=[
            {
                "shape": "mesh",
                "path": tag_visual,
                "preserve_material": True,
            }
        ],
        preserve_material=True,
        grasp_sites=[
            {
                "name": "tag_across_width",
                # Fingertips at the tag centre: the pads extend up from the
                # tips, clear of the two stand posts under the tag's ends.
                "position": [0, 0, 0],
                "closing_axis": [1, 0, 0],
                "width_m": tag_size[0],
                "tilts_deg": [35, 50],
                "pregrasp_distance_m": 0.030,
            }
        ],
        # On the stand the tag slowly rolls in its plane (~20 deg over an L2
        # episode); grasp closing axes may tilt with it.
        grasp_closing_max_z=0.5,
        grasp_preload_n=1.0,
        grasp_release_force_n=2.0,
        grasp_opening_step_m=0.0001,
        grasp_low_force_samples=3,
        # After the first jaw touches, closing continues in 0.1 mm samples;
        # a tag hanging a few mm off the jaw centre needs the full budget.
        grasp_close_steps=300,
        material_density_kg_m3=tag_density,
        material_description="3 mm stiff laminated polypropylene tea tag",
        contact_dimension=4,
        # A card standing on two posts twists only slowly; 0.003 let the tag
        # roll ~20 deg in its plane over the L2 door sequence.
        torsional_friction=0.02,
    )
    if "tag_contact_dimension" in layout:
        # The 3 mm stiff tag needs firmer contact than the default reference:
        # a full close previously left >1 mm penetration and only ~0.2 N.
        tag["contact_solref"] = layout["tag_contact_solref"]
        tag["contact_solref_mode"] = "raw"
        # The broad finger pads resist rolling as well as spin; condim=4
        # omitted that resistance and the light tag rocked under rope tension.
        tag["contact_dimension"] = layout["tag_contact_dimension"]
        tag["grasp_preload_n"] = layout["tag_grasp_preload_n"]
        tag["grasp_opening_step_m"] = layout["tag_grasp_opening_step_m"]
        tag["grasp_slow_opening_m"] = (
            tag_size[1]
            + max(robot["finger_pad_total_thickness_m"] for robot in scene.robots)
            + layout["tag_grasp_slow_margin_m"]
        )
        tag["grasp_low_force_samples"] = 1
    if level == 1:
        tag["grasp_sites"] = [
            {
                "name": "tag_faces",
                "position": [0, 0, layout["tag_side_grasp"]["height_offset_m"]],
                "tcp_depth_m": layout["tag_side_grasp"]["tcp_depth_m"],
                "closing_axis": [0, 1, 0],
                "width_m": tag_size[1],
                "tilts_deg": layout["tag_side_grasp"]["tilts_deg"],
                "opening_m": 0.02,
                "pregrasp_distance_m": 0.030,
            }
        ]
        tag["grasp_close_steps"] = int(
            np.ceil(max(site["opening_m"] for site in tag["grasp_sites"]) / 0.002)
            + np.ceil(tag["grasp_slow_opening_m"] / tag["grasp_opening_step_m"])
            + 4
        )
    if level >= 2:
        tag["grasp_sites"].insert(
            0,
            {
                "name": "tag_faces",
                "position": [0, 0, -tag_size[2] / 4],
                "closing_axis": [0, 1, 0],
                "width_m": tag_size[1],
                "tilts_deg": [20, 35, 0],
                "opening_m": 0.02,
                "pregrasp_distance_m": 0.030,
            },
        )
    hx, hy = layout["teabag_stand_xy_m"]
    tag_position = [hx, hy, Z + 0.100]
    add_body(scene, "teabag", tag, tag_position, tags=["required", "hard_tag"])
    holder = vessel("teabag_box", 0.064, 0.020, "#8e9d76", split="fixture")
    # Native contact supports the rigid tag; the FEM bag hangs by its soft string.
    holder["size"][2] = 0.091
    holder["collision"] += [
        box([0.005, 0.012, 0.081], [x, 0, 0.0405]) for x in [-0.018, 0.018]
    ]
    holder_visual = "tasks/f1/teabag-v2/holder.glb"
    # Oiled-walnut stand of the same footprint; collision stays the parts above.
    holder.update(
        visual=[
            {
                "shape": "mesh",
                "path": holder_visual,
                "preserve_material": True,
            }
        ],
        preserve_material=True,
        color="#6b4a33",
    )
    add_body(scene, "teabag_box", holder, [hx, hy, Z + 0.010], static=True)
    scene.metadata["soft_teabag"] = {
        "bag_origin_m": [hx - 0.012, hy - 0.004, Z + 0.005],
        "model": "189-node tetrahedral FEM, 19-particle flexible string, free hard tag",
        "grasped_body": "teabag",
        "soft_body_name": "bag",
        "string_name": "rope",
    }
    scene.metadata["soft_teabag"]["rope_rest_positions"] = (
        np.linspace(
            np.array(scene.metadata["soft_teabag"]["bag_origin_m"])
            + [0.012, 0.004, 0.034],
            np.array(tag_position) + [0, 0, -0.009],
            19,
        )
        .astype(np.float32)
        .tolist()
    )
    scene.mechanisms.append(
        {
            "id": "soft_teabag",
            "kind": "tetrahedral_bag_flexible_string",
            "revision": 1,
            "bag_origin_m": deepcopy(scene.metadata["soft_teabag"]["bag_origin_m"]),
            "grid_cells": [6, 2, 8],
            "cell_m": 0.004,
            "density_kg_m3": 700.0,
            "youngs_modulus_pa": 3000.0,
            "poisson_ratio": 0.35,
            "rope_nodes": 19,
            "rope_rest_positions": deepcopy(
                scene.metadata["soft_teabag"]["rope_rest_positions"]
            ),
            "rope_node_mass_kg": 0.00003,
            "rope_radius_m": 0.0008,
            "rope_stretch_stiffness_n_m": 200.0,
            "rope_bending_stiffness_n_m": 0.15,
            "tag_attachment_stiffness_n_m": 40.0,
            "tag_attachment_damping": 0.006,
            "tag_attachment_force_limit_n": 0.4,
        }
    )
    if level >= 2:
        cabinet = [
            box([0.22, 0.35, 0.018], [0.11, 0, 0.009]),
            box([0.22, 0.35, 0.018], [0.11, 0, 0.271]),
        ]
        cabinet += [box([0.22, 0.018, 0.262], [0.11, y, 0.14]) for y in [-0.166, 0.166]]
        cabinet.append(box([0.018, 0.35, 0.262], [0.211, 0, 0.14]))
        asset = primitive_asset(
            "tea_cabinet",
            [0.22, 0.35, 0.28],
            "#bf9e70",
            visual=[cabinet_visual("cabinet")],
            collision=cabinet,
            preserve_material=True,
        )
        add_body(scene, "tea_cabinet", asset, [CABINET_X, CABINET_Y, Z], static=True)
        door_parts = [box([0.014, 0.33, 0.244], [0, -0.165, 0])]
        door_parts += [
            box([0.04, 0.012, 0.012], [-0.026, -0.28, z]) for z in [-0.025, 0.025]
        ]
        door_parts.append(box([0.012, 0.012, 0.062], [-0.046, -0.28, 0]))
        handle = {
            "name": "door_handle",
            "position": [-0.046, -0.28, 0],
            "closing_axis": [0, 1, 0],
            "width_m": 0.012,
            "opening_m": 0.04,
            "pregrasp_distance_m": 0.030,
            "tilts_deg": [0, 20, 35, 50, 65, 75, 85, 90],
        }
        door_asset = primitive_asset(
            "tea_door",
            [0.06, 0.33, 0.244],
            "#bf9e70",
            mass=0.30,
            visual=[cabinet_visual("door")],
            collision=door_parts,
            preserve_material=True,
            # Grasp sites: the vertical bar pull, across its 12 mm width (as
            # in S3), front/back faces first.
            grasp_sites=[
                {**handle, "name": "door_handle_x", "closing_axis": [1, 0, 0]},
                handle,
                {
                    **handle,
                    "name": "door_handle_low",
                    "position": [-0.046, -0.28, -0.015],
                },
                # The 14 mm leaf's top edge, from above.
                *(
                    {
                        "name": f"leaf_top_{round(-y * 100)}",
                        "position": [0, y, 0.105],
                        "closing_axis": [1, 0, 0],
                        "width_m": 0.014,
                        "opening_m": 0.04,
                        "pregrasp_distance_m": 0.030,
                        "tilts_deg": [0, 20, 35, 50, 65],
                    }
                    for y in [-0.30, -0.25, -0.20, -0.15]
                ),
            ],
            grasp_preload_n=1.0,
            grasp_release_force_n=1.5,
            grasp_opening_step_m=0.0001,
            grasp_close_steps=150,
            grasp_ik_attempts=10,
        )
        if cabinet_sign < 0:
            # Rx(180) swaps the symmetric physical door's top and bottom.
            # Keep top-edge and low-handle grasp annotations at their actual
            # world heights.
            for site in door_asset["grasp_sites"]:
                site["position"][2] *= -1
        # The door hinges 9 mm in front of the cabinet, on its +y side.
        door = add_body(
            scene,
            "tea_door",
            door_asset,
            [CABINET_X - 0.009, CABINET_Y + cabinet_sign * 0.165, Z + 0.14],
            # A proper rotation flips the symmetric door's hinge and swing
            # together without reflecting a mesh or publishing new geometry.
            quaternion=Rotation.from_euler(
                "x",
                layout["cabinet_mirror_roll_deg"] if cabinet_sign < 0 else 0,
                degrees=True,
            )
            .as_quat()
            .tolist(),
        )
        door["joint"] = {
            "type": "revolute",
            # The leaf extends toward -Y from a +Y hinge: opening outward toward
            # the robots is a rotation about -Z (as for S3's left doors).
            "axis": [0, 0, -1],
            "lower": 0,
            "upper": 1.92,
            "damping": 0.025,
        }
    if level == 3:
        # The pouring vessel is a small bail-handle kettle beyond saucer 0,
        # spout toward +X; the fill is deep so the level reaches the spout
        # after a small tilt.
        kettle = kettle_asset(split)
        kettle["dynamic_material"] = layout["water_material"]
        add_body(
            scene,
            "kettle",
            kettle,
            [*layout["kettle_xy_m"], kettle_resting_z(Z)],
            quaternion=Rotation.from_euler("z", np.deg2rad(KETTLE_YAW_DEG))
            .as_quat()
            .tolist(),
        )
        scene.metadata["tea_water"] = {
            "vessel": "kettle",
            "initial_volume_ml": KETTLE_WATER_ML,
            "density_kg_m3": float(level_config["params"]["sph_density"]),
            "dynamic_viscosity_pa_s": float(level_config["params"]["sph_viscosity"]),
            "sample_spacing_m": 0.003,
        }
    for index, xy in enumerate(layout["saucers_xy_m"]):
        saucer_z = resting_z("saucer", Z)
        add_body(
            scene, f"saucer_{index}", saucer_asset(index), [*xy, saucer_z], static=True
        )
        targets = [
            {
                "body": "teabag",
                "asset_id": tag["id"],
                "position": [cup_pos[0], cup_pos[1], Z + 0.116],
                "quaternion": [0, 0, 0, 1],
            },
            {
                "body": "cup",
                "asset_id": cup["id"],
                "position": [*xy, cup_on_saucer_z(saucer_z)],
                "quaternion": [0, 0, 0, 1],
            },
        ]
        if level == 1:
            checks = [
                Checkpoint("teabag_grasped", 0.2, "held", {"body": "teabag"}),
                Checkpoint(
                    "teabag_in_cup", 0.5, "bag_inside", {}, requires=["teabag_grasped"]
                ),
                Checkpoint(
                    "cup_on_saucer", 0.3, "cup_served", {}, requires=["teabag_in_cup"]
                ),
            ]
        else:
            weights = (
                [0.1, 0.2, 0.3, 0.2, 0.2]
                if level == 2
                else [0.05, 0.15, 0.2, 0.15, 0.15]
            )
            checks = [
                Checkpoint("door_opened", weights[0], "tea_door", {"opened": True}),
                Checkpoint(
                    "cup_retrieved",
                    weights[1],
                    "held",
                    {"body": "cup"},
                    requires=["door_opened"],
                ),
                Checkpoint(
                    "teabag_in_cup",
                    weights[2],
                    "bag_inside",
                    {},
                    requires=["cup_retrieved"],
                ),
                Checkpoint(
                    "cup_on_saucer",
                    weights[3],
                    "cup_served",
                    {},
                    requires=["teabag_in_cup"],
                ),
                Checkpoint(
                    "door_closed",
                    weights[4],
                    "tea_door",
                    {},
                    requires=["door_opened"],
                    terminal_only=True,
                ),
            ]
            if level == 3:
                checks.append(Checkpoint("water_level_ok", 0.3, "water_level", {}))
        scene.goals.append(
            {
                "id": f"saucer-{index}",
                "instruction": layout["instruction"].format(
                    saucer=layout["saucer_names"][index], **wording
                ),
                "targets": targets,
                "checkpoints": [asdict(c) for c in checks],
                "water_target_ml": layout["water_target_ml"],
                "water_tolerance": layout["water_tolerance"],
                # L3 judges the cup volume once the vessel is back upright,
                # and allows at most 1 % of the water (3 mL) to be spilled.
                "water_settled_tilt_deg": layout["water_settled_tilt_deg"],
                "water_spill_limit": layout["water_spill_limit"],
                # The spilled fraction also scales Q (and the Score); SR is
                # decided by the success conditions below, as in D1, so that a
                # stray sample does not make Q < 1 fail an otherwise good pour.
                "quality": {
                    "metric": "tea_quality",
                    **({"pass": 0} if level == 3 else {}),
                },
                "success_conditions": [
                    {"predicate": "bag_inside", "args": {}},
                    {"predicate": "cup_served", "args": {}},
                    *([{"predicate": "tea_door", "args": {}}] if level >= 2 else []),
                    *(
                        [
                            {"predicate": "water_level", "args": {}},
                            {"predicate": "water_spill", "args": {}},
                        ]
                        if level == 3
                        else []
                    ),
                ],
                "views": [reference_view()],
            }
        )
    return scene


def mechanisms(scene):
    from sim_exam.tasks.t2.soft_teabag import SoftTeabag

    result = [SoftTeabag(scene)]
    if scene.level == 3:
        from sim_exam.tasks.t2.water import TeaWater

        result.append(TeaWater(scene))
    if scene.level >= 2:
        from sim_exam.tasks.t2.mechanisms import TeaCabinet

        result.append(TeaCabinet(scene))
    return result


TASK = config.definition(
    CONFIG,
    build=build,
    mechanisms=mechanisms,
    predicates={
        "bag_inside": bag_inside,
        "cup_served": cup_served,
        "tea_door": door_state,
        "water_level": water_level,
        "water_spill": water_spill,
    },
    metrics={"tea_quality": quality},
)
