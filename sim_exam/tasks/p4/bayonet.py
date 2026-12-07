"""P4 L1: a T-headed wooden peg captured under a slotted plate (take-apart).

The head bar only passes the plate slot when the peg is rotated so the bar is
parallel to the slot; the cavity under the plate lets the head turn freely.
Clearance between bar and slot is the level's total gap.
"""

import numpy as np

from sim_exam.core.scene import add_body
from sim_exam.tasks.p4 import common
from sim_exam.tasks.p4.common import Z

FLOOR = 0.012
CAVITY_WALL_H = 0.020
CAVITY_INNER = 0.076
PLATE = 0.008
SHAFT_D = 0.024  # thinner than the slot so only the head bar is captured
SHAFT_L = 0.070
HANDLE = (0.070, 0.016, 0.012)  # top bar parallel to the head bar shows its yaw


def base_asset(gap, split, dimensions):
    BASE = dimensions["base_m"]
    HEAD = dimensions["head_m"]
    slot_l, slot_w = HEAD[0] + gap, HEAD[1] + gap
    z_wall = FLOOR + CAVITY_WALL_H / 2
    z_plate = FLOOR + CAVITY_WALL_H + PLATE / 2
    wall = (BASE - CAVITY_INNER) / 2
    parts = [
        {"shape": "box", "size": [BASE, BASE, FLOOR], "position": [0, 0, FLOOR / 2]},
    ]
    for sign in (-1, 1):
        parts.append(
            {
                "shape": "box",
                "size": [wall, BASE, CAVITY_WALL_H],
                "position": [sign * (BASE - wall) / 2, 0, z_wall],
            }
        )
        parts.append(
            {
                "shape": "box",
                "size": [CAVITY_INNER, wall, CAVITY_WALL_H],
                "position": [0, sign * (BASE - wall) / 2, z_wall],
            }
        )
        strip = (BASE - slot_w) / 2
        parts.append(
            {
                "shape": "box",
                "size": [BASE, strip, PLATE],
                "position": [0, sign * (slot_w / 2 + strip / 2), z_plate],
            }
        )
        end = (BASE - slot_l) / 2
        parts.append(
            {
                "shape": "box",
                "size": [end, slot_w, PLATE],
                "position": [sign * (slot_l / 2 + end / 2), 0, z_plate],
            }
        )
    height = FLOOR + CAVITY_WALL_H + PLATE
    asset = common.puzzle_asset(
        f"b4-l1-base-{gap:.4f}",
        parts,
        [BASE, BASE, height],
        "cream",
        split,
        mass=1.0,
        slot_length_m=slot_l,
        slot_width_m=slot_w,
        plate_top_m=height,
        cavity_floor_m=FLOOR,
    )
    return asset


def peg_asset(split, dimensions, color="blue"):
    HEAD = dimensions["head_m"]
    shaft_top = HEAD[2] / 2 + SHAFT_L
    parts = [
        {"shape": "box", "size": list(HEAD), "position": [0, 0, 0]},
        {
            "shape": "cylinder",
            "size": [SHAFT_D, SHAFT_D, SHAFT_L],
            "position": [0, 0, HEAD[2] / 2 + SHAFT_L / 2],
        },
        {
            "shape": "box",
            "size": list(HANDLE),
            "position": [0, 0, shaft_top + HANDLE[2] / 2],
        },
    ]
    return common.puzzle_asset(
        f"b4-l1-peg-{split}",
        parts,
        [HANDLE[0], HEAD[1], shaft_top + HANDLE[2] + HEAD[2] / 2],
        color,
        split,
        grasp_preload_n=4.0,
        friction=0.5,
        grasp_sites=[
            {
                "name": f"shaft_{name}",
                "position": [0, 0, shaft_top - 0.028],
                "closing_axis": axis,
                "width_m": SHAFT_D,
                "opening_m": 0.045,
                "tilts_deg": [0, 20, 35],
            }
            for name, axis in (("y", [0, 1, 0]), ("x", [1, 0, 0]))
        ],
        orientation_symmetries=[[0, 0, 0, 1], [0, 0, 1, 0]],
    )


def build(scene, rng, gap, split, layout):
    common.add_mats(scene)
    slot_yaws = layout["slot_yaws_deg"]
    slot_yaw = float(np.deg2rad(slot_yaws[int(rng.integers(len(slot_yaws)))]))
    HEAD = layout["dimensions"]["head_m"]
    base = base_asset(gap, split, layout["dimensions"])
    x, y = layout["base_xy_m"]
    jitter = layout["base_jitter_m"]
    center = [x + common.jitter(rng, jitter), y + common.jitter(rng, jitter), Z]
    add_body(
        scene,
        "lock_base",
        base,
        center,
        quaternion=common.yaw_quaternion(slot_yaw),
        static=True,
        tags=["puzzle_fixture"],
    )
    peg = peg_asset(split, layout["dimensions"])
    offset = float(rng.choice([-1, 1])) * np.deg2rad(
        layout["peg_turn_deg"] + common.jitter(rng, layout["peg_turn_jitter_deg"])
    )
    peg_yaw = slot_yaw + offset
    peg_jitter = layout["peg_jitter_m"]
    relative_half = np.array(
        [
            abs(np.cos(offset)) * HEAD[0] / 2 + abs(np.sin(offset)) * HEAD[1] / 2,
            abs(np.sin(offset)) * HEAD[0] / 2 + abs(np.cos(offset)) * HEAD[1] / 2,
        ]
    )
    to_base = np.array(
        [[np.cos(slot_yaw), np.sin(slot_yaw)], [-np.sin(slot_yaw), np.cos(slot_yaw)]]
    )
    for _ in range(layout["initial_pose_attempts"]):
        noise = np.array(
            [common.jitter(rng, peg_jitter), common.jitter(rng, peg_jitter)]
        )
        if np.all(
            np.abs(to_base @ noise) + relative_half
            <= CAVITY_INNER / 2 - layout["initial_wall_clearance_m"]
        ):
            break
    else:
        raise ValueError("P4 peg cannot start clear of the cavity walls")
    peg_position = [
        center[0] + noise[0],
        center[1] + noise[1],
        Z + FLOOR + HEAD[2] / 2 + layout["peg_lift_m"],
    ]
    add_body(
        scene,
        "peg",
        peg,
        peg_position,
        quaternion=common.yaw_quaternion(peg_yaw),
        tags=["puzzle_piece", "required"],
    )
    plate_top = Z + base["plate_top_m"]
    # Yaw tolerance for the head bar to pass the slot (small-angle bound).
    yaw_tolerance = float(np.arcsin(min(1, gap / HEAD[0])) * 0.9)
    scene.regions["cavity"] = {
        "center": [*center[:2], Z + FLOOR + CAVITY_WALL_H / 2],
        "half_size": [CAVITY_INNER / 2, CAVITY_INNER / 2, CAVITY_WALL_H / 2],
    }

    def make_goal(variant, side):
        mat = common.MAT_CENTERS[side]
        rest = [mat[0], mat[1], Z + common.MAT_SIZE[2] + HEAD[2] / 2]
        return {
            "instruction": layout["instruction"].format(mat=common.MAT_PROMPTS[side]),
            "name": layout["goal_name"].format(mat=common.MAT_LABELS[side]),
            "targets": common.region_targets(
                scene, "peg", side, rest, common.yaw_quaternion(slot_yaw)
            ),
            "reference_objects": [
                {
                    "body": "lock_base",
                    "asset_id": base["id"],
                    "position": center,
                    "quaternion": common.yaw_quaternion(slot_yaw),
                }
            ],
            "checkpoints": [
                common.checkpoint(
                    "grasp",
                    0.2,
                    "held",
                    "Grasp the peg shaft",
                    "Both fingers hold the peg shaft above the cover plate.",
                    args={"body": "peg"},
                    stage="grasp",
                ),
                common.checkpoint(
                    "unlock",
                    0.2,
                    "aligned",
                    "Turn to the slot",
                    "The peg head is still under the cover plate and lines up "
                    "with the slot.",
                    args={
                        "body": "peg",
                        "yaw": slot_yaw,
                        "tolerance_rad": yaw_tolerance,
                        "below_z": plate_top,
                    },
                    stage="unlock",
                ),
                common.checkpoint(
                    "extract",
                    0.4,
                    "cleared_above",
                    "Pull out of the plate",
                    "The whole peg is above the cover plate's top face.",
                    args={"body": "peg", "z": plate_top},
                    requires=["unlock"],
                    stage="extract",
                ),
                common.checkpoint(
                    "place",
                    0.2,
                    "resting",
                    f"Place on the {common.MAT_LABELS[side]}",
                    "The released peg rests still on the mat for 1 s.",
                    args={"body": "peg", "region": f"rest_{side}"},
                    requires=["extract"],
                    stage="place",
                    terminal_only=True,
                ),
            ],
            "success_conditions": [
                {
                    "predicate": "resting",
                    "args": {"body": "peg", "region": f"rest_{side}"},
                }
            ],
        }

    view = layout["reference_view"]
    common.add_goals(scene, make_goal, view["target_m"], view["eye_m"])
    scene.metadata.update(
        puzzle="bayonet_peg",
        slot_yaw_rad=slot_yaw,
        peg_yaw_rad=peg_yaw,
        gap_m=gap,
        plate_top_z=plate_top,
        head_size_m=list(HEAD),
        yaw_tolerance_rad=yaw_tolerance,
        preview_focus=[0.17, 0, 0.05],
        preview_distance=1.0,
    )
