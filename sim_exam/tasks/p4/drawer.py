"""P4 drawer bar (L1) and catch drawer (L2).

A T-profile bar lies in a rail along x: its wide flange runs under two lips
whose opening only passes the narrow neck, and the rail's far end is closed
by a stop block. The bar can only slide along local -x and out of the open
mouth; L1 rotates the complete rail and bar to a sampled world yaw. The bar
protrudes beyond the mouth, where it is grasped. At L2 a
stop block on the bar's top is held by a rotary catch (a revolute joint
beside the rail): the catch arm lies across the bar in front of the block and
must swing out (toward the mouth) by 90 degrees before the bar slides.

The base frame's origin is the rail's centre on the table; the mouth is at
local -x.
"""

import numpy as np

from sim_exam.core.scene import add_body
from sim_exam.tasks.p4 import common
from sim_exam.tasks.p4.common import Z, box

FLOOR = 0.010
LIP = 0.008
SIDE_WALL = 0.014
STOP = 0.010
FLANGE = (0.036, 0.010)  # width, height: wider than the lip opening
NECK = (0.020, 0.024)  # width, height: passes the lip opening
BACK_CLEARANCE = 0.002  # bar's far end to the stop block
LUG = (0.008, 0.010)  # stop block on the bar's top: length along x, height
ARM = 0.012  # catch arm section
CATCH_KNOB = (0.020, 0.040)
HUB_CLEARANCE = 0.003  # hub to the neck, knob to the neck


def geometry(gap, dimensions):
    length = dimensions["base_length_m"]
    channel = FLANGE[0] + gap
    width = channel + 2 * SIDE_WALL
    height = FLANGE[1] + gap / 2
    back = length / 2 - STOP - BACK_CLEARANCE  # bar's far end, base frame
    return {
        "length": length,
        "bar_length": dimensions["bar_length_m"],
        "channel": channel,
        "width": width,
        "height": height,
        "opening": NECK[0] + gap,
        "top": FLOOR + height + LIP,
        "back": back,
        "mouth": -length / 2,
    }


def base_asset(gap, split, g, identity):
    hx, hy = g["length"] / 2, g["width"] / 2
    c, o = g["channel"] / 2, g["opening"] / 2
    z1 = FLOOR + g["height"]
    z2 = z1 + LIP
    stop_x = hx - STOP
    parts = [
        box([-hx, -hy, 0], [hx, hy, FLOOR]),
        box([-hx, c, FLOOR], [stop_x, hy, z1]),
        box([-hx, -hy, FLOOR], [stop_x, -c, z1]),
        box([-hx, o, z1], [stop_x, hy, z2]),
        box([-hx, -hy, z1], [stop_x, -o, z2]),
        box([stop_x, -hy, FLOOR], [hx, hy, z2]),
    ]
    return common.puzzle_asset(
        identity,
        parts,
        [2 * hx, 2 * hy, z2],
        "cream",
        split,
        mass=1.0,
        channel_width_m=g["channel"],
        lip_opening_m=g["opening"],
        top_m=z2,
    )


def bar_asset(split, g, gap, lug_x=None):
    """The bar, origin at the centre of its flange+neck box. ``lug_x`` (bar
    frame) adds the stop block on the neck's top."""
    half = g["bar_length"] / 2
    h = FLANGE[1] + NECK[1]
    parts = [
        box([-half, -FLANGE[0] / 2, -h / 2], [half, FLANGE[0] / 2, -h / 2 + FLANGE[1]]),
        box([-half, -NECK[0] / 2, -h / 2 + FLANGE[1]], [half, NECK[0] / 2, h / 2]),
    ]
    size = [2 * half, FLANGE[0], h]
    if lug_x is not None:
        parts.append(
            box(
                [lug_x, -NECK[0] / 2, h / 2],
                [lug_x + LUG[0], NECK[0] / 2, h / 2 + LUG[1]],
            )
        )
        size[2] += LUG[1]
    tag = "lug" if lug_x is not None else "plain"
    return common.puzzle_asset(
        f"b4-drawer-bar-{split}-{tag}-{g['bar_length']:.3f}-{gap:.4f}",
        parts,
        size,
        "red",
        split,
        grasp_preload_n=4.0,
        grasp_sites=[
            {
                "name": "handle",
                "position": [-half + 0.022, 0, h / 2 - 0.010],
                "closing_axis": [0, 1, 0],
                "width_m": NECK[0],
                "opening_m": 0.045,
                "tilts_deg": [0, 20, 35, 50],
            }
        ],
    )


def catch_asset(split, reach):
    """Arm along local -x from the hub; the knob stands on its far end."""
    knob_x = -reach
    arm = reach + CATCH_KNOB[0] / 2
    parts = [
        {
            "shape": "box",
            "size": [arm, ARM, ARM],
            "position": [-arm / 2, 0, 0],
        },
        {
            "shape": "cylinder",
            "size": [ARM, ARM, ARM + 0.004],
            "position": [0, 0, 0.002],
        },
        {
            "shape": "cylinder",
            "size": [CATCH_KNOB[0], CATCH_KNOB[0], CATCH_KNOB[1]],
            "position": [knob_x, 0, ARM / 2 + CATCH_KNOB[1] / 2],
        },
    ]
    return common.puzzle_asset(
        f"b4-catch-{split}-{reach:.4f}",
        parts,
        [arm + CATCH_KNOB[0] / 2, CATCH_KNOB[0], ARM / 2 + CATCH_KNOB[1]],
        "yellow",
        split,
        grasp_preload_n=3.0,
        knob_local_m=[knob_x, 0, ARM / 2 + CATCH_KNOB[1] / 2],
        grasp_sites=[
            {
                "name": "knob",
                "position": [knob_x, 0, ARM / 2 + CATCH_KNOB[1] - 0.013],
                "closing_axis": [0, 1, 0],
                "width_m": CATCH_KNOB[0],
                "opening_m": 0.045,
                "tilts_deg": [0, 20, 35, 50],
            }
        ],
    )


def build(scene, rng, gap, split, layout):
    common.add_mats(scene)
    caught = layout["puzzle"] == "catch"
    g = geometry(gap, layout["dimensions"])
    s = float(rng.choice([-1, 1])) if caught else 0.0  # catch hub side (y)
    yaw = 0.0 if caught else float(np.deg2rad(rng.choice(layout["rail_yaws_deg"])))
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    quaternion = common.yaw_quaternion(yaw)
    direction = (
        [-1.0, 0.0, 0.0] if caught else [float(-np.cos(yaw)), float(-np.sin(yaw)), 0.0]
    )
    x, y = layout["base_xy_m"]
    jitter_x, jitter_y = layout["base_jitter_m"]
    center = [x + common.jitter(rng, jitter_x), y + common.jitter(rng, jitter_y), Z]
    level = 2 if caught else 1
    base = base_asset(
        gap, split, g, f"b4-l{level}-drawer-{gap:.4f}-{layout['dimensions']['name']}"
    )
    add_body(
        scene,
        "lock_base",
        base,
        center,
        quaternion=quaternion,
        static=True,
        tags=["puzzle_fixture"],
    )
    h = FLANGE[1] + NECK[1]
    bar_x = g["back"] - g["bar_length"] / 2  # base frame
    hub_x = lug_x = None
    if caught:
        # The catch arm crosses the bar just in front of the stop block,
        # which sits at the bar's far end; the hub stands beside the neck.
        lug_x0 = g["back"] - LUG[0]
        hub_x = lug_x0 - gap - ARM / 2
        lug_x = lug_x0 - bar_x
    bar = bar_asset(split, g, gap, lug_x)
    bar_z = Z + FLOOR + h / 2 + 0.0005
    add_body(
        scene,
        "key_bar",
        bar,
        [*(np.asarray(center[:2]) + rotation @ [bar_x, 0]).tolist(), bar_z],
        quaternion=quaternion,
        tags=["puzzle_piece", "required"],
    )
    exit_threshold = float(np.dot(center[:2], direction[:2])) - g["mouth"] + 0.004
    if caught:
        exit_threshold = -(center[0] + g["mouth"] - 0.004)
    exit_distance = g["back"] - g["mouth"] + 0.004 + 0.006
    catch_meta = {}
    if caught:
        hub_y = s * (NECK[0] / 2 + HUB_CLEARANCE + ARM / 2 + 0.004)
        knob_y = -s * (NECK[0] / 2 + HUB_CLEARANCE + CATCH_KNOB[0] / 2)
        reach = abs(hub_y - knob_y)
        swing = -s  # outward: toward the mouth, away from the stop block
        catch = add_body(
            scene,
            "latch",
            catch_asset(split, reach),
            [
                center[0] + hub_x,
                center[1] + hub_y,
                bar_z + h / 2 + 0.001 + ARM / 2,
            ],
            # Local -x (hub to knob) points across the bar, to -s * y.
            quaternion=common.yaw_quaternion(s * np.pi / 2),
            tags=["puzzle_part"],
        )
        catch["joint"] = {
            "type": "revolute",
            "axis": [0, 0, 1],
            "lower": min(0.0, swing * np.pi / 2),
            "upper": max(0.0, swing * np.pi / 2),
            "damping": 0.02,
        }
        catch_meta = {
            "latch_swing_sign": swing,
            "catch_side": s,
            "latch_knob_radius_m": reach,
        }

    def make_goal(variant, side):
        mat = common.MAT_CENTERS[side]
        label = common.MAT_LABELS[side]
        rest = [mat[0], mat[1], Z + common.MAT_SIZE[2] + h / 2]
        first = (
            common.checkpoint(
                "latch",
                0.2,
                "rotated",
                "Swing the catch open",
                "Held by the knob at its end, the catch lever turns at least "
                "80 degrees.",
                args={"body": "latch", "degrees": 80},
                stage="latch",
            )
            if caught
            else common.checkpoint(
                "grasp",
                0.2,
                "held",
                "Grasp the bar",
                "Both fingers hold the end of the bar that sticks out of the rail.",
                args={"body": "key_bar"},
                stage="grasp",
            )
        )
        checkpoints = [
            first,
            common.checkpoint(
                "slide",
                0.2,
                "displaced",
                "Slide along the rail",
                "The bar slides at least half its travel toward the robots."
                if caught
                else "The bar slides at least half its travel toward the rail's "
                "open end.",
                args={
                    "body": "key_bar",
                    "axis": [-1, 0, 0] if caught else direction,
                    "distance": exit_distance / 2,
                },
                requires=["latch"] if caught else [],
                stage="slide",
            ),
            common.checkpoint(
                "key_out",
                0.4,
                "beyond",
                "Pull out of the rail",
                "Every corner of the bar is 4 mm past the rail's mouth.",
                args={
                    "body": "key_bar",
                    "axis": [-1, 0, 0] if caught else direction,
                    "threshold": exit_threshold,
                },
                requires=["slide"],
                stage="extract",
            ),
            common.checkpoint(
                "place",
                0.2,
                "resting",
                f"Lay flat on the {label}",
                "The released bar rests still on the mat for 1 s.",
                args={"body": "key_bar", "region": f"rest_{side}"},
                requires=["key_out"],
                stage="place",
                terminal_only=True,
            ),
        ]
        return {
            "instruction": layout["instruction"].format(mat=common.MAT_PROMPTS[side]),
            "name": layout["goal_name"].format(mat=label),
            "targets": common.region_targets(scene, "key_bar", side, rest),
            "reference_objects": [
                {
                    "body": "lock_base",
                    "asset_id": base["id"],
                    "position": center,
                    "quaternion": [0, 0, 0, 1] if caught else quaternion,
                }
            ],
            "checkpoints": checkpoints,
            "success_conditions": [
                {
                    "predicate": "resting",
                    "args": {"body": "key_bar", "region": f"rest_{side}"},
                }
            ],
        }

    view = layout["reference_view"]
    common.add_goals(scene, make_goal, view["target_m"], view["eye_m"])
    scene.metadata.update(
        puzzle="catch_drawer" if caught else "drawer_bar",
        gap_m=gap,
        exit_direction=direction,
        exit_distance_m=exit_distance,
        mouth_x=center[0] + g["mouth"],
        body_top_z=Z + g["top"],
        preview_focus=[center[0], center[1], 0.04],
        preview_distance=1.0,
        **catch_meta,
    )
    if not caught:
        scene.metadata["rail_yaw_rad"] = yaw
