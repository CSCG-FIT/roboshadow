"""P4 keyhole pin (L1) and gated keyhole (L2).

A round-headed pin is captured under a plate with a keyhole: a narrow slot
(shaft diameter + gap) that ends in a square window (head diameter + gap).
The head is a 16-point star of four square plates turned by 22.5 degrees
(box-on-box contacts stay flat and stable where a cylinder on a box rocks
and wedged under the plate); "head diameter" is its circumscribed diameter,
so the head passes the window at any yaw, and its narrowest width (0.85 x
the diameter) still exceeds the slot.
The head only passes the plate at the window, so the pin must slide along the
slot first and then lift. L1 has two right-angle bends; L2 keeps a straight
slot behind its gate. The cavity under the plate lets the head slide. At
L2 a gate bar on the plate, a prismatic joint across the slot, blocks the
shaft's way to the window until it is pushed aside.

The base frame has local x along the slide (start -> window) and its origin
at the window centre.
"""

import numpy as np

from sim_exam.core.scene import add_body
from sim_exam.tasks.p4 import common
from sim_exam.tasks.p4.common import Z, box

FLOOR = 0.012
CAVITY_WALL_H = 0.020
PLATE = 0.008
WALL = 0.010
CAVITY_MARGIN = 0.004  # cavity beyond the head's extreme positions
HEAD_T = 0.012
SHAFT_D = 0.024  # thinner than the slot; the head is wider than the slot
SHAFT_L = 0.070
CAP = (0.028, 0.010)  # round cap: the pin has no preferred yaw
GATE_CLEARANCE = 0.003  # gate to window edge, and pushed gate to the shaft path
GATE_KNOB = (0.018, 0.035)
# The knob sits this far toward the window, away from the pin's cap, and the
# gate travels this much further so the knob ends clear of the window column
# the head rises through.
GATE_KNOB_SHIFT = 0.010
GATE_KNOB_CLEAR = 0.012
# Scoring: the head footprint may overlap the window edge by this much
# (contact penetration; a pin parked at the edge of its play measured
# 0.04 mm), and a head whose top rose this far into the plate's thickness is
# in the window whatever its footprint (a head lifted along the window wall
# can lean 0.9 mm over the edge).
WINDOW_CONTACT_TOLERANCE = 0.0005
WINDOW_RISE = PLATE / 2


ROSETTE = 4  # square plates in the head, turned by 90 / ROSETTE degrees


def plate_side(head):
    """Side of the square plates whose 16-point star has diameter ``head``."""
    return head / np.sqrt(2)


def geometry(gap, dimensions):
    head = dimensions["head_diameter_m"]
    travel = dimensions["travel_m"]
    window = head + gap
    slot = SHAFT_D + gap
    route = np.asarray(dimensions.get("slot_waypoints_m", [[-travel, 0], [0, 0]]))
    cavity_x = (
        float(route[:, 0].min()) - window / 2 - CAVITY_MARGIN,
        float(route[:, 0].max()) + window / 2 + CAVITY_MARGIN,
    )
    cavity_y = window / 2 + CAVITY_MARGIN
    cavity_y0 = float(route[:, 1].min()) - cavity_y
    return {
        "head": head,
        "travel": travel,
        "window": window,
        "slot": slot,
        "cavity_x": cavity_x,
        "cavity_y": cavity_y,
        "cavity_y0": cavity_y0,
        "outer_x": (cavity_x[0] - WALL, cavity_x[1] + WALL),
        "outer_y": cavity_y + WALL,
        "outer_y0": cavity_y0 - WALL,
        "route": route.tolist(),
        "bent": "slot_waypoints_m" in dimensions,
        # The slot's closed end leaves room for the start jitter.
        "slot_end": -travel - slot / 2 - 0.002,
    }


def base_asset(gap, split, g, identity):
    x0, x1 = g["outer_x"]
    cx0, cx1 = g["cavity_x"]
    by, cy = g["outer_y"], g["cavity_y"]
    by0, cy0 = g["outer_y0"], g["cavity_y0"]
    w, s = g["window"] / 2, g["slot"] / 2
    z0, z1 = FLOOR, FLOOR + CAVITY_WALL_H
    z2 = z1 + PLATE
    parts = [
        box([x0, by0, 0], [x1, by, FLOOR]),
        # Cavity walls.
        box([x0, by0, z0], [cx0, by, z1]),
        box([cx1, by0, z0], [x1, by, z1]),
        box([cx0, by0, z0], [cx1, cy0, z1]),
        box([cx0, cy, z0], [cx1, by, z1]),
    ]
    if g["bent"]:
        # Tile the real plate around the union of narrow, orthogonal slots.
        # The wide head travels in the cavity; only the shaft fits the slot.
        openings = [(-w, w, -w, w)]
        for a, b in zip(g["route"], g["route"][1:]):
            lo, hi = np.minimum(a, b) - s, np.maximum(a, b) + s
            if not ((a[0] == b[0]) ^ (a[1] == b[1])):
                raise ValueError("Keyhole slot legs must be orthogonal and nonzero")
            openings.append((float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])))
        xs = sorted({x0, x1, *(v for r in openings for v in r[:2])})
        ys = sorted({by0, by, *(v for r in openings for v in r[2:])})
        for xa, xb in zip(xs, xs[1:]):
            for ya, yb in zip(ys, ys[1:]):
                x, y = (xa + xb) / 2, (ya + yb) / 2
                if not any(a < x < b and c < y < d for a, b, c, d in openings):
                    parts.append(box([xa, ya, z1], [xb, yb, z2]))
    else:
        parts += [
            box([x0, w, z1], [x1, by, z2]),
            box([x0, -by, z1], [x1, -w, z2]),
            box([x0, -w, z1], [g["slot_end"], w, z2]),
            box([g["slot_end"], s, z1], [-w, w, z2]),
            box([g["slot_end"], -w, z1], [-w, -s, z2]),
            box([w, -w, z1], [x1, w, z2]),
        ]
    return common.puzzle_asset(
        identity,
        parts,
        [x1 - x0, by - by0, z2],
        "cream",
        split,
        mass=1.0,
        window_size_m=g["window"],
        slot_width_m=g["slot"],
        slot_end_m=g["slot_end"],
        plate_top_m=z2,
        cavity_floor_m=FLOOR,
    )


def peg_asset(split, head, color="blue"):
    shaft_top = HEAD_T / 2 + SHAFT_L
    flat = plate_side(head)
    parts = [
        {
            "shape": "box",
            "size": [flat, flat, HEAD_T],
            "position": [0, 0, 0],
            "quaternion": common.yaw_quaternion(k * np.pi / (2 * ROSETTE)),
        }
        for k in range(ROSETTE)
    ]
    parts += [
        {
            "shape": "cylinder",
            "size": [SHAFT_D, SHAFT_D, SHAFT_L],
            "position": [0, 0, HEAD_T / 2 + SHAFT_L / 2],
        },
        {
            "shape": "cylinder",
            "size": [CAP[0], CAP[0], CAP[1]],
            "position": [0, 0, shaft_top + CAP[1] / 2],
        },
    ]
    # The plates overlap: give the pin the mass of its solid (the star's
    # area is close to the disc between its notches and points).
    volume = (
        np.pi * (0.46 * head) ** 2 * HEAD_T
        + np.pi * (SHAFT_D / 2) ** 2 * SHAFT_L
        + np.pi * (CAP[0] / 2) ** 2 * CAP[1]
    )
    return common.puzzle_asset(
        f"b4-keyhole-pin-{split}-{head:.4f}",
        parts,
        [head, head, shaft_top + CAP[1] + HEAD_T / 2],
        color,
        split,
        mass=float(volume * 580),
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


def gate_asset(split, bar, gate_sign):
    """Gate bar along local y with a knob on the end that trails the push."""
    knob_y = -gate_sign * (bar[1] / 2 - GATE_KNOB[0] / 2 - 0.004)
    parts = [
        {"shape": "box", "size": list(bar), "position": [0, 0, 0]},
        {
            "shape": "cylinder",
            "size": [GATE_KNOB[0], GATE_KNOB[0], GATE_KNOB[1]],
            "position": [GATE_KNOB_SHIFT, knob_y, bar[2] / 2 + GATE_KNOB[1] / 2],
        },
    ]
    return common.puzzle_asset(
        f"b4-gate-{split}-{int(gate_sign)}",
        parts,
        [bar[0] + 2 * GATE_KNOB_SHIFT, bar[1], bar[2] + GATE_KNOB[1]],
        "green",
        split,
        grasp_preload_n=3.0,
        grasp_sites=[
            {
                "name": "knob",
                "position": [
                    GATE_KNOB_SHIFT,
                    knob_y,
                    bar[2] / 2 + GATE_KNOB[1] - 0.014,
                ],
                "closing_axis": [0, 1, 0],
                "width_m": GATE_KNOB[0],
                "opening_m": 0.045,
                "tilts_deg": [0, 20, 35, 50],
            }
        ],
    )


def build(scene, rng, gap, split, layout):
    common.add_mats(scene)
    gated = layout["puzzle"] == "gate"
    dims = layout["dimensions"]
    g = geometry(gap, dims)
    yaws = layout["slide_yaws_deg"]
    yaw = float(np.deg2rad(yaws[int(rng.integers(len(yaws)))]))
    gate_sign = 0.0
    if gated:
        # Pushed away from the robots (+x): local +y is world (-sin, cos).
        if abs(np.sin(yaw)) < 0.5:
            raise ValueError("P4 gate slots must run along y")
        gate_sign = float(-np.sign(np.sin(yaw)))
    turn = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    x, y = layout["window_xy_m"]
    jitter = layout["base_jitter_m"]
    window = np.array([x + common.jitter(rng, jitter), y + common.jitter(rng, jitter)])
    center = [*window.tolist(), Z]
    quaternion = common.yaw_quaternion(yaw)
    level = 2 if gated else 1
    base = base_asset(gap, split, g, f"b4-l{level}-keyhole-{gap:.4f}-{dims['name']}")
    add_body(
        scene,
        "lock_base",
        base,
        center,
        quaternion=quaternion,
        static=True,
        tags=["puzzle_fixture"],
    )
    pj = layout["peg_jitter_m"]
    # Across the slot the shaft keeps 0.5 mm from the slot's cheeks.
    across = min(pj, (g["slot"] - SHAFT_D) / 2 - 0.0005)
    start_local = np.asarray(g["route"][0]) + [
        common.jitter(rng, pj),
        common.jitter(rng, across),
    ]
    # The head stays clear of the cavity walls at any start jitter.
    if start_local[0] - g["head"] / 2 <= g["cavity_x"][0]:
        raise ValueError("P4 keyhole pin cannot start clear of the cavity wall")
    peg_yaw = yaw + float(rng.uniform(-np.pi / 2, np.pi / 2))
    peg = peg_asset(split, g["head"])
    start = window + turn @ start_local
    add_body(
        scene,
        "peg",
        peg,
        [*start.tolist(), Z + FLOOR + HEAD_T / 2 + layout["peg_lift_m"]],
        quaternion=common.yaw_quaternion(peg_yaw),
        tags=["puzzle_piece", "required"],
    )
    plate_top = Z + base["plate_top_m"]
    direction = [float(np.cos(yaw)), float(np.sin(yaw)), 0.0]
    route = [list(window + turn @ np.asarray(point)) for point in g["route"]]
    gate_meta = {}
    if gated:
        bar = layout["gate_bar_m"]
        # Between the shaft's start and the window, clear of the window edge.
        gate_x = -g["window"] / 2 - GATE_CLEARANCE - bar[0] / 2
        shaft_edge = start_local[0] + SHAFT_D / 2
        if shaft_edge >= gate_x - bar[0] / 2:
            raise ValueError("P4 gate overlaps the keyhole pin's shaft")
        # Pushed until its near end clears the shaft's path by the clearance.
        travel = bar[1] / 2 + g["slot"] / 2 + GATE_CLEARANCE + GATE_KNOB_CLEAR
        gate_center = window + turn @ np.array([gate_x, 0.0])
        gate_body = add_body(
            scene,
            "slider",
            gate_asset(split, bar, gate_sign),
            [*gate_center.tolist(), plate_top + 0.001 + bar[2] / 2],
            quaternion=quaternion,
            tags=["puzzle_part"],
        )
        gate_direction = (turn @ np.array([0.0, gate_sign])).tolist()
        gate_body["joint"] = {
            "type": "prismatic",
            # Joint axes are in the body's own (base-aligned) frame.
            "axis": [0.0, gate_sign, 0.0],
            "lower": 0.0,
            "upper": travel + 0.002,
            "damping": 4.0,
        }
        gate_meta = {
            "slider_direction": [*gate_direction, 0.0],
            "slider_travel_m": travel,
            "gate_sign": gate_sign,
        }
    unlock_args = {
        "body": "peg",
        "center": window.tolist(),
        "yaw": yaw,
        "half_size": g["window"] / 2,
        "tolerance": WINDOW_CONTACT_TOLERANCE,
        "head_height": HEAD_T,
        "risen_z": plate_top - PLATE + WINDOW_RISE,
        "below_z": plate_top,
    }
    # The gated pin goes to the mat on its starting side, with the arm on
    # that side; the goal variants differ by whether the gate is pushed back.
    start_side = "left" if start[1] > window[1] else "right"

    def make_goal(variant, side):
        restore = gated and variant == 1
        if gated:
            side = start_side
        mat = common.MAT_CENTERS[side]
        label = common.MAT_LABELS[side]
        rest = [mat[0], mat[1], Z + common.MAT_SIZE[2] + HEAD_T / 2]
        checkpoints = [
            common.checkpoint(
                "grasp",
                0.2,
                "held",
                "Grasp the round-headed pin",
                "Both fingers hold the pin above the cover plate.",
                args={"body": "peg"},
                stage="grasp",
            ),
            common.checkpoint(
                "unlock",
                0.2,
                "in_window",
                "Slide to the window",
                "The whole pin head lies within the square window (where it can "
                "pass the cover plate), or has risen into it.",
                args=unlock_args,
                stage="unlock",
            ),
            common.checkpoint(
                "extract",
                0.4,
                "cleared_above",
                "Pull out of the plate",
                "The whole pin is above the cover plate's top face.",
                args={"body": "peg", "z": plate_top},
                requires=["unlock"],
                stage="extract",
            ),
            common.checkpoint(
                "place",
                0.2,
                "resting",
                f"Place on the {label}",
                "The released pin rests still on the mat for 1 s.",
                args={"body": "peg", "region": f"rest_{side}"},
                requires=["extract"],
                stage="place",
                terminal_only=True,
            ),
        ]
        if gated:
            checkpoints[0] = common.checkpoint(
                "gate",
                0.2,
                "displaced",
                "Push the gate aside",
                "The gate bar is pushed along its guide and clears the slot.",
                args={
                    "body": "slider",
                    "axis": gate_meta["slider_direction"],
                    "distance": gate_meta["slider_travel_m"] - 0.004,
                },
                stage="gate",
            )
            checkpoints[1]["requires"] = ["gate"]
        elif g["bent"]:
            checkpoints[0]["weight"] = 0.1
            checkpoints[2]["weight"] = 0.3
            corners = []
            for index in range(1, len(route) - 1):
                identity = f"corner_{index}"
                corners.append(
                    common.checkpoint(
                        identity,
                        0.1,
                        "in_slot",
                        f"Pass bend {index}",
                        "The pin shaft turns the bend into the next slot section, "
                        "with the head still under the cover plate.",
                        args={
                            "body": "peg",
                            "start": route[index],
                            "end": route[index + 1],
                            "half_width": g["slot"] / 2,
                            "entered": g["slot"] / 2,
                            "below_z": plate_top,
                        },
                        requires=["grasp" if index == 1 else f"corner_{index - 1}"],
                        stage=identity,
                    )
                )
            checkpoints[1]["requires"] = [corners[-1]["id"]]
            checkpoints[1:1] = corners
        success = [
            {
                "predicate": "resting",
                "args": {"body": "peg", "region": f"rest_{side}"},
            }
        ]
        text = {
            "instruction": layout.get("instruction"),
            "name": layout.get("goal_name"),
        }
        identity = None
        if gated:
            identity = "restore_gate" if restore else "extract"
            text = layout["goals"][identity]
        if restore:
            for checkpoint, weight in zip(checkpoints, (0.2, 0.15, 0.35, 0.15)):
                checkpoint["weight"] = weight
            checkpoints[3]["terminal_only"] = False
            back = {
                "body": "slider",
                "axis": [-v for v in gate_meta["slider_direction"]],
                "distance": -0.004,
            }
            checkpoints.append(
                common.checkpoint(
                    "gate_restored",
                    0.15,
                    "displaced",
                    "Push the gate back",
                    "After the pin is out, the gate bar is pushed back to within "
                    "4 mm of where it started.",
                    args=back,
                    requires=["place"],
                    stage="restore",
                    terminal_only=True,
                )
            )
            success.append({"predicate": "displaced", "args": back})
        goal = {
            "instruction": text["instruction"].format(mat=common.MAT_PROMPTS[side]),
            "name": text["name"].format(mat=label),
            "targets": common.region_targets(scene, "peg", side, rest),
            "reference_objects": [
                {
                    "body": "lock_base",
                    "asset_id": base["id"],
                    "position": center,
                    "quaternion": quaternion,
                }
            ],
            "checkpoints": checkpoints,
            "success_conditions": success,
        }
        if gated:
            goal.update(id=identity, restore_gate=restore)
        return goal

    view = layout["reference_view"]
    common.add_goals(scene, make_goal, view["target_m"], view["eye_m"])
    scene.metadata.update(
        puzzle="gated_keyhole" if gated else "keyhole_pin",
        slide_yaw_rad=yaw,
        slide_direction=direction,
        travel_m=g["travel"],
        window_xy=window.tolist(),
        gap_m=gap,
        plate_top_z=plate_top,
        head_diameter_m=g["head"],
        preview_focus=[float(window[0]), float(window[1]), 0.05],
        preview_distance=1.0,
        **gate_meta,
    )
    if gated:
        scene.metadata["pin_side"] = start_side
    elif g["bent"]:
        scene.metadata["pin_route_xy"] = route
        scene.metadata["slide_lift_m"] = layout["slide_lift_m"]
