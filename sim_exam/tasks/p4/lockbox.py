"""P4 L2: a wooden trick lock (sequential movement).

A key bar lies in a covered tunnel. A slider's tongue sits in the bar's top
groove and blocks it; a rotary latch arm blocks the slider. Open the latch
(90 deg), push the slider clear of the bar, then draw the bar out of the
tunnel and lay it on a mat. Slider and latch are physical prismatic and
revolute joints; the bar is a free rigid body.
"""

import numpy as np

from sim_exam.core.scene import add_body
from sim_exam.tasks.p4 import common
from sim_exam.tasks.p4.common import Z

FLOOR = 0.010
CEILING = 0.008
TONGUE = 0.010
TONGUE_DEPTH = 0.0055  # how far the tongue reaches below the key's top face
SLIDER_TRAVEL = 0.034
SLIDER_BAR = (0.050, 0.020, 0.012)
KNOB = (0.018, 0.035)
LATCH_HUB_X = 0.060
LATCH_KNOB = (0.020, 0.040)
ARM_SECTION = 0.012


def build(scene, rng, gap, split, layout):
    BODY = layout["dimensions"]["body_m"]
    KEY = layout["dimensions"]["key_m"]
    common.add_mats(scene)
    sx = float(rng.choice([-1, 1]))  # slider travel direction (+x mirrored)
    e = float(rng.choice([-1, 1]))  # key exit direction along y
    swing = float(rng.choice([-1, 1]))  # latch swing sign
    x, y = layout["body_xy_m"]
    jitter_x, jitter_y = layout["body_jitter_m"]
    center = [x + common.jitter(rng, jitter_x), y + common.jitter(rng, jitter_y), Z]
    tunnel = KEY[0] + gap
    z_tunnel = FLOOR + tunnel / 2
    z_ceiling = FLOOR + tunnel + CEILING / 2
    top = FLOOR + tunnel + CEILING
    tongue_x0 = -sx * 0.010
    slot_lo = min(tongue_x0, tongue_x0 + sx * SLIDER_TRAVEL) - TONGUE / 2 - gap
    slot_hi = max(tongue_x0, tongue_x0 + sx * SLIDER_TRAVEL) + TONGUE / 2 + gap
    slot_w = TONGUE + gap
    half_x, half_y = BODY[0] / 2, BODY[1] / 2
    parts = [
        {
            "shape": "box",
            "size": [BODY[0], BODY[1], FLOOR],
            "position": [0, 0, FLOOR / 2],
        }
    ]
    wall = half_x - tunnel / 2
    # The tongue travels across the wall on the slider side below the ceiling:
    # that wall gets a notch as wide as the ceiling slot, down to the tongue.
    notch_top = FLOOR + tunnel / 2 + KEY[2] / 2 - TONGUE_DEPTH - 0.002
    for sign in (-1, 1):
        if sign != sx:
            parts.append(
                {
                    "shape": "box",
                    "size": [wall, BODY[1], tunnel],
                    "position": [sign * (tunnel / 2 + wall / 2), 0, z_tunnel],
                }
            )
            continue
        x_wall = sign * (tunnel / 2 + wall / 2)
        strip = half_y - slot_w / 2
        for side_sign in (-1, 1):
            parts.append(
                {
                    "shape": "box",
                    "size": [wall, strip, tunnel],
                    "position": [
                        x_wall,
                        side_sign * (slot_w / 2 + strip / 2),
                        z_tunnel,
                    ],
                }
            )
        parts.append(
            {
                "shape": "box",
                "size": [wall, slot_w, notch_top - FLOOR],
                "position": [x_wall, 0, FLOOR + (notch_top - FLOOR) / 2],
            }
        )
        strip = half_y - slot_w / 2
        parts.append(
            {
                "shape": "box",
                "size": [BODY[0], strip, CEILING],
                "position": [0, sign * (slot_w / 2 + strip / 2), z_ceiling],
            }
        )
    parts.append(
        {
            "shape": "box",
            "size": [slot_lo + half_x, slot_w, CEILING],
            "position": [(-half_x + slot_lo) / 2, 0, z_ceiling],
        }
    )
    parts.append(
        {
            "shape": "box",
            "size": [half_x - slot_hi, slot_w, CEILING],
            "position": [(slot_hi + half_x) / 2, 0, z_ceiling],
        }
    )
    body = common.puzzle_asset(
        f"b4-l2-body-{gap:.4f}-{int(sx)}-{int(e)}",
        parts,
        [BODY[0], BODY[1], top],
        "cream",
        split,
        mass=2.0,
        top_m=top,
    )
    add_body(scene, "lock_body", body, center, static=True, tags=["puzzle_fixture"])

    # Key bar: groove across the top at world y = 0 (tongue position).
    key_center_y = e * (KEY[1] / 2 - half_y)  # protrudes KEY[1] - BODY[1] on side e
    groove_y = -key_center_y
    groove_w = TONGUE + gap
    groove_d = 0.008
    slab = KEY[2] - groove_d
    key_parts = [
        {
            "shape": "box",
            "size": [KEY[0], KEY[1], slab],
            "position": [0, 0, -KEY[2] / 2 + slab / 2],
        }
    ]
    for sign in (-1, 1):
        edge = sign * KEY[1] / 2
        near = groove_y + sign * groove_w / 2
        length = abs(edge - near)
        key_parts.append(
            {
                "shape": "box",
                "size": [KEY[0], length, groove_d],
                "position": [0, (edge + near) / 2, KEY[2] / 2 - groove_d / 2],
            }
        )
    protrusion = KEY[1] - BODY[1]
    key = common.puzzle_asset(
        f"b4-l2-key-{split}-{int(e)}",
        key_parts,
        list(KEY),
        "red",
        split,
        grasp_preload_n=4.0,
        grasp_sites=[
            {
                "name": "handle",
                "position": [
                    0,
                    e * (KEY[1] / 2 - protrusion / 2 + 0.005),
                    KEY[2] / 2 - 0.012,
                ],
                "closing_axis": [1, 0, 0],
                "width_m": KEY[0],
                "opening_m": 0.045,
                "tilts_deg": [0, 20, 35, 50],
            }
        ],
    )
    add_body(
        scene,
        "key_bar",
        key,
        [center[0], center[1] + key_center_y, Z + z_tunnel],
        tags=["puzzle_piece", "required"],
    )

    # Slider on the ceiling, prismatic along sx * x.
    z_bar = top + 0.001 + SLIDER_BAR[2] / 2
    tongue_top = -SLIDER_BAR[2] / 2
    tongue_len = (Z + z_bar + tongue_top) - (Z + z_tunnel + KEY[2] / 2 - TONGUE_DEPTH)
    slider_parts = [
        {"shape": "box", "size": list(SLIDER_BAR), "position": [0, 0, 0]},
        {
            "shape": "cylinder",
            "size": [KNOB[0], KNOB[0], KNOB[1]],
            "position": [0, 0, SLIDER_BAR[2] / 2 + KNOB[1] / 2],
        },
        {
            "shape": "box",
            "size": [TONGUE, TONGUE, tongue_len],
            "position": [tongue_x0 - (-sx * 0.020), 0, tongue_top - tongue_len / 2],
        },
    ]
    slider = common.puzzle_asset(
        f"b4-l2-slider-{split}-{int(sx)}",
        slider_parts,
        [SLIDER_BAR[0], SLIDER_BAR[1], SLIDER_BAR[2] + KNOB[1]],
        "green",
        split,
        grasp_preload_n=3.0,
        grasp_sites=[
            {
                "name": "knob",
                "position": [0, 0, SLIDER_BAR[2] / 2 + KNOB[1] - 0.014],
                "closing_axis": [1, 0, 0],
                "width_m": KNOB[0],
                "opening_m": 0.045,
                "tilts_deg": [0, 20, 35, 50],
            }
        ],
    )
    slider_x0 = -sx * 0.020
    slider_body = add_body(
        scene,
        "slider",
        slider,
        [center[0] + slider_x0, center[1], Z + z_bar],
        tags=["puzzle_part"],
    )
    slider_body["joint"] = {
        "type": "prismatic",
        "axis": [sx, 0, 0],
        "lower": 0.0,
        "upper": SLIDER_TRAVEL + 0.002,
        "damping": 4.0,
    }

    # Rotary latch: hub beyond the slider's travel, arm reaching to its end.
    hub_x = sx * LATCH_HUB_X
    bar_end = slider_x0 + sx * SLIDER_BAR[0] / 2
    arm_len = abs(hub_x - bar_end) - 0.002
    knob_x = -sx * (arm_len - LATCH_KNOB[0] / 2 - 0.003)
    latch_parts = [
        {
            "shape": "box",
            "size": [arm_len, ARM_SECTION, ARM_SECTION],
            "position": [-sx * arm_len / 2, 0, 0],
        },
        {
            "shape": "cylinder",
            "size": [ARM_SECTION, ARM_SECTION, ARM_SECTION + 0.004],
            "position": [0, 0, 0.002],
        },
        {
            "shape": "cylinder",
            "size": [LATCH_KNOB[0], LATCH_KNOB[0], LATCH_KNOB[1]],
            "position": [knob_x, 0, ARM_SECTION / 2 + LATCH_KNOB[1] / 2],
        },
    ]
    latch = common.puzzle_asset(
        f"b4-l2-latch-{split}-{int(sx)}",
        latch_parts,
        [arm_len + LATCH_KNOB[0], LATCH_KNOB[0], ARM_SECTION / 2 + LATCH_KNOB[1]],
        "yellow",
        split,
        grasp_preload_n=3.0,
        knob_local_m=[knob_x, 0, ARM_SECTION / 2 + LATCH_KNOB[1] / 2],
        grasp_sites=[
            {
                "name": "knob",
                "position": [knob_x, 0, ARM_SECTION / 2 + LATCH_KNOB[1] - 0.013],
                "closing_axis": [0, 1, 0],
                "width_m": LATCH_KNOB[0],
                "opening_m": 0.045,
                "tilts_deg": [0, 20, 35, 50],
            }
        ],
    )
    latch_body = add_body(
        scene,
        "latch",
        latch,
        [center[0] + hub_x, center[1], Z + z_bar],
        tags=["puzzle_part"],
    )
    latch_body["joint"] = {
        "type": "revolute",
        "axis": [0, 0, 1],
        "lower": min(0.0, swing * np.pi / 2),
        "upper": max(0.0, swing * np.pi / 2),
        "damping": 0.02,
    }

    exit_threshold = center[1] + e * (half_y + 0.004)

    exit_side = "left" if e > 0 else "right"

    def make_goal(variant, _side):
        side = exit_side
        restore = variant == 1
        mat = common.MAT_CENTERS[side]
        rest = [mat[0], mat[1], Z + common.MAT_SIZE[2] + KEY[2] / 2]
        weights = (0.2, 0.2, 0.35, 0.1, 0.15) if restore else (0.2, 0.25, 0.45, 0.10)
        checkpoints = [
            common.checkpoint(
                "latch",
                weights[0],
                "rotated",
                "Turn the latch open",
                "Held by the knob at its end, the latch lever turns at least "
                "80 degrees.",
                args={"body": "latch", "degrees": 80},
                stage="latch",
            ),
            common.checkpoint(
                "slider",
                weights[1],
                "displaced",
                "Push the slider aside",
                "The slider is pushed to the end of its slot and its tongue "
                "leaves the key bar.",
                args={"body": "slider", "axis": [sx, 0, 0], "distance": 0.030},
                requires=["latch"],
                stage="slider",
            ),
            common.checkpoint(
                "key_out",
                weights[2],
                "beyond",
                "Pull out the key bar",
                "The key bar is completely out of the lock's tunnel.",
                args={
                    "body": "key_bar",
                    "axis": [0, e, 0],
                    "threshold": e * exit_threshold,
                },
                requires=["slider"],
                stage="extract",
            ),
            common.checkpoint(
                "place",
                weights[3],
                "resting",
                f"Lay flat on the {common.MAT_LABELS[side]}",
                "The released key bar rests still on the mat for 1 s.",
                args={"body": "key_bar", "region": f"rest_{side}"},
                requires=["key_out"],
                stage="place",
                terminal_only=not restore,
            ),
        ]
        if restore:
            checkpoints.append(
                common.checkpoint(
                    "slider_restored",
                    weights[4],
                    "displaced",
                    "Push the slider back",
                    "After the key bar is out, the slider is pushed back to where "
                    "it started.",
                    args={"body": "slider", "axis": [-sx, 0, 0], "distance": -0.004},
                    requires=["place"],
                    stage="restore",
                    terminal_only=True,
                )
            )
        success = [
            {
                "predicate": "resting",
                "args": {"body": "key_bar", "region": f"rest_{side}"},
            }
        ]
        if restore:
            success.append(
                {
                    "predicate": "displaced",
                    "args": {"body": "slider", "axis": [-sx, 0, 0], "distance": -0.004},
                }
            )
        identity = "restore_slider" if restore else "extract"
        text = layout["goals"][identity]
        return {
            "id": identity,
            "instruction": text["instruction"].format(mat=common.MAT_PROMPTS[side]),
            "name": text["name"],
            "targets": common.region_targets(scene, "key_bar", side, rest),
            "reference_objects": [
                {
                    "body": "lock_body",
                    "asset_id": body["id"],
                    "position": center,
                    "quaternion": [0, 0, 0, 1],
                }
            ],
            "checkpoints": checkpoints,
            "success_conditions": success,
            "restore_slider": restore,
        }

    view = layout["reference_view"]
    common.add_goals(scene, make_goal, view["target_m"], view["eye_m"])
    scene.metadata.update(
        puzzle="trick_lock",
        gap_m=gap,
        slider_direction=[sx, 0, 0],
        slider_travel_m=SLIDER_TRAVEL,
        exit_direction=[0, e, 0],
        exit_side=exit_side,
        latch_knob_radius_m=abs(knob_x),
        exit_distance_m=BODY[1] + 0.010,
        latch_swing_sign=swing,
        body_top_z=Z + top,
        preview_focus=[0.26, 0, 0.05],
        preview_distance=1.0,
    )
