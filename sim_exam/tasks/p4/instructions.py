"""Large PBR instruction cards selected by the sampled physical structure."""

import numpy as np

from sim_exam.core.scene import canonical_hash
from sim_exam.tasks.common.drawings import card, view
from sim_exam.tasks.p4.scoring import ALL_REST_S, REST_S

ROOT = "tasks/b4/instructions"


def sign(value):
    return "pos" if value > 0 else "neg"


def reference_key(scene):
    """Every depicted movement uses the episode's actual mirrored direction."""
    meta = scene.metadata
    if scene.level == 3:
        return f"l3-{canonical_hash(meta['design'])[:12]}"
    name = scene.config["randomization"]["structure"]["name"]
    puzzle = meta["puzzle"]
    if puzzle == "bayonet_peg":
        slot = meta["slot_yaw_rad"]
        delta = (slot - meta["peg_yaw_rad"] + np.pi / 2) % np.pi - np.pi / 2
        return f"l1-{name}-slot-{int(round(np.rad2deg(slot))) % 180:03d}-turn-{sign(delta)}"
    if puzzle in ("keyhole_pin", "gated_keyhole"):
        yaw = int(round(np.rad2deg(meta["slide_yaw_rad"]))) % 360
        if puzzle == "keyhole_pin":
            return f"l1-keyhole-{name}-slide-{yaw:03d}"
        return f"l2-gate-{name}-slide-{yaw:03d}-gate-{sign(meta['gate_sign'])}"
    if puzzle == "drawer_bar":
        yaw = int(round(np.rad2deg(meta["rail_yaw_rad"]))) % 360
        return f"l1-drawer-{name}-rail-{yaw:03d}"
    if puzzle == "catch_drawer":
        return f"l2-catch-{name}-side-{sign(meta['catch_side'])}"
    signs = [
        meta["slider_direction"][0],
        meta["exit_direction"][1],
        meta["latch_swing_sign"],
    ]
    return f"l2-{name}-" + "-".join(sign(value) for value in signs)


STEPS = {
    "bayonet_peg": [
        ("TURN", "peg"),
        ("ALIGN", "peg"),
        ("LIFT", "peg"),
        ("PLACE", "peg"),
    ],
    "keyhole_pin": [
        ("SLIDE", "peg"),
        ("ALIGN", "peg"),
        ("LIFT", "peg"),
        ("PLACE", "peg"),
    ],
    "drawer_bar": [
        ("GRASP", "key_bar"),
        ("PULL", "key_bar"),
        ("LIFT", "key_bar"),
        ("PLACE", "key_bar"),
    ],
    "trick_lock": [
        ("TURN", "latch"),
        ("SLIDE", "slider"),
        ("PULL", "key_bar"),
        ("PLACE", "key_bar"),
    ],
    "gated_keyhole": [
        ("PUSH GATE", "slider"),
        ("SLIDE", "peg"),
        ("LIFT", "peg"),
        ("PLACE", "peg"),
    ],
    "catch_drawer": [
        ("TURN", "latch"),
        ("PULL", "key_bar"),
        ("LIFT", "key_bar"),
        ("PLACE", "key_bar"),
    ],
}
"""The four panels of each L1/L2 family's card: action title and moving body."""


def expected_keys(level, family=None):
    """Every card key a level can sample (one card set per signed mechanism)."""
    from sim_exam.tasks import config
    from sim_exam.tasks.p4.common import CONFIG

    keys = set()
    families = config.level_layout(CONFIG, level)["families"]
    for name_family, spec in families.items():
        if family is not None and name_family != family:
            continue
        for template in spec["templates"]:
            name = template["name"]
            if name_family == "bayonet":
                keys |= {
                    f"l1-{name}-slot-{yaw % 180:03d}-turn-{turn}"
                    for yaw in spec["slot_yaws_deg"]
                    for turn in ("pos", "neg")
                }
            elif name_family == "keyhole":
                keys |= {
                    f"l1-keyhole-{name}-slide-{yaw % 360:03d}"
                    for yaw in spec["slide_yaws_deg"]
                }
            elif name_family == "gate":
                # The gate is always pushed away from the robots (+x).
                keys |= {
                    f"l2-gate-{name}-slide-{yaw % 360:03d}-gate-"
                    + sign(-np.sin(np.deg2rad(yaw)))
                    for yaw in spec["slide_yaws_deg"]
                }
            elif name_family == "drawer":
                keys |= {
                    f"l1-drawer-{name}-rail-{yaw % 360:03d}"
                    for yaw in spec["rail_yaws_deg"]
                }
            elif name_family == "catch":
                keys |= {f"l2-catch-{name}-side-{side}" for side in ("pos", "neg")}
            else:
                keys |= {
                    f"l2-{name}-{a}-{b}-{c}"
                    for a in ("pos", "neg")
                    for b in ("pos", "neg")
                    for c in ("pos", "neg")
                }
    return keys


def drawing(scene, page):
    """A reconstructible image recipe; geometry-specific artwork is published."""
    key = reference_key(scene)
    steps = (
        [
            (f"REMOVE {name}", f"burr_{name}", direction)
            for name, direction, _, _ in scene.metadata["design"]["sequence"]
        ]
        if scene.level == 3
        else [
            (action, body, action.lower())
            for action, body in STEPS[scene.metadata["puzzle"]]
        ]
    )
    return {
        "size": [2064, 2064],
        "background": "#f3f0e8",
        "layers": [
            {
                "kind": "image",
                "image": f"{ROOT}/{key}/page-{page}.png",
                "xy": [0, 0],
                "size": [2064, 2064],
            }
        ],
        "source_manifest": f"{ROOT}/{key}/manifest.json",
        "demonstration": steps,
        "physics_executed": False,
        "neutral_colors": True,
    }


def add_instruction_cards(scene, layout):
    spec = layout["instruction_cards"]
    camera = next(c for c in scene.cameras if c["id"] == "top")
    right = np.asarray(camera["camera_to_world"])[:3, 0]
    yaw = float(np.arctan2(right[1], right[0]))
    views = []
    for page, xy in enumerate(spec["positions_xy_m"], 1):
        recipe = drawing(scene, page)
        body = card(scene, f"instruction_card_{page}", recipe, spec["size_m"], xy, yaw)
        body["tags"].append("instruction_card")
        views.append(view(recipe, f"instruction_page_{page}"))
    for goal in scene.goals:
        goal["views"] = [dict(v) for v in views]
        goal["instruction"] += " " + spec["instruction_suffix"].format(
            rest_s=REST_S, all_rest_s=ALL_REST_S
        )
    scene.metadata["instruction_cards"] = {
        "kind": "authored_pbr_instruction_reference",
        "structure": reference_key(scene),
        "pages": [v["image"] for v in views],
        "physics_executed": False,
    }
