"""T1: broom and dustpan sweeping of snack debris, then an open or lidded bin."""

from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.scene import Checkpoint, Scene, add_body
from sim_exam.core.station import TABLE_TOP_Z as Z
from sim_exam.core.station import add_station, reference_view
from sim_exam.tasks import config
from sim_exam.tasks.common.randomization import jitter_xy, record, stream

from .assets import (
    broom_asset,
    catalog,
    debris_asset,
    dumpster_assets,
    dustpan_asset,
    rack_asset,
    wastebasket_asset,
)

CONFIG = config.load(__file__)
LAYOUT = CONFIG["layout"]
LEVEL_LAYOUTS = {
    level: config.level_layout(CONFIG, level) for level in CONFIG["levels"]
}

# World layout (task.yaml). The dustpan mouth faces +Y (towards the piles),
# its handle points at the right arm; the broom stands in a rack on the left.
PAN_POSITION = [*LAYOUT["pan_xy_m"], Z]
PAN_YAW = float(np.deg2rad(LAYOUT["pan_yaw_deg"]))
BROOM_POSITION = [*LAYOUT["broom_xy_m"], Z + LAYOUT["broom_lift_m"]]
# Each level's spill: spread (sigma by pile type) and area (see scatter).
SPILL = {
    level: {
        "sigma": layout["spill"]["sigma_m"],
        "area": layout["spill"]["area_m"],
        "uniform_fraction": layout["spill"]["uniform_fraction"],
    }
    for level, layout in LEVEL_LAYOUTS.items()
}
BIN_POSITION = {
    level: [*layout["bin_xy_m"], Z]
    for level, layout in LEVEL_LAYOUTS.items()
    if "bin_xy_m" in layout
}
# Pan origin (floor bottom) height above the table that counts as lifted: the
# pan must be carried clear of the 172 mm wastebasket rim to pour into it.
LIFT_HEIGHT = 0.18
# Scoring constants; the instruction states the same values. Share of debris
# collected or binned that earns full credit and success; widest dustpan lip
# gap while sweeping (L1); lifted pan up-axis z component (L2); lid open and
# closed angles (L3).
COLLECT_RATIO = 0.8
# Every share-based checkpoint is split into tiers of RATIO_STEP up to
# COLLECT_RATIO (5%, 10%, ..., 80%), each with an equal part of its weight and
# its own achievement time, so credit grows with the share swept in.
RATIO_STEP = 0.05
RATIO_TIERS = [
    round(RATIO_STEP * k, 6) for k in range(1, round(COLLECT_RATIO / RATIO_STEP) + 1)
]
MAX_LIP_GAP_M = 0.003
LEVEL_COS = 0.98
LID_OPEN_DEG = 60
LID_CLOSED_DEG = 5


def debris_names(scene):
    return [body["id"] for body in scene.bodies if "debris" in body.get("tags", ())]


def local(state, body, point):
    spec = state["bodies"][body]
    return (
        Rotation.from_quat(spec["quaternion"])
        .inv()
        .apply(np.subtract(point, spec["position"]))
    )


def rejected_debris(state):
    data = state.get("mechanisms", {}).get("sweep", {})
    return set(data.get("hand_grabbed_debris", []))


def inside_pan(scene, state, pile=None):
    pan = catalog()["dustpan"]
    selected = [
        b["id"]
        for b in scene.bodies
        if "debris" in b.get("tags", [])
        and (pile is None or f"pile_{pile}" in b["tags"])
    ]
    rejected = rejected_debris(state)
    count = 0
    for name in selected:
        p = local(state, "pan", state["bodies"][name]["position"])
        speed = np.linalg.norm(state["bodies"][name]["linear_velocity"])
        if (
            name not in rejected
            and pan["mouth_x_m"] + 0.012 < p[0] < pan["back_x_m"]
            and abs(p[1]) < pan["inner_half_width_m"]
            and -0.002 < p[2] < 0.036
            and speed < 0.02
        ):
            count += 1
    return count / len(selected)


def reached(ratio, min_ratio):
    # Tier thresholds are rounded decimals; 12 of 15 items is exactly 80%.
    return ratio >= min_ratio - 1e-9


def tier_id(name, ratio):
    """``name`` for the full tier, ``name_NN`` for the NN% tier below it."""
    return name if reached(ratio, COLLECT_RATIO) else f"{name}_{round(100 * ratio):02d}"


def tiered(name, weight, predicate, args, ratios=RATIO_TIERS, **fields):
    """One checkpoint per share tier; ``fields`` may be a function of the ratio."""
    return [
        Checkpoint(
            tier_id(name, ratio),
            weight / len(ratios),
            predicate,
            {**args, "min_ratio": ratio},
            **{k: v(ratio) if callable(v) else v for k, v in fields.items()},
        )
        for ratio in ratios
    ]


def collected(ev, state, pile=None, min_ratio=COLLECT_RATIO):
    return reached(inside_pan(ev.scene, state, pile), min_ratio)


def held_level(ev, state, min_ratio=COLLECT_RATIO):
    mechanism = state.get("mechanisms", {}).get("sweep", {})
    return (
        # continuous_sweeping_grip is still reported but no longer gates SR:
        # its per-sample 1 cm/s relative-speed test flags normal bristle
        # chatter as a lost grip.
        mechanism.get("both_tools_held", False)
        and mechanism.get("max_sweeping_gap_m", 1) <= MAX_LIP_GAP_M
        and collected(ev, state, min_ratio=min_ratio)
    )


def bin_contains(scene, state, point):
    p = local(state, "bin", point)
    if scene.level == 2:
        info = catalog()["wastebasket"]
        height = info["height_m"]
        radius = info["bottom_radius_m"] + (
            info["top_radius_m"] - info["bottom_radius_m"]
        ) * np.clip(p[2] / height, 0, 1)
        # Inside the wall's mid-plane. Anything outside the basket lies at
        # least a stave half-width plus its own size beyond it (10 mm skirt at
        # the base), while beans pressed against the base sat 1-3 mm into the
        # staves and failed a 4 mm inset although they were in (u22).
        return np.linalg.norm(p[:2]) < radius and 0 < p[2] < height
    info = catalog()["dumpster"]
    (x0, y0), (x1, y1) = info["opening_m"]
    return (
        x0 < p[0] < x1
        and y0 < p[1] < y1
        and info["floor_m"] - 0.002 < p[2] < info["rim_height_m"]
    )


def bin_ratio(scene, state, *, settled=True):
    rejected = rejected_debris(state)
    names = debris_names(scene)
    count = sum(
        name not in rejected
        and bin_contains(scene, state, state["bodies"][name]["position"])
        and (
            not settled
            or np.linalg.norm(state["bodies"][name]["linear_velocity"]) < 0.02
        )
        for name in names
    )
    return count / len(names)


def in_bin(ev, state, min_ratio=COLLECT_RATIO):
    return reached(bin_ratio(ev.scene, state), min_ratio)


def lifted_level(ev, state, min_ratio=COLLECT_RATIO):
    pan = state["bodies"]["pan"]
    up = Rotation.from_quat(pan["quaternion"]).apply([0, 0, 1])
    return (
        pan["position"][2] > Z + LIFT_HEIGHT
        and up[2] > LEVEL_COS
        and reached(inside_pan(ev.scene, state), min_ratio)
    )


def lid(ev, state, opened=False):
    data = state.get("mechanisms", {}).get("sweep", {})
    if opened:
        return data.get("max_lid_deg", 0) >= LID_OPEN_DEG
    return data.get("lid_deg", 999) <= LID_CLOSED_DEG


def quality(ev, state):
    """1 minus the share of debris knocked off the table, 0 before any tier.

    The share swept in (or binned) already scores through the tiered
    checkpoints; counting it again here would keep an 80% sweep below full
    marks. An episode that has swept nothing in has done no work to rate
    (docs/evaluation.md: no operation, Q = 0).
    """
    names = debris_names(ev.scene)
    spill = sum(state["bodies"][n]["position"][2] < Z - 0.03 for n in names) / len(
        names
    )
    extras = {"collected_ratio": inside_pan(ev.scene, state), "spilled_ratio": spill}
    if ev.scene.level > 1:
        extras["bin_ratio"] = bin_ratio(ev.scene, state, settled=False)
    swept = any(
        "min_ratio" in c.get("args", {}) and c["id"] in ev.first_achieved
        for c in ev.checkpoints
    )
    value = 1 - spill if swept else 0.0
    return value, {**extras, **state.get("mechanisms", {}).get("sweep", {})}


def pile_contents(pile):
    """Debris kinds of a task.yaml pile, in placement order."""
    return [kind for kind, count in pile["contents"].items() for _ in range(count)]


def footprint(kind, xy, yaw, margin=0.0008):
    info = catalog()["debris"]["bean-0" if kind == "bean" else kind]
    half = np.asarray(info["size_m"][:2]) / 2 + margin
    axes = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    corners = np.array([[sx, sy] for sx in (-1, 1) for sy in (-1, 1)]) * half
    return np.asarray(xy) + corners @ axes, axes


def overlaps(a, b):
    """Separating-axis test for two oriented rectangles."""
    for axes in (a[1], b[1]):
        for axis in axes:
            pa, pb = a[0] @ axis, b[0] @ axis
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def scatter(rng, placed, center, kinds, level, *, area):
    """Random non-overlapping spill around ``center``; returns (kind, xy, yaw)."""
    result = []
    spill = SPILL[level]
    sigma = spill["sigma"]["bean" if set(kinds) == {"bean"} else "mixed"]
    for kind in kinds:
        for attempt in range(4000):
            # Widen slowly when the dense core is full, as a real spill would.
            xy = (
                rng.uniform(area[0], area[1])
                if rng.random() < spill["uniform_fraction"]
                else np.asarray(center) + rng.normal(0, sigma * (1 + attempt / 500), 2)
            )
            yaw = float(rng.uniform(0, np.pi))
            shape = footprint(kind, xy, yaw)
            if (
                np.all(shape[0] >= area[0])
                and np.all(shape[0] <= area[1])
                and not any(overlaps(shape, other) for other in placed)
            ):
                break
        else:
            raise RuntimeError("Could not place T1 debris without overlap")
        placed.append(shape)
        result.append((kind, xy, yaw))
    return result


def build(level_config, seed, split, rng):
    scene = Scene(
        "T1", level_config["level"], seed, split, level_config["name"], level_config
    )
    add_station(scene)
    layout = config.level_layout(CONFIG, scene.level)
    pan_position, broom_position = list(PAN_POSITION), list(BROOM_POSITION)
    if "pan_area_m" in layout:
        pan_position[:2] = (
            stream(seed, "T1", scene.level, "pan")
            .uniform(*layout["pan_area_m"])
            .tolist()
        )
        broom_position[:2] = (
            stream(seed, "T1", scene.level, "broom")
            .uniform(*layout["broom_area_m"])
            .tolist()
        )
        record(
            scene,
            pan_position=pan_position,
            broom_position=broom_position,
            tool_domains={"pan": layout["pan_area_m"], "broom": layout["broom_area_m"]},
        )
    yaw = Rotation.from_euler("z", PAN_YAW).as_quat().tolist()
    pan = dustpan_asset()
    add_body(scene, "pan", pan, pan_position, quaternion=yaw, tags=["required"])
    add_body(scene, "rack", rack_asset(), [*broom_position[:2], Z], static=True)
    broom = broom_asset()
    if "broom_grasp_height_offsets_m" in layout:
        grip = broom["grasp_sites"][0]
        broom["grasp_sites"] = [
            {
                **grip,
                "name": f"grip_height_{offset:+.3f}",
                "position": (np.asarray(grip["position"]) + [0, 0, offset]).tolist(),
                "tilts_deg": layout["broom_grasp_tilts_deg"],
            }
            for offset in layout["broom_grasp_height_offsets_m"]
        ]
    add_body(scene, "broom", broom, broom_position, tags=["required"])
    debris = []
    beans = 0
    placed = []
    area = np.asarray(layout["spill"]["area_m"], dtype=float)
    if "pan_area_m" in layout:
        # Keep whole pieces ahead of this episode's mouth and leave room to
        # lower the brush behind them, before the rack. The tools still vary
        # independently; their measured separation is not a global shift.
        lip_y = (
            pan_position[1]
            + Rotation.from_quat(yaw).apply([catalog()["dustpan"]["mouth_x_m"], 0, 0])[
                1
            ]
        )
        area[0, 1] = max(area[0, 1], lip_y + layout["spill"]["lip_clearance_m"])
        rack_front = broom_position[1] + catalog()["rack"]["bounds_m"][0][1]
        area[1, 1] = min(area[1, 1], rack_front - layout["spill"]["rack_clearance_m"])
        inset = np.asarray(layout["spill"]["center_inset_m"])
        if np.any(area[1] - area[0] <= 2 * inset):
            raise ValueError(
                "T1 spill corridor cannot fit two independently sampled piles"
            )
        centers = {
            pile: stream(seed, "T1", scene.level, f"center_{pile}")
            .uniform(area[0] + inset, area[1] - inset)
            .tolist()
            for pile in layout["piles"]
        }
    else:
        centers = {
            pile: jitter_xy(
                stream(seed, "T1", scene.level, f"center_{pile}"),
                spec["center_m"],
                layout["spill"]["center_jitter_m"],
            )
            for pile, spec in layout["piles"].items()
        }
    record(scene, pile_centers=centers, spill=layout["spill"])
    if "pan_area_m" in layout:
        record(scene, scatter_area_m=area.tolist())
    # Place the larger mixed snacks before the beans fill small gaps. The
    # widened uniform spill otherwise occasionally jams a chip into a layout
    # already packed with beans, despite ample total free table area.
    piles = list(layout["piles"].items())
    if "pan_area_m" in layout:
        piles.sort(
            key=lambda item: (
                -max(
                    np.prod(np.ptp(footprint(kind, [0, 0], 0)[0], axis=0))
                    for kind in pile_contents(item[1])
                )
            )
        )
    samples = {}
    for pile, spec in piles:
        samples[pile] = scatter(
            stream(seed, "T1", scene.level, f"debris_{pile}"),
            placed,
            centers[pile],
            pile_contents(spec),
            scene.level,
            area=area,
        )
    # Packing order does not change the logical actor order: coffee beans
    # remain pile 0, followed by the mixed pile, in snapshots and measurements.
    for pile in layout["piles"]:
        for kind, xy, angle in samples[pile]:
            if kind == "bean":
                variant = f"bean-{beans % 8}"
                beans += 1
            else:
                variant = kind
            asset = debris_asset(variant, split)
            name = f"debris_{len(debris):02d}"
            debris.append(name)
            add_body(
                scene,
                name,
                asset,
                [*xy, Z - asset["bounds"][0][2] + layout["debris_lift_m"]],
                quaternion=Rotation.from_euler("z", angle).as_quat().tolist(),
                tags=["debris", f"pile_{pile}", f"debris_{kind}"],
            )
    if scene.level == 2:
        add_body(
            scene,
            "bin",
            wastebasket_asset(),
            BIN_POSITION[2],
            static=True,
            tags=["fixture"],
        )
    if scene.level == 3:
        body, lid_asset, info = dumpster_assets()
        position = np.asarray(BIN_POSITION[3])
        add_body(scene, "bin", body, position, static=True, tags=["fixture"])
        hinge = add_body(
            scene, "lid", lid_asset, position + info["hinge_m"], tags=["mechanism"]
        )
        hinge["joint"] = {
            "type": "revolute",
            "axis": [0, 1, 0],
            "lower": 0,
            # Past vertical the lid rests open against its stop, as on a real
            # hinged bin; closing requires pulling it back over the top.
            "upper": float(np.deg2rad(105)),
            "damping": 0.02,
        }
    for variant, order in enumerate(layout["pile_orders"]):
        first_tier = RATIO_TIERS[0]
        if scene.level == 1:
            # The second pile's tier needs the first pile's same tier: it
            # cannot score ahead of the pile the instruction names first.
            first, second = (f"pile_{i}_collected" for i in order)
            checkpoints = [
                *tiered(
                    first,
                    0.35,
                    "sweep_collected",
                    {"pile": order[0]},
                    stage=f"pile_{order[0]}",
                ),
                *tiered(
                    second,
                    0.35,
                    "sweep_collected",
                    {"pile": order[1]},
                    stage=f"pile_{order[1]}",
                    requires=lambda r: [tier_id(first, r)],
                ),
                *tiered(
                    "pan_level",
                    0.30,
                    "sweep_level",
                    {},
                    stage="level",
                    requires=lambda r: [tier_id(second, r)],
                ),
            ]
        elif scene.level == 2:
            checkpoints = [
                *tiered("collected", 0.30, "sweep_collected", {}, stage="collect"),
                *tiered(
                    "lifted_level",
                    0.20,
                    "sweep_lifted",
                    {},
                    stage="carry",
                    requires=lambda r: [tier_id("collected", r)],
                ),
                # Any lift opens the bin tiers, so a second trip still counts.
                *tiered(
                    "in_bin",
                    0.50,
                    "sweep_in_bin",
                    {},
                    stage="empty",
                    requires=[tier_id("lifted_level", first_tier)],
                ),
            ]
        else:
            checkpoints = [
                *tiered("collected", 0.20, "sweep_collected", {}, stage="collect"),
                Checkpoint(
                    "lid_opened", 0.10, "sweep_lid", {"opened": True}, stage="open"
                ),
                *tiered(
                    "in_bin",
                    0.50,
                    "sweep_in_bin",
                    {},
                    stage="empty",
                    requires=[tier_id("collected", first_tier), "lid_opened"],
                ),
                Checkpoint(
                    "lid_closed",
                    0.20,
                    "sweep_lid",
                    {},
                    stage="close",
                    requires=[tier_id("in_bin", first_tier)],
                    terminal_only=True,
                ),
            ]
        if scene.level == 1:
            success_conditions = [
                {"predicate": "sweep_collected", "args": {"pile": i}} for i in [0, 1]
            ] + [{"predicate": "sweep_level"}]
        elif scene.level == 2:
            success_conditions = [{"predicate": "sweep_in_bin"}]
        else:
            success_conditions = [
                {"predicate": "sweep_in_bin"},
                {"predicate": "sweep_lid"},
            ]
        piles = {pile: spec["name"] for pile, spec in layout["piles"].items()}
        scene.goals.append(
            {
                "id": f"order-{variant}",
                "instruction": layout["instruction"].format(
                    first=piles[order[0]],
                    second=piles[order[1]],
                    min_pct=100 * COLLECT_RATIO,
                    lip_gap_mm=1000 * MAX_LIP_GAP_M,
                    lift_cm=100 * LIFT_HEIGHT,
                    tilt_deg=round(float(np.degrees(np.arccos(LEVEL_COS))), 1),
                    lid_open_deg=LID_OPEN_DEG,
                    lid_closed_deg=LID_CLOSED_DEG,
                ),
                "pile_order": order,
                "targets": [
                    {
                        "body": "pan",
                        "asset_id": pan["id"],
                        "position": pan_position,
                        "quaternion": yaw,
                    }
                ],
                "checkpoints": [asdict(c) for c in checkpoints],
                # P carries the share swept in through the tiers; Q only
                # discounts debris knocked off the table and never gates SR.
                "quality": {"metric": "sweep_quality", "pass": 0.0},
                "success_conditions": success_conditions,
                "views": [reference_view()],
            }
        )
    scene.metadata.update(debris=debris)
    return scene


def mechanisms(scene):
    from .mechanisms import Sweep

    return [Sweep(scene)]


TASK = config.definition(
    CONFIG,
    build=build,
    mechanisms=mechanisms,
    predicates={
        "sweep_collected": collected,
        "sweep_level": held_level,
        "sweep_lifted": lifted_level,
        "sweep_in_bin": in_bin,
        "sweep_lid": lid,
    },
    metrics={"sweep_quality": quality},
)
