"""M1 defect inspection, with a GPU friction-driven conveyor."""

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.scene import Scene, add_body
from sim_exam.core.station import TABLE_TOP_Z, add_station
from sim_exam.tasks import config
from sim_exam.tasks.common.randomization import record as record_choices
from sim_exam.tasks.common.randomization import stream
from sim_exam.tasks.s3.geometry import (
    STILL_S,
    all_placed,
    checkpoint,
    contained,
    goal,
    target,
)

from .appearance import add_conveyor, add_discharge_slot, add_tray
from .vessels import APPEARANCE, GEOMETRIC, select, vessel_asset

CONFIG = config.load(__file__)
LAYOUT = CONFIG["layout"]
TRAYS = {region: tuple(xy) for region, xy in LAYOUT["trays_xy_m"].items()}
STAGING = tuple(LAYOUT["staging_xy_m"])
DEFECT_CLASSES = {"geometric": GEOMETRIC, "appearance": APPEARANCE}


def tray_slots(region):
    """3 x 2 grid (task.yaml ``tray_slots``): row nearer the centre first, and
    within a row the middle, near, then far column (the far column is the
    hardest to reach)."""
    cx, cy = TRAYS[region]
    sign = 1 if cy > 0 else -1
    step = LAYOUT["tray_slots"]["column_step_m"]
    offset = LAYOUT["tray_slots"]["row_offset_m"]
    return [
        [cx + step * col, cy + sign * offset * (2 * row - 1)]
        for row in range(2)
        for col in (0, -1, 1)
    ]


def yaw_quaternion(yaw):
    return Rotation.from_euler("z", yaw).as_quat().tolist()


def instruction(scene, layout, defects):
    """English prompt from the level's defect classes, trays and belt speed."""
    names = [layout["defect_names"][defect] for defect in defects]
    colors = layout["tray_colors"]
    sides = {region: "left" if xy[1] > 0 else "right" for region, xy in TRAYS.items()}
    belt = next((m for m in scene.mechanisms if m.get("type") == "conveyor"), None)
    return layout["instruction"].format(
        count=layout["vessels"],
        defects=", ".join(names[:-1]) + " or " + names[-1],
        reject_color=colors["reject"],
        reject_side=sides["reject"],
        accepted_color=colors["accepted"],
        accepted_side=sides["accepted"],
        still_s=STILL_S,
        speed_mm_s=None if belt is None else round(1000 * belt["speed_m_s"], 1),
    )


def build(level_config, seed, split, rng):
    level = level_config["level"]
    layout = config.level_layout(CONFIG, level)
    scene = Scene("M1", level, seed, split, level_config["name"], level_config)
    add_station(scene)
    for region, xy in TRAYS.items():
        add_tray(scene, region, list(xy))
    n = layout["vessels"]
    low, high = layout["defective"]
    allowed = tuple(
        defect for kind in layout["defect_classes"] for defect in DEFECT_CLASSES[kind]
    )
    rng = stream(seed, "M1", level, "inventory")
    for _ in range(256):
        records = select(rng, split, n, int(rng.integers(low, high + 1)), allowed)
        if not layout["require_appearance_defect"] or any(
            r["defect"] in APPEARANCE for r in records
        ):
            break
    else:
        raise ValueError("Cannot sample a qualified defect inventory")
    if layout.get("require_cross_side_sorting"):
        # Keep the sampled vessels/counts; reject only source permutations
        # that omit either direction. A same-side-only policy must fail.
        source_sides = [np.sign(xy[1]) for xy in layout["source_xy_m"]]
        rng = stream(seed, "M1", level, "layout")
        for _ in range(256):
            routes = {
                (
                    side,
                    np.sign(
                        TRAYS["reject" if r["defect"] != "none" else "accepted"][1]
                    ),
                )
                for side, r in zip(source_sides, records, strict=True)
            }
            if {(1, -1), (-1, 1)} <= routes:
                break
            records = [records[i] for i in rng.permutation(n)]
        else:
            raise ValueError("Cannot sample both cross-side routes")
    record_choices(scene, inventory=[r["id"] for r in records])
    if level == 3:
        first_x, spacing = layout["belt_first_item_x_m"], layout["belt_item_spacing_m"]
        # Motion is applied only to the kinematic slats; items stay dynamic.
        add_conveyor(
            scene,
            stream(seed, "M1", level, "motion").uniform(*layout["belt_speed_mps"]),
        )
        add_discharge_slot(scene, layout["catch_bin"])
        level_config["limits"]["timeout_s"] = (
            first_x + spacing * (n - 1) - 0.20
        ) / scene.mechanisms[0]["speed_m_s"] + layout["final_placement_budget_s"]
    rng = stream(seed, "M1", level, "orientation")
    yaws = []
    for k, record in enumerate(records):
        defect = record["defect"]
        asset = vessel_asset(
            record,
            hidden=level > 1 and defect in APPEARANCE,
            mug_grasp_angles=layout.get("mug_grasp_angles_deg"),
        )
        step = level_config["params"].get(f"{record['kind']}_carry_step_m")
        if step is not None:
            asset["cartesian_carry_step_m"] = step
        lift = -record["bounds_m"][0][2] + 0.0005
        if record["kind"] == "mug":
            spread = layout["mug_yaw_jitter_rad"]
            yaw = float(rng.choice([0.0, np.pi]) + rng.uniform(-spread, spread))
        else:
            yaw = float(rng.uniform(0, 2 * np.pi))
        yaws.append(yaw)
        if level == 3:
            xyz = [first_x + spacing * k, 0, TABLE_TOP_Z + 0.034 + lift]
        else:
            xyz = [*layout["source_xy_m"][k], TABLE_TOP_Z + lift]
        add_body(
            scene,
            f"vessel_{k}",
            asset,
            xyz,
            quaternion=yaw_quaternion(yaw),
            tags=["item", "defective" if defect != "none" else "acceptable"],
        )
    if level < 3:
        # Unmarked spot on the centre line where a piece may be set down
        # between arms (task.yaml staging_xy_m); not scored.
        scene.regions["staging"] = {
            "center": [*STAGING, TABLE_TOP_Z + 0.075],
            "half_size": [0.08, 0.08, 0.075],
            "floor_z": TABLE_TOP_Z,
        }
    defective = {k for k, r in enumerate(records) if r["defect"] != "none"}
    # One goal (goal_mode: scene_objective): the vessels' defects decide it.
    targets = []
    counts = {"reject": 0, "accepted": 0}
    for k in range(n):
        region = "reject" if k in defective else "accepted"
        xy = tray_slots(region)[counts[region]]
        counts[region] += 1
        placed = target(scene, f"vessel_{k}", region, xy=xy)
        # Keep the source yaw: no wrist-limited half turn in transit.
        placed["quaternion"] = yaw_quaternion(yaws[k])
        targets.append(placed)
    cps = [
        checkpoint(
            f"inspect_{k}", 1 / n, "sorted_item", body=t["body"], region=t["region"]
        )
        for k, t in enumerate(targets)
    ]
    goal(
        scene,
        "inspection",
        instruction(scene, layout, allowed),
        targets,
        cps,
        view_target=layout["reference_view_target_m"],
        inspection_order=list(range(n)),
        quality={"metric": "defect_f1"},
        success_conditions=[{"predicate": "inspection_complete", "args": {}}],
    )
    scene.metadata.update(
        task_revision="M1-vessels-v1",
        preview_focus=[0.35, 0, 0.05],
        preview_distance=1.7,
        vessel_pool=[r["id"] for r in records],
    )
    return scene


def sorted_item(ev, state, body, region):
    return contained(ev, state, body, region)


def inspection_complete(ev, state):
    return all(
        sorted_item(ev, state, t["body"], t["region"]) for t in ev.goal["targets"]
    )


def defect_f1(ev, state):
    true = {t["body"] for t in ev.goal["targets"] if t["region"] == "reject"}
    predicted = {
        t["body"]
        for t in ev.goal["targets"]
        if contained(ev, state, t["body"], "reject", False)
    }
    tp = len(true & predicted)
    return (
        2 * tp / (len(true) + len(predicted))
        if true
        else 1 - len(predicted) / len(ev.goal["targets"])
    )


def inspection_quality(ev, state):
    measured = state.get("mechanisms", {})
    extra = dict(measured.get("inspection", {}))
    conveyor = measured.get("conveyor", {})
    if conveyor:
        extra.update(
            missed=conveyor.get("missed", {}),
            missed_count=len(conveyor.get("missed", {})),
            discharged=conveyor.get("discharged", {}),
            discharged_count=len(conveyor.get("discharged", {})),
        )
    return defect_f1(ev, state), extra


def mechanisms(scene):
    from .mechanisms import Conveyor, InspectionHistory

    result = [InspectionHistory(scene)] if scene.level > 1 else []
    if scene.level == 3:
        result.append(Conveyor(scene))
    return result


TASK = config.definition(
    CONFIG,
    build=build,
    mechanisms=mechanisms,
    predicates={
        "contained": contained,
        "all_placed": all_placed,
        "sorted_item": sorted_item,
        "inspection_complete": inspection_complete,
    },
    metrics={"defect_f1": inspection_quality},
    # L3's belt sets the pace until the last item leaves; only the final
    # placement budget after it is the robot's.
    time_budget=lambda scene: (
        config.level_layout(CONFIG, 3)["final_placement_budget_s"]
        if scene.level == 3
        else scene.config["limits"]["timeout_s"]
    ),
)
