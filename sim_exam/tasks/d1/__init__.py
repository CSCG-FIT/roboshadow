"""D1: pour physical water from an Erlenmeyer flask, using printed volume marks.

The scene contains continuum water; volumes are measured in millilitres.
"""

from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.contacts import held_by
from sim_exam.core.reward import tolerance_kernel
from sim_exam.core.scene import Checkpoint, Scene, add_body
from sim_exam.core.station import TABLE_TOP_Z as Z
from sim_exam.core.station import add_station, reference_view
from sim_exam.tasks import config
from sim_exam.tasks.common.randomization import record, stream
from sim_exam.tasks.d1.geometry import circular_outlet
from sim_exam.tasks.d1.glassware import FOLDER, fill_height, vessel
from sim_exam.tasks.d1.pad import THICKNESS as PAD_THICKNESS
from sim_exam.tasks.d1.pad import lab_pad

CONFIG = config.load(__file__)
# Scoring constants; the instruction states the same values.
# The lowest point of the pouring rim must come this close above the
# receiver's mouth plane (pour_above).
POUR_ABOVE_MAX_M = 0.06
# L1 pours everything: at least this share of the water in the receiver and
# at most this share left in the source (pour_amount).
ALL_RECEIVED_FRACTION = 0.9
ALL_LEFT_FRACTION = 0.1
# The returned flask: axis z component, distance to its return target and
# released stillness (pour_returned).
UPRIGHT_COS = 0.995
RETURN_RADIUS_M = 0.015
RETURN_SETTLE_S = 1.0


def volumes(ev, state):
    measured = state.get("mechanisms", {}).get("water")
    if measured is not None:
        return measured
    initial = ev.scene.metadata["water"]["initial_volume_ml"]
    if state.get("time", 0) > 0:
        raise ValueError("D1 water scoring requires measured fluid state")
    return {
        "source_ml": initial,
        "receiver_ml": 0.0,
        "spilled_ml": 0.0,
        "transit_ml": 0.0,
        "total_ml": initial,
        "receiver_peak_ml": 0.0,
    }


def above(ev, state):
    source, receiver = state["bodies"]["source"], state["bodies"]["receiver"]
    asset = ev.scene.assets[source["asset_id"]]
    rim = circular_outlet(
        source["position"],
        Rotation.from_quat(source["quaternion"]).apply([0, 0, 1]),
        asset["cavity"]["radius_m"],
        asset["cavity"]["top_m"],
    )
    mouth = np.asarray(receiver["position"]) + [
        0,
        0,
        ev.scene.metadata["receiver_height_m"],
    ]
    return bool(
        np.linalg.norm((rim - mouth)[:2]) < ev.scene.metadata["receiver_radius_m"]
        and 0 <= rim[2] - mouth[2] <= POUR_ABOVE_MAX_M
    )


def started(ev, state):
    return volumes(ev, state)["receiver_ml"] > 0.5


def amount_ok(ev, state):
    v = volumes(ev, state)
    if not v.get("finite", True):
        return False
    if ev.scene.level == 1:
        return (
            v["receiver_ml"] >= ALL_RECEIVED_FRACTION * v["total_ml"]
            and v["source_ml"] <= ALL_LEFT_FRACTION * v["total_ml"]
        )
    target, tolerance = ev.goal["target_volume_ml"], ev.goal["volume_tolerance"]
    return (
        abs(v["receiver_ml"] - target) <= target * tolerance + 1e-8
        and v["receiver_peak_ml"] <= target * (1 + tolerance) + 1e-8
    )


def returned(ev, state):
    b = state["bodies"]["source"]
    target = ev.goal["targets"][0]
    upright = Rotation.from_quat(b["quaternion"]).apply([0, 0, 1])[2] > UPRIGHT_COS
    return bool(
        upright
        and held_by("source", state) is None
        and np.linalg.norm(np.subtract(b["position"], target["position"]))
        < RETURN_RADIUS_M
        and ev.stable(["source"], RETURN_SETTLE_S, state, released=True)
    )


def quality(ev, state):
    v = volumes(ev, state)
    if ev.scene.level == 1:
        q = v["receiver_ml"] / v["total_ml"]
    else:
        target = ev.goal["target_volume_ml"]
        error = (
            max(abs(v["receiver_ml"] - target), v["receiver_peak_ml"] - target) / target
        )
        q = tolerance_kernel(error, ev.goal["volume_tolerance"])
    return q * (1 - v["spilled_ml"] / v["total_ml"]), v


def mechanisms(scene):
    from sim_exam.tasks.d1.water import Water

    return [Water(scene)]


def build(level_config, seed, split, rng):
    scene = Scene(
        "D1", level_config["level"], seed, split, level_config["name"], level_config
    )
    add_station(scene)
    layout = config.level_layout(CONFIG, scene.level)
    source = vessel(layout["source_vessel"], split)
    receiver = vessel(layout["receiver_vessel"], split)
    source_xy, receiver_xy = layout["source_xy_m"], layout["receiver_xy_m"]
    if "position_ranges_m" in layout:
        position_rng = stream(seed, "D1", scene.level, "vessel_positions")
        clearance = (
            sum(layout["pad_diameters_m"].values()) / 2 + layout["pad_clearance_m"]
        )
        source_range = np.asarray(layout["position_ranges_m"]["source"])
        receiver_range = np.asarray(layout["position_ranges_m"]["receiver"])
        for _ in range(layout["position_attempts"]):
            source_xy = position_rng.uniform(*source_range.T).tolist()
            receiver_xy = position_rng.uniform(*receiver_range.T).tolist()
            if np.linalg.norm(np.subtract(source_xy, receiver_xy)) >= clearance:
                break
        else:
            raise ValueError("No separated D1 vessel and support positions")
        record(scene, source_xy_m=source_xy, receiver_xy_m=receiver_xy)
    pour_side, observation_side = "left", "right"
    if "pour_side_choices" in layout:
        pour_side = str(
            stream(seed, "D1", scene.level, "pour_side").choice(
                layout["pour_side_choices"]
            )
        )
        observation_side = "right" if pour_side == "left" else "left"
        if pour_side == "right":
            source_xy[1] *= -1
            receiver_xy[1] *= -1
        record(
            scene,
            source_xy_m=source_xy,
            receiver_xy_m=receiver_xy,
            pour_side=pour_side,
            observation_side=observation_side,
        )
    yaw = [0.0, 0.0, 0.0, 1.0]
    # The right arm is on -Y. Turn the original printed scale toward its
    # side view, leaving the source's neck grasp orientation unchanged.
    receiver_yaw = (
        Rotation.from_euler(
            "z",
            (np.pi / 2 if observation_side == "left" else -np.pi / 2)
            - receiver["label_heading_rad"],
        )
        .as_quat()
        .tolist()
    )
    source_z = Z + PAD_THICKNESS + layout["source_lift_m"]
    receiver_z = Z + PAD_THICKNESS
    add_body(
        scene,
        "source",
        source,
        [*source_xy, source_z],
        quaternion=yaw,
        tags=["required"],
    )
    add_body(
        scene,
        "receiver",
        receiver,
        [*receiver_xy, receiver_z],
        quaternion=receiver_yaw,
        static=True,
    )
    initial_ml = layout["initial_volume_ml"]
    water_path = f"{FOLDER}/initial-water-{int(initial_ml)}ml.glb"
    add_body(
        scene,
        "water_initial",
        {
            "id": f"c2-initial-water-{int(initial_ml)}",
            "size": source["size"],
            "color": "#a0d7eb",
            "mass": 0.0,
            "pool": "fixture",
            "collision": [],
            "visual": [
                {"shape": "mesh", "path": water_path, "preserve_material": True}
            ],
            "material_extensions": {
                "KHR_materials_ior": {"ior": layout["water_material"]["ior"]},
                "KHR_materials_transmission": {
                    "transmissionFactor": layout["water_material"]["transmission"]
                },
            },
            "dynamic_material": layout["water_material"],
        },
        [*source_xy, source_z],
        static=True,
        tags=["initial_state_only"],
    )
    for identity, xy in [("source_pad", source_xy), ("receiver_pad", receiver_xy)]:
        add_body(
            scene,
            identity,
            lab_pad(layout["pad_diameters_m"][identity]),
            [*xy, Z + PAD_THICKNESS / 2],
            static=True,
        )
    for variant, goal in enumerate(layout["goals"]):
        offset = goal.get("return_offset_m", layout["return_offset_m"])
        if offset[1] or offset[0] < 0:
            raise ValueError("D1 return instructions describe a +x offset only")
        return_xy = np.asarray(source_xy) + offset
        return_instruction = goal.get(
            "return_instruction", layout["return_instruction"]
        )
        target_ml = goal["target_volume_ml"]
        tolerance = None if scene.level == 1 else layout["volume_tolerance"]
        checkpoints = [
            Checkpoint("grasp_source", 0.15, "held", {"body": "source"}, stage="pick"),
            Checkpoint(
                "above_target",
                0.15,
                "pour_above",
                {},
                stage="align",
                requires=["grasp_source"],
            ),
            Checkpoint(
                "pour_started",
                0.15,
                "pour_started",
                {},
                stage="pour",
                requires=["above_target"],
            ),
            Checkpoint(
                "amount_ok",
                0.4,
                "pour_amount",
                {},
                stage="amount",
                requires=["pour_started"],
            ),
            Checkpoint(
                "place_back",
                0.15,
                "pour_returned",
                {},
                stage="return",
                requires=["amount_ok"],
            ),
        ]
        # Every number in the prompt comes from the data the predicates read.
        values = {
            "receiver": layout["receiver_name"],
            "initial_ml": initial_ml,
            "target_ml": target_ml,
            "low_ml": None if tolerance is None else target_ml * (1 - tolerance),
            "high_ml": None if tolerance is None else target_ml * (1 + tolerance),
            "received_pct": 100 * ALL_RECEIVED_FRACTION,
            "left_pct": 100 * ALL_LEFT_FRACTION,
            "above_cm": 100 * POUR_ABOVE_MAX_M,
            "mouth_mm": round(2000 * receiver["cavity"]["radius_m"]),
            "scale_side": observation_side,
            "upright_deg": round(float(np.degrees(np.arccos(UPRIGHT_COS))), 1),
            "return_mm": 1000 * RETURN_RADIUS_M,
            "return_offset_cm": 100 * offset[0],
            "settle_s": RETURN_SETTLE_S,
        }
        instruction = layout["instruction"].format(**values)
        scene.goals.append(
            {
                "id": f"water-return-{variant}",
                "instruction": f"{instruction} {return_instruction.format(**values)}",
                "target_volume_ml": target_ml,
                "volume_tolerance": tolerance,
                "target_scale_height_m": None
                if scene.level == 1
                else receiver["marks_ml"][str(int(target_ml))],
                "targets": [
                    {
                        "body": "source",
                        "asset_id": source["id"],
                        "position": [*return_xy, Z + PAD_THICKNESS],
                        "quaternion": yaw,
                    }
                ],
                "checkpoints": [asdict(c) for c in checkpoints],
                "quality": {"metric": "pour_quality", "pass": 0},
                "success_conditions": [
                    {"predicate": "pour_amount", "args": {}},
                    {"predicate": "pour_returned", "args": {}},
                ],
                "views": [
                    {
                        **reference_view(
                            target=[
                                *receiver_xy,
                                Z + layout["reference_view"]["target_height_m"],
                            ]
                        ),
                        "image": f"{FOLDER}/target-L{scene.level}-{variant}.png",
                    }
                ],
            }
        )
    scene.metadata.update(
        material_model="water_sph_v1",
        source_form=layout["source_vessel"],
        receiver_form=layout["receiver_vessel"],
        source_bottom_m=0.0,
        outlet_local=[0, 0, source["cavity"]["top_m"]],
        outlet_width_m=2 * source["cavity"]["radius_m"],
        receiver_height_m=receiver["cavity"]["top_m"],
        receiver_radius_m=receiver["cavity"]["radius_m"],
        layout_revision="c2-right-facing-scale-two-lab-pads-v2",
        scale_observation={
            "preferred_camera": observation_side,
            "scale_facing_world": [0, 1 if observation_side == "left" else -1, 0],
            "guidance": "Side view near the target graduation height; position the free wrist before pouring.",
        },
        water={
            "initial_volume_ml": initial_ml,
            "density_kg_m3": float(level_config["params"]["sph_density"]),
            "dynamic_viscosity_pa_s": float(level_config["params"]["sph_viscosity"]),
            "sample_spacing_m": 0.002,
            "initial_fill_height_m": fill_height(source["cavity_profile"], initial_ml),
        },
        time_model="continuous dynamics between action samples",
    )
    return scene


TASK = config.definition(
    CONFIG,
    build=build,
    mechanisms=mechanisms,
    predicates={
        "pour_above": above,
        "pour_started": started,
        "pour_amount": amount_ok,
        "pour_returned": returned,
    },
    metrics={"pour_quality": quality},
)
