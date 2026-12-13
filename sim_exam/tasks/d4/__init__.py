"""D4: rotating friction surface carrying separate bowls and food proxies."""

import copy
import json
from dataclasses import asdict
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.scene import Scene, add_body, primitive_asset
from sim_exam.core.station import TABLE_TOP_Z as Z
from sim_exam.core.station import add_station
from sim_exam.paths import asset_root
from sim_exam.tasks import config
from sim_exam.tasks.common.generated_assets import apply_generated_visual
from sim_exam.tasks.common.randomization import record, stream
from sim_exam.tasks.d2.common import bowl, cp, goals, target

CONFIG = config.load(__file__)
LAYOUT = CONFIG["layout"]
TURNTABLE_X = LAYOUT["turntable_x_m"]
RING_RADIUS = LAYOUT["bowl_ring_radius_m"]
FOOD_SCALE = 1.5
FOOD_COLORS = {
    "salmon": "#e99966",
    "tuna": "#aa4054",
    "bun": "#dcc293",
    "fruit": "#a9b34c",
}
# A served dish counts once it is released and has stayed still this long.
DISH_SETTLE_S = 1.0
# The returned bowl must ride in the marked slot untouched this long.
RETURN_HOLD_S = 2.0


def food_offset(asset):
    """Clear the fitted inner wall at the enlarged footprint's outer corners."""
    profile = np.asarray(bowl_collision()["interior_support_profile_m"])
    radius = np.linalg.norm(np.asarray(asset["size"][:2]) / 2)
    bottom = np.interp(radius, profile[:, 0], profile[:, 1])
    return float(bottom + asset["size"][2] / 2 + 0.001)


@lru_cache(maxsize=1)
def bowl_collision():
    return json.loads((asset_root() / "tasks/e3/bowl-collision.json").read_text())


@lru_cache(maxsize=1)
def porcelain_bowl():
    return json.loads(
        (asset_root() / "tasks/e3/porcelain-bowl/manifest.json").read_text()
    )


def serving_bowl(identity):
    asset = bowl(identity)
    manifest = porcelain_bowl()
    # Smooth glazed porcelain lathed over the same fitted collision
    # (scripts/assets/prepare-e3-porcelain-bowl.py).
    asset["visual"] = [
        {
            "shape": "mesh",
            "path": "tasks/e3/porcelain-bowl/visual.glb",
            "sha256": manifest["sha256"],
            "preserve_material": True,
            "preserve_vertex_normals": True,
        }
    ]
    asset["preserve_material"] = True
    asset["provenance"] = {
        "physics": asset.get("provenance"),
        "visual": {k: v for k, v in manifest.items() if k != "measured_profile_m"},
    }
    asset["collision"] = copy.deepcopy(bowl_collision()["parts"])
    asset["visual_collision_alignment"] = (
        "Clipped surface of the Tripo source: floor and 72 convex wall patches; open "
        "cavity preserved. The lathed visual lies within 0.6 mm of these patches."
    )
    asset.update(
        contact_dimension=6,
        torsional_friction=0.003,
        grasp_preload_n=6.0,
        grasp_release_force_n=9.0,
        grasp_opening_step_m=0.00005,
        grasp_low_force_samples=1,
        grasp_ik_attempts=6,
        grasp_require_open_clearance=True,
        grasp_clearance_check_m=0.060,
        grasp_joint_margin_rad=0.08,
        symmetry_axis=[0, 0, 1],
        grasp_sites=[
            {
                "name": f"rim_{j}",
                # 11 mm below the 20 mm rim: engage the finger pads,
                # leaving the open inner jaw clear of the bowl floor.
                "position": [0.048 * np.cos(a), 0.048 * np.sin(a), 0.009],
                "closing_axis": [np.cos(a), np.sin(a), 0],
                "width_m": 0.004,
                "opening_m": 0.018,
                "tilts_deg": [20, 35, 50, 65],
            }
            for j, a in enumerate(np.linspace(0, 2 * np.pi, 8, endpoint=False))
        ],
    )
    return asset


def serving_mat(size=None):
    original = np.asarray(LAYOUT["mat_size_m"])
    size = original.tolist() if size is None else list(size)
    asset = primitive_asset("e3_tray", size, "#718976")
    asset["visual"] = [
        dict(
            shape="mesh",
            path="tasks/e3/serving-mat.glb",
            preserve_material=True,
        )
    ]
    asset["preserve_material"] = True
    asset["provenance"] = json.loads(
        (asset_root() / "tasks/e3/serving-mat-provenance.json").read_text()
    )
    digest = asset["provenance"]["sha256"]
    asset["visual"][0]["sha256"] = digest
    asset["collision"] = [
        json.loads((asset_root() / "tasks/e3/serving-mat-collision.json").read_text())
    ]
    scale = (np.asarray(size) / original).tolist()
    for part in [*asset["visual"], *asset["collision"]]:
        part["scale"] = scale
    return asset


def food_asset(identity, kind, color, split):
    names = {
        "salmon": "salmon_nigiri",
        "tuna": "tuna_nigiri",
        "bun": "steamed_bun",
        "fruit": "strawberry",
    }
    size = (
        [0.037, 0.026, 0.020]
        if kind in {"salmon", "tuna"}
        else [0.030, 0.030, 0.024]
        if kind == "bun"
        else [0.026, 0.026, 0.025]
    )
    size = [value * FOOD_SCALE for value in size]
    asset = primitive_asset(
        identity, size, color, mass=0.012 * FOOD_SCALE**3, friction=0.9, pool=split
    )
    return apply_generated_visual(asset, names[kind], size=size)


def _pickup(bowl_foods, order):
    """Ring bowls serving ``order``: for each food, the next bowl holding it."""
    indices = []
    for food in order:
        indices.append(
            next(
                i
                for i, name in enumerate(bowl_foods)
                if name == food and i not in indices
            )
        )
    return indices


def build(level_config, seed, split, rng):
    level_config["control"]["interpolation"] = "linear"
    level = level_config["level"]
    layout = config.level_layout(CONFIG, level)
    scene = Scene("D4", level, seed, split, level_config["name"], level_config)
    serving_side = (
        str(stream(seed, "D4", level, "serving_side").choice(layout["side_choices"]))
        if "side_choices" in layout
        else "left"
    )
    sign = 1 if serving_side == "left" else -1
    if sign < 0:
        layout["tray_xy_m"][1] *= sign
        layout["tray_slots_xy_m"] = [
            [x, sign * y] for x, y in layout["tray_slots_xy_m"]
        ]
        layout["order_card"]["xy_m"][1] *= sign
        # The printed top points away from the robot bases on either side.
        # Reflecting yaw would turn the order upside down for the reader.
        layout["rpm"] *= sign
    scene.metadata["serving_side"] = serving_side
    if "fixture_jitter_m" in layout:
        fixture_rng = stream(seed, "D4", level, "fixtures")
        for key, half in (
            ("tray_xy_m", np.asarray(layout["mat_size_m"][:2]) / 2),
            ("order_card", np.asarray(layout["order_card"]["size_m"][:2])[::-1] / 2),
        ):
            origin = layout[key] if key == "tray_xy_m" else layout[key]["xy_m"]
            for _ in range(layout["fixture_attempts"]):
                offset = fixture_rng.uniform(
                    -layout["fixture_jitter_m"], layout["fixture_jitter_m"], 2
                )
                xy = np.asarray(origin) + offset
                nearest = np.maximum(np.abs(xy - [TURNTABLE_X, 0]) - half, 0)
                if np.linalg.norm(nearest) >= 0.20 + layout["fixture_clearance_m"]:
                    break
            else:
                raise ValueError("No D4 fixture position clear of the turntable")
            if key == "tray_xy_m":
                layout[key] = xy.tolist()
                layout["tray_slots_xy_m"] = (
                    np.asarray(layout["tray_slots_xy_m"]) + offset
                ).tolist()
            else:
                layout[key]["xy_m"] = xy.tolist()
        record(
            scene,
            tray_xy_m=layout["tray_xy_m"],
            order_card_xy_m=layout["order_card"]["xy_m"],
        )
    scene.metadata["order_card_pose"] = layout["order_card"]
    record(scene, serving_side=serving_side)
    food_rng = stream(seed, "D4", level, "inventory")
    layout["bowl_foods"] = food_rng.permutation(layout["bowl_foods"]).tolist()
    kinds = list(layout["food_names"])
    combinations_ = list(combinations(kinds, layout["order_kinds"]))
    selected = stream(seed, "D4", level, "goals").choice(
        len(combinations_), 2, replace=False
    )
    layout["orders"] = [
        list(combinations_[int(i)]) * layout["order_quantity"] for i in selected
    ]
    if level == 3:
        layout["replacement_orders"] = [
            [kind for kind in kinds if kind not in order] for order in layout["orders"]
        ]
    schedule = layout["speed_schedule"]
    motion_rng = stream(seed, "D4", level, "motion")
    times, rpms = [0.0], [float(layout["rpm"])]
    if level == 3:
        times = np.r_[
            0,
            np.cumsum(
                motion_rng.uniform(*schedule["interval_s"], schedule["intervals"])
            ),
        ].tolist()
        rpms = motion_rng.uniform(*schedule["rpm"], len(times))
        if motion_rng.random() < schedule["reverse_probability"]:
            rpms[schedule["reverse_from_interval"] :] *= -1
        rpms = rpms.tolist()
    record(
        scene,
        bowl_foods=layout["bowl_foods"],
        orders=layout["orders"],
        replacement_orders=layout.get("replacement_orders", []),
    )
    scene.mechanisms.append(
        dict(
            id="rotating_dining",
            type="rotating_dining",
            rpm=layout["rpm"],
            speed_schedule=layout["speed_schedule"] if level == 3 else None,
            speed_times_s=times,
            speed_rpms=rpms,
            order_change=layout.get("order_change"),
            order_card_height_m=layout.get("order_card_height_m", 0),
            order_card_flip_s=layout.get("order_card_flip_s", 0),
        )
    )
    add_station(scene)
    add_body(
        scene,
        "turntable",
        apply_generated_visual(
            primitive_asset(
                "e3_turntable",
                [0.40, 0.40, 0.025],
                "#a47d50",
                shape="cylinder",
                mass=1,
                friction=0.9,
            ),
            "e3_wooden_turntable",
        ),
        [TURNTABLE_X, 0, Z + 0.018],
        kinematic=True,
    )
    add_body(
        scene,
        "tray",
        serving_mat(layout["mat_size_m"]),
        [*layout["tray_xy_m"], Z + 0.003],
        static=True,
    )
    phase = float(stream(seed, "D4", level, "phase").uniform(0, 2 * np.pi))
    food_names = layout["bowl_foods"]
    for i in range(layout["turntable_bowls"]):
        angle = phase + i * np.pi / 4
        xy = [TURNTABLE_X + RING_RADIUS * np.cos(angle), RING_RADIUS * np.sin(angle)]
        dish = serving_bowl(f"e3_bowl_{i}")
        add_body(
            scene,
            f"bowl_{i}",
            dish,
            [*xy, Z + 0.052],
            tags=["required"],
        )
        food = food_asset(
            f"e3_{food_names[i]}_{i}", food_names[i], FOOD_COLORS[food_names[i]], split
        )
        add_body(
            scene,
            f"food_{i}",
            food,
            [*xy, Z + 0.052 + food_offset(food)],
            tags=["food"],
        )
    if level == 3:
        return_xy = layout["return_mat_xy_m"]
        return_mat = serving_mat()
        return_mat["id"] = "e3_return_mat"
        add_body(
            scene,
            "return_mat",
            return_mat,
            [*return_xy, Z + 0.003],
            quaternion=Rotation.from_euler(
                "z", layout["return_mat_yaw_deg"], degrees=True
            )
            .as_quat()
            .tolist(),
            static=True,
        )
        angle = phase + 7 * np.pi / 4
        marker = primitive_asset("e3_empty_slot", [0.4, 0.4, 0.001], "#e2ba5e")
        marker["visual"] = [
            dict(
                shape="annulus",
                inner_radius=0.045,
                outer_radius=0.049,
                height=0.0003,
                segments=64,
                position=[
                    RING_RADIUS * np.cos(angle),
                    RING_RADIUS * np.sin(angle),
                    0.0128,
                ],
            )
        ]
        marker["collision"] = []
        add_body(
            scene,
            "empty_slot_marker",
            marker,
            [TURNTABLE_X, 0, Z + 0.018],
            kinematic=True,
        )
        add_body(
            scene,
            "bowl_7",
            serving_bowl("e3_bowl_7"),
            [*return_xy, Z + 0.026],
            tags=["required"],
        )
        food = food_asset(
            "e3_return_food", food_names[7], FOOD_COLORS[food_names[7]], split
        )
        add_body(
            scene,
            "food_7",
            food,
            [*return_xy, Z + 0.026 + food_offset(food)],
            tags=["food"],
        )
    slots = layout["tray_slots_xy_m"]
    # Two orders; each level writes its instruction and checkpoints below.
    goals(scene, "order", [], "", [], metric="dining_quality", count=2)
    descriptions = layout["food_names"]
    wording = {
        "count": layout["order_quantity"],
        "kinds": layout["order_kinds"],
        "side": serving_side,
        "card_side": "left" if layout["order_card"]["xy_m"][1] > 0 else "right",
        "return_side": (
            "left" if layout.get("return_mat_xy_m", [0, 1])[1] > 0 else "right"
        ),
        "settle_s": DISH_SETTLE_S,
        "hold_s": RETURN_HOLD_S,
    }
    food_by_body = {
        b["id"]: scene.assets[b["asset_id"]]
        for b in scene.bodies
        if b["id"].startswith("food_")
    }
    for variant, goal in enumerate(scene.goals):
        classes = layout["orders"][variant]
        indices = _pickup(food_names[: layout["turntable_bowls"]], classes)
        if level == 1:
            checkpoints = [
                cp(
                    f"served_{k + 1}",
                    0.5,
                    "food_class_on_tray",
                    food=classes[0],
                    count=k + 1,
                )
                for k in range(2)
            ]
            goal["instruction"] = layout["instruction"].format(
                food=descriptions[classes[0]], **wording
            )
        elif level == 2:
            checkpoints = [
                cp(f"served_{food}", 1 / 3, "food_class_on_tray", food=food, count=1)
                for food in classes
            ]
            goal["instruction"] = layout["instruction"].format(**wording)
        else:
            later = layout["replacement_orders"][variant]
            checkpoints = [
                cp(
                    f"initial_{food}",
                    0.15,
                    "food_class_on_tray",
                    food=food,
                    count=1,
                    window="initial",
                )
                for food in classes
            ]
            checkpoints += [
                cp(
                    f"replacement_{food}",
                    0.15,
                    "food_class_on_tray",
                    food=food,
                    count=1,
                    window="replacement",
                )
                for food in later
            ]
            checkpoints += [cp("served_to_slot", 0.4, "served_to_slot")]
            goal["replacement_classes"] = later
            goal["instruction"] = layout["instruction"].format(**wording)
        all_indices = indices
        if level == 3:
            replacement = _pickup(food_names[: layout["turntable_bowls"]], later)
            goal["replacement_indices"] = replacement
            all_indices = [*indices, *replacement]
        goal["pickup_indices"] = indices
        goal["order_classes"] = classes
        goal["checkpoints"] = [asdict(c) for c in checkpoints]
        goal["targets"] = [
            target(scene, f"bowl_{i}", [*slots[k], Z + 0.026])
            for k, i in enumerate(all_indices)
        ]
        goal["reference_objects"] = [
            *goal["targets"],
            *[
                target(
                    scene,
                    f"food_{i}",
                    [*slots[k], Z + 0.026 + food_offset(food_by_body[f"food_{i}"])],
                )
                for k, i in enumerate(all_indices)
            ],
        ]
        required = [*classes, *goal.get("replacement_classes", [])]
        goal["success_conditions"] = [
            {
                "predicate": "food_class_on_tray",
                "args": {"food": food, "count": required.count(food)},
            }
            for food in sorted(set(required))
        ]
        # Every level asks that no bowl spill its food, served or not.
        goal["failure_conditions"] = [
            {"predicate": "food_spilled", "args": {}, "reason": "food_spilled"}
        ]
        if level == 3:
            goal["success_conditions"].append(
                {"predicate": "served_to_slot", "args": {}}
            )
    scene.metadata.update(
        task_revision="D4-complete-orders-and-return",
        initial_phase=phase,
        rpm=layout["rpm"],
        food_labels=list(food_names),
        food_assets="Tripo P2-20260801 PBR visuals; separate analytic collision",
        food_scale=FOOD_SCALE,
        food_mass_scaling="constant density; mass scales with volume",
        empty_slot=7 if level == 3 else None,
        weak_adhesion="bounded force coupling; break thresholds provisional",
        tray_slots_xy_m=slots,
    )
    scene.metadata["appearance"] = {
        b["asset_id"]: {"texture_scale_m": 0.1, "roughness": 0.25, "metallic": 0.0}
        for b in scene.bodies
        if b["id"].startswith("bowl_")
    }
    return scene


# Landscape order card in front of the right arm (task.yaml: layout.order_card).
ORDER_CARD_SIZE = tuple(LAYOUT["order_card"]["size_m"])


def finalize_scene(scene):
    from sim_exam.tasks.d4.cards import order_image

    layout = config.level_layout(CONFIG, scene.level)
    card_layout = scene.metadata["order_card_pose"]
    card = primitive_asset(
        "e3_order_card",
        list(ORDER_CARD_SIZE),
        "#eee8da",
        texture={"image": order_image(scene.goal["order_classes"])},
    )
    add_body(
        scene,
        "order_card",
        card,
        [
            *card_layout["xy_m"],
            Z + layout.get("order_card_height_m", 0) + ORDER_CARD_SIZE[2] / 2,
        ],
        quaternion=Rotation.from_euler("z", card_layout["yaw_deg"], degrees=True)
        .as_quat()
        .tolist(),
        static=scene.level < 3,
        kinematic=scene.level == 3,
    )
    if scene.level == 3:
        card["collision"] = []
        rear = copy.deepcopy(card)
        rear["id"] = "e3_replacement_card"
        rear["texture"]["image"] = order_image(
            scene.goal["replacement_classes"], replacement=True
        )
        add_body(
            scene,
            "replacement_order_card",
            rear,
            [
                *card_layout["xy_m"],
                Z + layout["order_card_height_m"] - ORDER_CARD_SIZE[2] / 2,
            ],
            quaternion=(
                Rotation.from_euler("z", card_layout["yaw_deg"], degrees=True)
                * Rotation.from_euler("x", np.pi)
            )
            .as_quat()
            .tolist(),
            kinematic=True,
        )
        add_body(
            scene,
            "order_card_stand",
            primitive_asset(
                "e3_card_stand",
                [*layout["order_card_stand_xy_m"], layout["order_card_height_m"]],
                "#32493d",
            ),
            [*card_layout["xy_m"], Z + layout["order_card_height_m"] / 2],
            static=True,
        )
    scene.metadata["order_initial"] = scene.goal["pickup_indices"]
    scene.metadata["order_replacement"] = scene.goal.get("replacement_indices", [])
    scene.metadata["order_card"] = {
        "phase": "initial",
        "classes": scene.goal["order_classes"],
        "reader": ("left" if scene.metadata["serving_side"] == "right" else "right")
        + " wrist camera",
        "replacement_display": "measured motorized card flip"
        if scene.level == 3
        else None,
    }
    return scene


def food_inside(state, index):
    """Food ``index`` lies in its own bowl: within 35 mm across, 25 mm up or down."""
    a = np.asarray(state["bodies"][f"bowl_{index}"]["position"])
    b = np.asarray(state["bodies"][f"food_{index}"]["position"])
    return bool(np.linalg.norm(a[:2] - b[:2]) < 0.035 and abs(a[2] - b[2]) < 0.025)


def food_spilled(ev, state):
    """Some bowl, ordered or not, has lost its food (a failure condition)."""
    return any(
        not food_inside(state, i)
        for i in range(len(ev.scene.config["randomization"]["bowl_foods"]))
        if f"bowl_{i}" in state["bodies"]
    )


def dish_on_tray(ev, state, index):
    from sim_exam.core.contacts import held_by

    a = np.array(state["bodies"][f"bowl_{index}"]["position"])
    bodies = {body["id"]: body for body in ev.scene.bodies}
    mat = ev.scene.assets[bodies["tray"]["asset_id"]]
    dish = ev.scene.assets[bodies[f"bowl_{index}"]["asset_id"]]
    center = np.asarray(state["bodies"]["tray"]["position"])
    inner = (np.asarray(mat["size"][:2]) - dish["size"][:2]) / 2
    normal = Rotation.from_quat(state["bodies"][f"bowl_{index}"]["quaternion"]).apply(
        [0, 0, 1]
    )
    return bool(
        np.all(abs(a[:2] - center[:2]) < inner)
        and abs(a[2] - (Z + 0.026)) < 0.004
        and normal[2] >= np.cos(ev.scene.config["tolerance"]["rotation_rad"])
        and food_inside(state, index)
        and held_by(f"bowl_{index}", state) is None
        and ev.stable([f"bowl_{index}"], DISH_SETTLE_S, state, released=True)
    )


def food_class_on_tray(ev, state, food, count=1, window=None):
    phase = (
        state.get("mechanisms", {})
        .get("rotating_dining", {})
        .get("order_phase", "initial")
    )
    if window is not None and window != phase:
        return False
    return (
        sum(
            dish_on_tray(ev, state, i)
            for i, name in enumerate(ev.scene.config["randomization"]["bowl_foods"])
            if name == food and not (ev.scene.level == 3 and i == 7)
        )
        >= count
    )


def served_to_slot(ev, state):
    from sim_exam.core.contacts import held_by, robot_contact_bodies

    initial = {body["id"]: body for body in ev.scene.bodies}
    offset = np.subtract(
        initial["bowl_0"]["position"][:2], initial["turntable"]["position"][:2]
    )
    initial_phase = float(np.arctan2(offset[1], offset[0]))

    def matches(s):
        angle = (
            s["mechanisms"]["rotating_dining"]["angle_rad"]
            + initial_phase
            + 7 * np.pi / 4
        )
        desired = np.array(
            [
                TURNTABLE_X + RING_RADIUS * np.cos(angle),
                RING_RADIUS * np.sin(angle),
            ]
        )
        bowl_position = np.array(s["bodies"]["bowl_7"]["position"])
        return (
            held_by("bowl_7", s) is None
            and "bowl_7" not in robot_contact_bodies(s)
            and np.linalg.norm(bowl_position[:2] - desired)
            <= ev.scene.config["tolerance"]["position_m"]
            and abs(bowl_position[2] - (Z + 0.052)) < 0.01
            and food_inside(s, 7)
            and Rotation.from_quat(s["bodies"]["bowl_7"]["quaternion"]).apply(
                [0, 0, 1]
            )[2]
            >= np.cos(ev.scene.config["tolerance"]["rotation_rad"])
        )

    window = [
        s for s in ev.history if s["time"] >= state["time"] - RETURN_HOLD_S - 1e-8
    ]
    return bool(
        window
        and state["time"] - window[0]["time"] >= RETURN_HOLD_S - 1e-8
        and all(matches(s) for s in [*window, state])
    )


def quality(ev, state):
    # No calibrated reference time yet: quality is 1 on completion, else 0.
    complete = all(c["id"] in ev.first_achieved for c in ev.checkpoints)
    return (1.0 if complete else 0.0), {
        "time_reference": "provisional; not yet calibrated"
    }


def mechanisms(scene):
    from .mechanism import Dining

    return [Dining(scene)]


TASK = config.definition(
    CONFIG,
    build=build,
    mechanisms=mechanisms,
    finalize_scene=finalize_scene,
    predicates={
        "dish_on_tray": dish_on_tray,
        "served_to_slot": served_to_slot,
        "food_class_on_tray": food_class_on_tray,
        "food_spilled": food_spilled,
    },
    metrics={"dining_quality": quality},
    # Q depends only on which checkpoints were achieved.
    quality_settled={"dining_quality": lambda ev, state: True},
)
