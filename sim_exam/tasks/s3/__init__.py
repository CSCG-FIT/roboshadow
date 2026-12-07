"""S3 cabinet sorting with physical hinged doors."""

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.scene import Scene, add_body, primitive_asset
from sim_exam.core.station import TABLE_TOP_Z, add_station
from sim_exam.tasks import config
from sim_exam.tasks.common.object_geometry import PALETTE
from sim_exam.tasks.common.randomization import jitter_xy, record, stream
from sim_exam.tasks.common.wood_appearance import apply_wood_appearance

from .cabinet import (
    ASSET_FRONT_X,
    DOOR_CRASH_FORCE_N,
    add_hinge_mount,
    configure_cabinet,
    door_visual,
    place_cabinet,
)
from .contact_assets import apply_mesh_contacts
from .geometry import (
    STILL_S,
    all_placed,
    checkpoint,
    contained,
    goal,
    item,
    placement_quality,
    shelf,
    target,
)
from .visuals import apply_visuals, pool_manifest, sample_models

CONFIG = config.load(__file__)
# L3 door checkpoints: each lower door once opened this far, both finally shut
# to within DOOR_CLOSED_DEG. The L3 instruction quotes both.
DOOR_OPENED_DEG = 80
DOOR_CLOSED_DEG = 3


def instruction(layout, rule):
    """The goal's English prompt; every number comes from what scoring reads."""
    names = layout["value_names"][rule["rule"]]
    order = {
        "category": layout["categories"],
        "color": layout["color_names"],
        "material": layout["material_names"],
    }[rule["rule"]]
    values = [names[value] for value in order]
    doors = layout["doors"]
    return layout["instruction"].format(
        label=rule["label"],
        values=", ".join(values[:-1]) + " or " + values[-1],
        still_s=STILL_S,
        unmatched=layout["unmatched_items"],
        door_initial_deg=doors[0]["initial_deg"] if doors else 0,
        door_force_n=DOOR_CRASH_FORCE_N,
        door_open_deg=DOOR_OPENED_DEG,
        door_closed_deg=DOOR_CLOSED_DEG,
    )


def add_door(scene, name, col, initial_deg, layout):
    # Body origin is the hinge. All shapes are offset from it, preserving the opening.
    sign = -1 if col == 0 else 1
    # Base door (id, mass, colour); door_visual fits its size, collision and
    # visual to the P2 board surfaces.
    asset = primitive_asset(name, [0.065, 0.19, 0.17], "#936a43", mass=0.24)
    fitted = door_visual(asset, scene.level, col)
    add_hinge_mount(scene, name + "_hinge_mount", fitted)
    angle = sign * initial_deg * np.pi / 180
    b = add_body(
        scene,
        name,
        asset,
        fitted["hinge_position"],
        quaternion=Rotation.from_euler("z", angle).as_quat().tolist(),
        tags=["door"],
    )
    b["joint"] = {
        "type": "revolute",
        "axis": [0, 0, sign],
        "lower": -initial_deg * np.pi / 180,
        "upper": (layout["door_open_limit_deg"] - initial_deg) * np.pi / 180,
        "damping": layout["door_damping"],
    }
    scene.mechanisms.append(
        {
            "type": "hinged_door",
            "body": name,
            "initial_angle_deg": initial_deg,
            "sign": sign,
            # Torque of the magnetic latch (mechanisms.py), L3 only.
            "magnet_torque_nm": 0.15 if scene.level == 3 else 0,
        }
    )


def build(level_config, seed, split, rng):
    level = level_config["level"]
    layout = config.level_layout(CONFIG, level)
    scene = Scene("S3", level, seed, split, level_config["name"], level_config)
    add_station(scene)
    shelf(scene)
    categories = layout["categories"]
    examples = layout["examples"]
    scene.config["params"]["example_edge_margin_m"] = examples["edge_margin_m"]
    category_rng = stream(seed, "S3", level, "category")
    appearance_rng = stream(seed, "S3", level, "appearance")
    position_rng = stream(seed, "S3", level, "layout")
    cell_categories = category_rng.permutation(categories).tolist()
    cell_colors = appearance_rng.permutation(layout["color_names"]).tolist()
    cell_materials = appearance_rng.permutation(layout["material_names"]).tolist()
    item_categories = category_rng.permutation(categories).tolist()
    item_categories = (item_categories * 2)[: layout["items"]]
    item_colors = appearance_rng.permutation(layout["color_names"]).tolist()
    item_colors = (item_colors * 2)[: layout["items"]]
    item_materials = appearance_rng.permutation(layout["material_names"]).tolist()
    item_materials = (item_materials * 2)[: layout["items"]]
    n = layout["items"]
    unmatched = layout["unmatched_items"]
    # Models come from the split's pool on their own stream, so the category,
    # appearance and staging draws of a seed do not depend on the pool.
    model_rng = stream(seed, "S3", level, "models")
    example_models = sample_models(
        model_rng,
        [cell_categories[k] for k in range(4) for _ in range(examples["per_cell"])],
        split,
    )
    item_models = sample_models(model_rng, item_categories, split)
    unmatched_pool = sorted(
        name
        for name, info in pool_manifest()["models"].items()
        if info["category"] == "unmatched" and info["split"] == split
    )
    if unmatched > len(unmatched_pool):
        raise ValueError(f"S3 {split} pool has too few unmatched models")
    item_models += [
        unmatched_pool[i]
        for i in model_rng.choice(len(unmatched_pool), unmatched, replace=False)
    ]
    appearances = {}
    record(
        scene,
        cell_categories=cell_categories,
        cell_colors=cell_colors,
        cell_materials=cell_materials,
        item_categories=item_categories,
        item_colors=item_colors,
        item_materials=item_materials,
        example_models=example_models,
        item_models=item_models,
    )
    for row in range(2):
        for col in range(2):
            k = 2 * row + col
            region = scene.regions[f"cell_{row}_{col}"]
            for j in range(examples["per_cell"]):
                item(
                    scene,
                    f"example_{k}_{j}",
                    [
                        ASSET_FRONT_X + examples["depth_m"],
                        region["center"][1] + (j - 0.5) * examples["spacing_m"],
                        region["floor_z"] + 0.035,
                    ],
                    cell_categories[k],
                    PALETTE[cell_colors[k]],
                    split,
                    size=(0.035, 0.035, 0.070),
                    model=example_models[k * examples["per_cell"] + j],
                )
                appearances[f"example_{k}_{j}"] = (cell_colors[k], cell_materials[k])
    staging_positions = [list(xy) for xy in layout["staging_spots_m"][: n + unmatched]]
    staging_positions = position_rng.permutation(staging_positions).tolist()
    models = pool_manifest()["models"]
    for k in range(n + unmatched):
        staged = item(
            scene,
            f"item_{k}",
            [
                *jitter_xy(
                    position_rng, staging_positions[k], layout["staging_jitter_m"]
                ),
                TABLE_TOP_Z + 0.038,
            ],
            item_categories[k] if k < n else "unmatched",
            PALETTE[item_colors[k]] if k < n else models[item_models[k]]["color"],
            split,
            model=item_models[k],
        )
        if k < n:
            appearances[f"item_{k}"] = (item_colors[k], item_materials[k])
        else:
            # Unmatched items keep their generated texture; its colour name
            # matches none of the four example colours.
            scene.assets[staged["asset_id"]]["color_name"] = models[item_models[k]][
                "color_name"
            ]
        if level == 1:
            scene.assets[staged["asset_id"]].update(grasp_preload_n=6.0)
    for door in layout["doors"]:
        add_door(scene, door["name"], door["col"], door["initial_deg"], layout)
    spots = layout["target_spots"]
    for variant, rule in enumerate(layout["rules"]):
        targets = []
        occupancy = {}
        for k in range(n):
            attribute = rule["rule"]
            examples_by_rule = {
                "category": cell_categories,
                "color": cell_colors,
                "material": cell_materials,
            }[attribute]
            items_by_rule = {
                "category": item_categories,
                "color": item_colors,
                "material": item_materials,
            }[attribute]
            cell = examples_by_rule.index(items_by_rule[k])
            r = f"cell_{cell // 2}_{cell % 2}"
            slot_index = occupancy.get(cell, 0)
            occupancy[cell] = slot_index + 1
            spot = spots[slot_index]
            targets.append(
                target(
                    scene,
                    f"item_{k}",
                    r,
                    xy=[
                        ASSET_FRONT_X + spot["depth_m"],
                        scene.regions[r]["center"][1] + spot["dy_m"],
                    ],
                )
            )
        weight = 1.0 if level == 1 else 0.7
        cps = [
            checkpoint(
                f"item_{k}", weight / n, "contained", body=t["body"], region=t["region"]
            )
            for k, t in enumerate(targets)
        ]
        if level == 2:
            cps += [
                checkpoint(
                    f"stays_on_table_{k}", 0.1, "stays_on_table", body=f"item_{k}"
                )
                for k in range(n, n + unmatched)
            ]
            cps += [checkpoint("no_door_crash", 0.1, "no_door_crash")]
            # Left alone and no crash count only once every item is shelved.
            items = [f"item_{k}" for k in range(n)]
            for cp in cps[n:]:
                cp["requires"] = items
        if level == 3:
            cps += [
                checkpoint(f"door_opened_{k}", 0.05, "door_opened", door=door["name"])
                for k, door in enumerate(layout["doors"])
            ]
            cps += [checkpoint("doors_closed", 0.1, "doors_closed")]
            # The same door care as L2, so L3 is not easier on the doors.
            cps += [
                {
                    **checkpoint("no_door_crash", 0.1, "no_door_crash"),
                    "requires": [f"item_{k}" for k in range(n)],
                }
            ]
        goal(
            scene,
            f"rule_{variant}",
            instruction(layout, rule),
            targets,
            cps,
            view_target=layout["reference_view_target_m"],
            rule=rule["rule"],
            example_assignment={
                f"cell_{k // 2}_{k % 2}": {
                    "category": cell_categories,
                    "color": cell_colors,
                    "material": cell_materials,
                }[rule["rule"]][k]
                for k in range(4)
            },
        )
    scene.metadata.update(
        task_revision="S3-v3-feasibility",
        preview_focus=[0.44, 0, 0.18],
        preview_distance=1.7,
    )
    for g in scene.goals:
        for cp in g["checkpoints"]:
            if cp["id"].startswith("stays_on_table") or cp["id"] in {
                "doors_closed",
                "no_door_crash",
            }:
                cp["terminal_only"] = True
    configure_cabinet(scene)
    apply_visuals(scene)
    for identity, (color, material) in appearances.items():
        body = next(b for b in scene.bodies if b["id"] == identity)
        asset = scene.assets[body["asset_id"]]
        asset.update(color=PALETTE[color], color_name=color, material_name=material)
        if material == "wood":
            apply_wood_appearance(asset, color, finish="stain")
        else:
            asset["surface_material"] = {
                "roughness": {"metal": 0.20, "ceramic": 0.12, "plastic": 0.55}[
                    material
                ],
                "metallic": 0.9 if material == "metal" else 0.0,
            }
    apply_mesh_contacts(scene)
    place_cabinet(scene, layout["cabinet_front_x_m"])
    return scene


def stays_on_table(ev, state, body):
    p = state["bodies"][body]["position"]
    return bool(
        p[0] < 0.37 and abs(p[1]) < 0.77 and abs(p[2] - TABLE_TOP_Z - 0.0375) < 0.025
    )


def no_door_crash(ev, state):
    return state.get("mechanisms", {}).get("cabinet", {}).get("door_crashes", 0) == 0


def door_opened(ev, state, door):
    return (
        state.get("mechanisms", {})
        .get("cabinet", {})
        .get("max_angles_deg", {})
        .get(door, 0)
        >= DOOR_OPENED_DEG
    )


def doors_closed(ev, state):
    values = state.get("mechanisms", {}).get("cabinet", {}).get("angles_deg", {})
    return (
        len(values) == 2
        and all(abs(v) <= DOOR_CLOSED_DEG for v in values.values())
        and all_placed(ev, state)
        and ev.stable(list(values), STILL_S, state, released=True)
    )


def cabinet_quality(ev, state):
    quality, extras = placement_quality(ev, state)
    cabinet = state.get("mechanisms", {}).get("cabinet", {})
    extras.update(
        {
            key: cabinet[key]
            for key in ["door_crashes", "peak_door_force_n"]
            if key in cabinet
        }
    )
    if ev.scene.level == 2:
        unmatched = [
            b["id"]
            for b in ev.scene.bodies
            if ev.scene.assets[b["asset_id"]].get("category") == "unmatched"
        ]
        wrong = [
            name
            for name in unmatched
            if any(
                contained(ev, state, name, region, False) for region in ev.scene.regions
            )
        ]
        extras["over_generalization_rate"] = len(wrong) / len(unmatched)
        extras["misplaced_unmatched"] = wrong
    return quality, extras


def mechanisms(scene):
    from .mechanisms import Cabinet

    return [Cabinet(scene)] if scene.level > 1 else []


TASK = config.definition(
    CONFIG,
    build=build,
    mechanisms=mechanisms,
    predicates={
        "contained": contained,
        "all_placed": all_placed,
        "stays_on_table": stays_on_table,
        "no_door_crash": no_door_crash,
        "door_opened": door_opened,
        "doors_closed": doors_closed,
    },
    metrics={"placement_quality": cabinet_quality},
)
