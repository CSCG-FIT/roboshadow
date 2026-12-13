"""S4: pick a shopping list from a two-shelf convenience-store cabinet into a basket."""

from collections import Counter
from math import cos, radians, sin

from sim_exam.core.scene import Scene
from sim_exam.core.station import TABLE_TOP_Z, add_station
from sim_exam.tasks import config
from sim_exam.tasks.s3.geometry import (
    COLORS,
    STILL_S,
    checkpoint,
    contained,
    goal,
    item,
    shelf,
    target,
)
from sim_exam.tasks.s4.contacts import (
    add_metal_tray,
    align_robots,
    fit_products,
)
from sim_exam.tasks.s4.layout import sample_positions
from sim_exam.tasks.s4.menu import add_menu
from sim_exam.tasks.s4.visuals import apply_product_visuals, apply_visuals

CONFIG = config.load(__file__)
# Product catalog (task.yaml); the index picks the proxy colour, and 0, 1, 6
# and 7 are bottles.
PRODUCTS = CONFIG["layout"]["products"]
# list_inspected: the menu held and lifted more than MENU_LIFT_M, or a wrist
# camera within INSPECT_DISTANCE_M of it, facing it, for INSPECT_DWELL_S. The
# L3 instruction quotes these values.
MENU_LIFT_M = 0.015
INSPECT_DISTANCE_M = 0.15
INSPECT_DWELL_S = 1.0


def instruction(layout, counts):
    """The order's English prompt: L1/L2 list it, L3 points at the menu card."""
    items = layout["list_separator"].join(
        layout["list_item"].format(name=name, count=count)
        for name, count in counts.items()
    )
    menu = layout.get("paper_list_xy_m")
    return layout["instruction"].format(
        items=items,
        still_s=STILL_S,
        menu_side=None if menu is None else "left" if menu[1] > 0 else "right",
        inspect_distance_cm=INSPECT_DISTANCE_M * 100,
        inspect_dwell_s=INSPECT_DWELL_S,
        menu_lift_cm=MENU_LIFT_M * 100,
    )


def build(level_config, seed, split, rng):
    level = level_config["level"]
    layout = config.level_layout(CONFIG, level)
    scene = Scene("S4", level, seed, split, level_config["name"], level_config)
    add_station(scene)
    align_robots(scene)
    shelf(scene, width=0.500, divider=False)
    shift = sample_positions(scene, layout)
    for body in scene.bodies:
        if body["id"].startswith("shelf_"):
            body["position"][0] += shift[0]
            body["position"][1] += shift[1]
    for name, region in scene.regions.items():
        if name.startswith("cell_"):
            region["center"][0] += shift[0]
            region["center"][1] += shift[1]
    add_metal_tray(scene, layout["tray_xy_m"])
    scene.metadata["tray_candidate_spots_m"] = layout["tray_spots_m"]
    from sim_exam.tasks.s4.orders import sample

    orders = sample(scene, layout, PRODUCTS)
    stock = layout["stock"]
    slots = layout["shelf_slots"]
    for k, product in enumerate(stock):
        sku = PRODUCTS.index(product)
        row = k // 4 if k < 8 else 0
        y = slots["y_start_m"] - slots["y_step_m"] * (k % 4)
        x = slots["front_x_m"] if k < 8 else slots["back_x_m"]
        if "stock_slot_xy_m" in layout:
            x, y = layout["stock_slot_xy_m"][k]
        floor = TABLE_TOP_Z + [0.020, 0.198][row]
        body = item(
            scene,
            f"product_{k}",
            [x, y, floor + 0.0455],
            PRODUCTS[sku],
            COLORS[sku % 4],
            split,
            size=(0.042, 0.042 if sku in [0, 1, 6, 7] else 0.048, 0.09),
            sku=PRODUCTS[sku],
            shape="cylinder" if sku in [0, 1, 6, 7] else "box",
        )
        scene.assets[body["asset_id"]].update(
            grasp_from_top_m=0.04 if sku in {0, 1, 6, 7} else 0.025,
            grasp_clearance_check_m=0.055,
            grasp_preload_n=3.0,
            grasp_opening_step_m=0.0001,
            grasp_release_force_n=4.5,
            grasp_low_force_samples=2,
        )
        if sku in {0, 1, 6, 7}:
            if level > 1:
                scene.assets[body["asset_id"]].update(
                    symmetry_axis=[0, 0, 1],
                    # Grasp-direction hint stored with the asset; the rear
                    # bottle (slot 8) stands close to the cabinet side.
                    grasp_world_directions=[[-sin(radians(5)), cos(radians(5)), 0]]
                    if k == 8
                    else [[0, 1, 0], [1, 0, 0]],
                )
        scene.assets[body["asset_id"]]["printed_text"] = PRODUCTS[sku]
    fit_products(scene)
    for variant, order in enumerate(layout["orders"]):
        chosen = [pick["slot"] for pick in order]
        targets = []
        for pick in order:
            targets.append(
                target(
                    scene,
                    f"product_{pick['slot']}",
                    "basket",
                    xy=pick["tray_xy_m"],
                )
            )
        total = len(targets)
        cps = [
            checkpoint(
                f"pick_{k}",
                (0.85 if level == 3 else 1) / total,
                "sku_contained",
                sku=stock[chosen[k]],
                count=sum(stock[chosen[j]] == stock[chosen[k]] for j in range(k + 1)),
            )
            for k, t in enumerate(targets)
        ]
        if level == 3:
            cps += [
                checkpoint("list_inspected", 0.05, "list_inspected"),
                checkpoint("out_of_stock_skipped", 0.1, "no_extras"),
            ]
            # Nothing extra in the basket counts only once the order is in it.
            cps[-1]["requires"] = [f"pick_{k}" for k in range(len(targets))]
        counts = {}
        for k in chosen:
            counts[stock[k]] = counts.get(stock[k], 0) + 1
        goal(
            scene,
            f"order_{variant}",
            instruction(layout, counts),
            targets,
            cps,
            view_target=layout["reference_view_target_m"],
            shopping_list=counts,
            excluded=orders[variant]["excluded"],
            out_of_stock=orders[variant]["out_of_stock"],
            quality={"metric": "pick_error"},
            success_conditions=[
                {"predicate": "all_placed", "args": {}},
                {"predicate": "no_extras", "args": {}},
            ],
        )
    scene.metadata.update(
        task_revision="S4-v3-surface-contacts-steel-tray-v6-20260923",
        asset_status="PBR cabinet and tray; P2.0 products with redesigned milk and reviewed water V3.5 textures; labels not perception-qualified",
        inventory_count=len(stock),
        preview_focus=[0.4, 0, 0.15],
        preview_distance=1.7,
    )
    apply_visuals(scene)
    apply_product_visuals(scene)
    return scene


def basket_counts(ev, state, stable=False):
    return Counter(
        ev.scene.assets[b["asset_id"]]["sku"]
        for b in ev.scene.bodies
        if "item" in b["tags"] and contained(ev, state, b["id"], "basket", stable)
    )


def sku_contained(ev, state, sku, count):
    return basket_counts(ev, state, True)[sku] >= count


def order_complete(ev, state):
    return basket_counts(ev, state, True) == Counter(
        ev.goal["shopping_list"]
    ) and no_extras(ev, state)


def no_extras(ev, state):
    wanted = Counter(ev.goal["shopping_list"])
    return not (basket_counts(ev, state) - wanted)


def pick_error(ev, state):
    wanted, actual = Counter(ev.goal["shopping_list"]), basket_counts(ev, state)
    errors = sum((actual - wanted).values()) + sum((wanted - actual).values())
    return max(0.0, 1 - errors / sum(wanted.values())), {"pick_errors": errors}


def finalize_scene(scene):
    if scene.level == 3:
        from sim_exam.tasks.common.drawings import view

        layout = config.level_layout(CONFIG, scene.level)
        add_menu(scene, layout["paper_list_xy_m"])
        recipe = scene.assets["paper_list"]["texture"]["image"]
        scene.goal["views"] = [{**view(recipe, "shopping-list"), "height": 376}]
    return scene


def list_inspected(ev, state):
    """Require a measured wrist camera to face the paper within 150 mm for 1 s."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    from sim_exam.core.contacts import held_by

    original = next(b for b in ev.scene.bodies if b["id"] == "paper_list")
    if (
        held_by("paper_list", state)
        and state["bodies"]["paper_list"]["position"][2]
        > original["position"][2] + MENU_LIFT_M
    ):
        return True
    window = [
        s for s in ev.history if s["time"] >= state["time"] - INSPECT_DWELL_S - 1e-5
    ]
    if not window or state["time"] - window[0]["time"] < INSPECT_DWELL_S - 1e-3:
        return False

    def sees_paper(camera, sample):
        mount = sample["bodies"].get(camera["mount_body"])
        if mount is None:
            return False
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat(mount["quaternion"]).as_matrix()
        matrix[:3, 3] = mount["position"]
        matrix = matrix @ np.asarray(camera["mount_transform"])
        paper = np.asarray(sample["bodies"]["paper_list"]["position"])
        delta = paper - matrix[:3, 3]
        local = matrix[:3, :3].T @ delta
        if np.linalg.norm(delta) > INSPECT_DISTANCE_M or local[2] <= 0 or delta[2] >= 0:
            return False
        intr = camera["intrinsics"]
        u = intr["fx"] * local[0] / local[2] + intr["cx"]
        v = intr["fy"] * local[1] / local[2] + intr["cy"]
        return bool(0 <= u < camera["width"] and 0 <= v < camera["height"])

    return any(
        all(sees_paper(camera, sample) for sample in window)
        for camera in ev.scene.cameras
        if camera.get("mount_body")
    )


TASK = config.definition(
    CONFIG,
    build=build,
    finalize_scene=finalize_scene,
    predicates={
        "sku_contained": sku_contained,
        "contained": contained,
        "all_placed": order_complete,
        "no_extras": no_extras,
        "list_inspected": list_inspected,
    },
    metrics={"pick_error": pick_error},
)
