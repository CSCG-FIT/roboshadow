"""Randomized sorting exercises must stay solvable and score semantic outcomes."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from sim_exam.core.scene import Scene
from sim_exam.core.state import initial_state
from sim_exam.tasks import generate_scene
from sim_exam.tasks.m1.vessels import pool
from sim_exam.tasks.s4 import basket_counts, no_extras, order_complete, pick_error


@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("split", ["train", "test"])
def test_orders_cover_inventory_and_have_no_contradictory_menu(level, split):
    orders, stocks = set(), set()
    for seed in range(32):
        for variant in (0, 1):
            scene = generate_scene("S4", level, seed, split=split, variant=variant)
            stock = Counter(a["sku"] for a in scene.assets.values() if "sku" in a)
            wanted = Counter(scene.goal["shopping_list"])
            assert not (wanted - stock)
            assert sum(wanted.values()) == {1: 2, 2: 5, 3: 4}[level]
            assert not (set(scene.goal["excluded"]) & set(wanted))
            assert not (set(scene.goal["out_of_stock"]) & set(stock))
            if level == 3:
                assert (
                    len(scene.goal["excluded"]) == len(scene.goal["out_of_stock"]) == 1
                )
                assert set(scene.goal["excluded"]) <= set(stock)
                assert {"product_0", "product_1", "product_8"} <= {
                    t["body"] for t in scene.goal["targets"]
                }
            orders.add(tuple(sorted(wanted.items())))
            stocks.add(tuple(scene.config["randomization"]["inventory"]))
    assert len(orders) >= 12
    assert len(stocks) >= 24


def test_identical_skus_are_interchangeable_but_extra_quantity_fails():
    for seed in range(32):
        scene = generate_scene("S4", 3, seed, variant=0)
        wanted = {t["body"] for t in scene.goal["targets"]}
        sources = {b["id"]: b for b in scene.bodies}
        pair = next(
            (
                (t, b)
                for t in scene.goal["targets"]
                for b in scene.bodies
                if "item" in b["tags"]
                and b["id"] not in wanted
                and scene.assets[b["asset_id"]]["sku"]
                == scene.assets[t["asset_id"]]["sku"]
            ),
            None,
        )
        if pair:
            break
    else:
        pytest.fail("No interchangeable ordered SKU in 32 scenes")
    state = initial_state(scene)
    ev = SimpleNamespace(
        scene=scene, goal=scene.goal, stable=lambda *args, **kwargs: True
    )
    for t in scene.goal["targets"]:
        state["bodies"][t["body"]]["position"] = list(t["position"])
    target, replacement = pair
    state["bodies"][target["body"]]["position"] = list(
        sources[target["body"]]["position"]
    )
    state["bodies"][replacement["id"]]["position"] = list(target["position"])
    assert order_complete(ev, state)
    assert pick_error(ev, state)[0] == 1
    state["bodies"][target["body"]]["position"] = list(target["position"])
    assert not no_extras(ev, state) and not order_complete(ev, state)
    assert sum(basket_counts(ev, state).values()) == 5
    assert pick_error(ev, state)[0] < 1


@pytest.mark.parametrize("split", ["train", "test"])
def test_defect_pool_has_eight_shapes_per_class_and_twelve_good_items(split):
    records = pool(split)
    counts = Counter((r["kind"], r["defect"]) for r in records)
    assert sum(n for (_, defect), n in counts.items() if defect == "none") == 12
    assert len([k for k in counts if k[1] != "none"]) == 8
    assert all(n >= 8 for (_, defect), n in counts.items() if defect != "none")
    assert len({r["sha256"] for r in records}) == len(records)
    other = pool("train" if split == "test" else "test")
    assert not ({r["sha256"] for r in records} & {r["sha256"] for r in other})


@pytest.mark.parametrize("split", ["train", "test"])
def test_every_defect_keeps_the_existing_size_floor_and_file_digest(split):
    import hashlib

    from sim_exam.paths import asset_path
    from sim_exam.tasks.m1.vessels import POOL, vessel_asset

    for record in pool(split):
        path = asset_path(f"{POOL}/{record['file']}")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
        measured = record["measured"]
        if record["defect"] == "chip":
            assert measured["chord_mm"] >= 25
        elif record["defect"] == "crack":
            assert measured["main_length_mm"] >= 40
            assert measured["min_width_mm"] >= 2
            assert measured["through_rim_to_inside"]
        elif record["defect"] == "stain":
            assert measured["minor_extent_mm"] >= 15
        asset = vessel_asset(record, hidden=False)
        assert (
            asset["grasp_from_top_m"] >= record.get("chip_depth_below_rim_m", 0) + 0.004
        )


@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("split", ["train", "test"])
def test_cabinet_examples_determine_every_destination(level, split):
    mappings = set()
    for seed in range(32):
        for variant in (0, 1):
            scene = generate_scene("S3", level, seed, split=split, variant=variant)
            rule = scene.goal["rule"]
            field = {
                "category": "category",
                "color": "color_name",
                "material": "material_name",
            }[rule]
            bodies = {b["id"]: b for b in scene.bodies}
            for target in scene.goal["targets"]:
                row, col = map(int, target["region"].split("_")[1:])
                example = scene.assets[bodies[f"example_{row * 2 + col}_0"]["asset_id"]]
                item = scene.assets[target["asset_id"]]
                assert example[field] == item[field]
                assert "surface_material" in item or "projection" in item.get(
                    "texture", {}
                )
            if level == 2:
                example_values = {
                    scene.assets[b["asset_id"]][field]
                    for b in scene.bodies
                    if b["id"].startswith("example_")
                }
                for name in ("item_5", "item_6"):
                    assert (
                        scene.assets[bodies[name]["asset_id"]][field]
                        not in example_values
                    )
            mappings.add(tuple(t["region"] for t in scene.goal["targets"]))
    assert len(mappings) >= 12


@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("split", ["train", "test"])
def test_inspection_seeds_cover_counts_and_preserve_recorded_scenes(level, split):
    counts, layouts = set(), set()
    for seed in range(32):
        # M1 has one goal (goal_mode: scene_objective).
        scene = generate_scene("M1", level, seed, split=split, variant=0)
        restored = Scene.from_dict(scene.to_dict())
        assert restored.scene_hash == scene.scene_hash
        bodies = [b for b in scene.bodies if "item" in b.get("tags", ())]
        defects = [scene.assets[b["asset_id"]]["defect"] for b in bodies]
        count = sum(d != "none" for d in defects)
        low, high = {1: (1, 2), 2: (1, 3), 3: (0, 4)}[level]
        assert low <= count <= high
        if level == 2:
            assert set(defects) & {"stain", "crack"}
        assert len({b["asset_id"] for b in bodies}) == 4
        xy = np.array([b["position"][:2] for b in bodies])
        assert (
            min(np.linalg.norm(a - b) for i, a in enumerate(xy) for b in xy[i + 1 :])
            > 0.075
        )
        counts.add(count)
        layouts.add(tuple((b["asset_id"], tuple(b["quaternion"])) for b in bodies))
    assert counts == set(range(low, high + 1))
    assert len(layouts) == 32
