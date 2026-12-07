"""S3, S4 and M1 scene contracts and fail-closed scoring checks."""

import copy
import importlib
from types import SimpleNamespace

import numpy as np
import pytest

from sim_exam import tasks
from sim_exam.tasks.s3.geometry import contained


@pytest.fixture(autouse=True)
def register_tasks(monkeypatch):
    monkeypatch.setattr(tasks, "_REGISTRY", {})
    for name in ["s3", "s4", "m1"]:
        task = importlib.import_module("sim_exam.tasks." + name).TASK
        tasks.registry()[task.id] = task


def test_shelf_bounding_box_and_release_are_required():
    scene = tasks.generate_scene("S3", 1, variant=0)
    t = scene.goal["targets"][0]
    state = {
        "bodies": {
            t["body"]: {
                "asset_id": t["asset_id"],
                "position": t["position"],
                "quaternion": [0, 0, 0, 1],
            }
        }
    }
    ev = SimpleNamespace(scene=scene, stable=lambda *args, **kwargs: True)
    assert contained(ev, state, t["body"], t["region"])
    state["bodies"][t["body"]]["position"] = [0.385, *t["position"][1:]]
    assert not contained(ev, state, t["body"], t["region"])
    state["bodies"][t["body"]]["position"] = t["position"]
    ev.stable = lambda *args, **kwargs: False
    assert not contained(ev, state, t["body"], t["region"])


def test_doors_have_real_hinges_and_open_handles():
    scene = tasks.generate_scene("S3", 3)
    doors = [b for b in scene.bodies if "door" in b["tags"]]
    assert len(doors) == 2
    for b in doors:
        assert b["joint"]["type"] == "revolute"
        assert b["joint"]["upper"] == pytest.approx(np.deg2rad(110))
        assert not b["kinematic"] and not b["static"]
        parts = scene.assets[b["asset_id"]]["collision"]
        assert len(parts) == 4
        door_front = parts[0].get("position", [0, 0, 0])[0] - parts[0]["size"][0] / 2
        handle_back = parts[-1]["position"][0] + parts[-1]["size"][0] / 2
        assert door_front - handle_back == pytest.approx(0.035)
        assert parts[2]["position"][2] - parts[1]["position"][2] - parts[1]["size"][
            0
        ] == pytest.approx(0.060)


def test_inspection_f1_penalizes_false_positives():
    from sim_exam.tasks.m1 import defect_f1

    scene = tasks.generate_scene("M1", 1, variant=0)
    state = {"bodies": {b["id"]: copy.deepcopy(b) for b in scene.bodies}}
    ev = SimpleNamespace(scene=scene, goal=scene.goal)
    assert defect_f1(ev, state) == 0
    for t in scene.goal["targets"]:
        if t["region"] == "reject":
            state["bodies"][t["body"]]["position"] = t["position"]
    assert defect_f1(ev, state) == 1
    rejected = [t for t in scene.goal["targets"] if t["region"] == "reject"]
    good = next(t for t in scene.goal["targets"] if t["region"] == "accepted")
    # One acceptable item wrongly rejected: F1 = 2 tp / (true + predicted).
    from sim_exam.tasks.m1 import tray_slots

    free = tray_slots("reject")[len(rejected)]
    state["bodies"][good["body"]]["position"] = [*free, good["position"][2]]
    expected = 2 * len(rejected) / (2 * len(rejected) + 1)
    assert defect_f1(ev, state) == pytest.approx(expected)


def test_only_the_conveyor_level_has_the_discharge_slot():
    from scipy.spatial.transform import Rotation

    from sim_exam.core.drops import DROP_HEIGHT_M

    def inside_table(scene, point):
        table = next(b for b in scene.bodies if b["id"] == "table")
        local = (
            Rotation.from_quat(table["quaternion"])
            .inv()
            .apply(np.subtract(point, table["position"]))
        )
        return any(
            np.all(
                np.abs(local - part.get("position", [0, 0, 0]))
                < np.divide(part["size"], 2)
            )
            for part in scene.assets[table["asset_id"]]["collision"]
        )

    for level in (1, 2):
        scene = tasks.generate_scene("M1", level, 0)
        assert len(scene.assets["table"]["collision"]) == 1
        assert "catch_bin" not in scene.regions
    scene = tasks.generate_scene("M1", 3, 0)
    region = scene.regions["catch_bin"]
    (x0, y0, _), (hx, hy, _) = region["center"], region["half_size"]
    z = next(b for b in scene.bodies if b["id"] == "table")["position"][2]
    # Open over the whole bin, solid around it.
    for fx in (-0.95, 0, 0.95):
        for fy in (-0.95, 0, 0.95):
            assert not inside_table(scene, [x0 + fx * hx, y0 + fy * hy, z])
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        point = [x0 + dx * (hx + 0.003), y0 + dy * (hy + 0.003), z]
        assert inside_table(scene, point)
    # The bin reaches below the drop height, where pieces are caught, not dropped.
    assert region["drop_exempt"]
    assert region["floor_z"] < DROP_HEIGHT_M
    assert scene.assets["table"]["visual"][0]["path"].startswith("tasks/d3/")


def test_conveyor_good_items_must_be_stably_in_the_green_tray():
    from sim_exam.core.reward import RewardEvaluator
    from sim_exam.core.state import initial_state
    from sim_exam.tasks.m1 import inspection_complete, sorted_item

    scene = next(
        s
        for s in (tasks.generate_scene("M1", 3, seed, variant=0) for seed in range(32))
        if 0 < sum(t["region"] == "reject" for t in s.goal["targets"]) < 4
    )
    state = initial_state(scene)
    ev = RewardEvaluator(scene)
    good = next(t for t in scene.goal["targets"] if t["region"] == "accepted")
    bad = next(t for t in scene.goal["targets"] if t["region"] == "reject")
    for target in scene.goal["targets"]:
        state["bodies"][target["body"]]["position"] = target["position"]
    # Falling off the belt never earns the acceptable item's checkpoint.
    state["bodies"][good["body"]]["position"] = [-2, 0, -1]
    for time in np.arange(0, 1.5, 0.1):
        state["time"] = float(time)
        ev.observe(copy.deepcopy(state))
    assert not sorted_item(ev, state, good["body"], "accepted")
    assert not inspection_complete(ev, state)
    assert ev.report()["SR"] == 0
    # The wrong tray is also insufficient.
    state["bodies"][good["body"]]["position"] = bad["position"]
    assert not sorted_item(ev, state, good["body"], "accepted")
    state["bodies"][good["body"]]["position"] = good["position"]
    assert not sorted_item(ev, state, good["body"], "accepted")
    for time in np.arange(1.5, 3, 0.1):
        state["time"] = float(time)
        ev.observe(copy.deepcopy(state))
    assert inspection_complete(ev, state)
    assert ev.report()["SR"] == 1


def test_s4_paper_order_requires_a_rear_row_product():
    scene = tasks.generate_scene("S4", 3, 0, variant=0)
    sources = {b["id"]: b for b in scene.bodies}
    wanted = {t["body"] for t in scene.goal["targets"]}
    assert "product_8" in wanted
    assert sources["product_8"]["position"][0] > sources["product_0"]["position"][0]
    assert sources["product_8"]["position"][1] == sources["product_0"]["position"][1]
    menu = scene.assets["paper_list"]["menu_items"]
    assert {
        item["sku"]: item["quantity"] for item in menu if item["status"] == "pick"
    } == scene.goal["shopping_list"]
    assert {"product_0", "product_1"} <= wanted
    assert sum(scene.goal["shopping_list"].values()) == 4
    assert len(scene.goal["shopping_list"]) == 3


def test_paper_can_be_lifted_to_inspect_but_tabletop_contact_is_not_inspection():
    from sim_exam.tasks.s4 import list_inspected

    scene = tasks.generate_scene("S4", 3, 0, variant=0)
    paper = next(b for b in scene.bodies if b["id"] == "paper_list")
    assert not paper["static"]
    state = {
        "time": 0.0,
        "bodies": {"paper_list": copy.deepcopy(paper)},
        "grippers": {
            "left": {
                "closed": True,
                "finger_bodies": ["left/link7", "left/link8"],
                "position": paper["position"],
                "linear_velocity": [0, 0, 0],
            }
        },
        "contacts": [
            {"a": "paper_list", "b": f"left/link{i}", "force": [0, 1, 0, 0, 0, 0]}
            for i in [7, 8]
        ],
    }
    ev = SimpleNamespace(scene=scene, history=[])
    assert not list_inspected(ev, state)
    state["bodies"]["paper_list"]["position"][2] += 0.020
    assert list_inspected(ev, state)
