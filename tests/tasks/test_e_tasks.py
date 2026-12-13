"""Structural and anti-shortcut checks for the E-family tasks."""

import numpy as np
import pytest

from tests.scene_cache import generate_scene


def test_d2_only_carrier_is_driven():
    scene = generate_scene("D2", 1, 0)
    assert not next(b for b in scene.bodies if b["id"] == "toy")["kinematic"]
    assert scene.metadata["force_limit_n"] == 5
    from sim_exam.tasks.d2.mechanism import Carrier

    mech = Carrier(scene)
    assert np.linalg.norm(mech.path(1) - mech.path(0)) == pytest.approx(0.03)


def test_d3_walls_cover_and_live_ball():
    a = generate_scene("D3", 1, 0)
    b = generate_scene("D3", 3, 0)
    assert a.metadata["corridor_width_m"] > b.metadata["corridor_width_m"]
    assert b.metadata["side_exits"] == 2
    disk = next(x for x in b.bodies if x["id"] == "maze_disk")
    assert not disk["static"] and not disk["kinematic"]
    assert len(b.assets[disk["asset_id"]]["collision"]) > 30


def test_d3_exit_uses_swept_aperture_crossing_not_late_endpoint_proximity():
    from types import SimpleNamespace

    from sim_exam.tasks.d3 import section

    scene = generate_scene("D3", 1, 0)
    route = np.array(scene.metadata["route_xy"])
    outward = route[-1] / np.linalg.norm(route[-1])
    tangent = np.array([-outward[1], outward[0]])

    def state(time, radius, lateral, height):
        return {
            "time": time,
            "bodies": {
                "maze_disk": {"position": [0, 0, 0], "quaternion": [0, 0, 0, 1]},
                "ball": {"position": [*(radius * outward + lateral * tangent), height]},
            },
        }

    previous = state(1.0, 0.129, 0.008, 0.003)
    after = state(1.1, 0.16, 0.008, -0.07)
    ev = SimpleNamespace(scene=scene, history=[previous, after])
    assert section(ev, after, 4)
    wrong_exit = state(1.1, 0.16, 0.07, -0.07)
    ev.history = [state(1.0, 0.129, 0.07, 0.003), wrong_exit]
    assert not section(ev, wrong_exit, 4)
    still_above = state(1.1, 0.14, 0, 0.006)
    ev.history = [previous, still_above]
    assert not section(ev, still_above, 4)


def test_d3_disk_drop_ends_episode_but_ball_exit_contact_does_not():
    from sim_exam.core.reward import RewardEvaluator
    from sim_exam.core.state import initial_state

    scene = generate_scene("D3", 1, 0)
    ev = RewardEvaluator(scene)
    state = initial_state(scene)
    ev.observe(state)
    ev.first_achieved["lifted"] = 0.1
    state["time"] = 0.2
    state["contacts"] = [{"a": "ball", "b": "table", "force": [0, 0, 1, 0, 0, 0]}]
    assert not ev.observe(state)["finished"]
    state["time"] = 0.3
    state["contacts"][0]["a"] = "maze_disk"
    report = ev.observe(state)
    assert report["termination_reason"] == "maze_dropped"
    assert report["P"] == pytest.approx(0.1) and report["SR"] == 0


@pytest.mark.parametrize("level", [1, 2, 3])
def test_d4_food_out_of_any_bowl_ends_episode(level):
    from sim_exam.core.reward import RewardEvaluator
    from sim_exam.core.state import initial_state

    scene = generate_scene("D4", level, 0)
    ordered = {
        *scene.goal["pickup_indices"],
        *scene.goal.get("replacement_indices", []),
    }
    # A dish nobody ordered: spilling it fails the task like an ordered one.
    other = next(i for i in range(8) if i not in ordered)
    ev = RewardEvaluator(scene)
    state = initial_state(scene)
    assert not ev.observe(state)["finished"]
    state["time"] = 0.1
    food = state["bodies"][f"food_{other}"]
    food["position"] = (np.asarray(food["position"]) + [0.05, 0, -0.01]).tolist()
    report = ev.observe(state)
    assert report["termination_reason"] == "food_spilled" and report["SR"] == 0


def test_d4_bowls_are_not_kinematic():
    scene = generate_scene("D4", 3, 0)
    assert all(
        not b["kinematic"]
        for b in scene.bodies
        if b["id"].startswith(("bowl_", "food_"))
    )
    assert scene.metadata["order_replacement"] != scene.metadata["order_initial"]


def test_m2_shuffle_preserves_hidden_ball_identity_and_releases():
    from sim_exam.tasks.m2.mechanism import Shuffle

    for level in [1, 2, 3]:
        scene = generate_scene("M2", level, 0)
        driver = Shuffle(scene)
        # Cups set the chance of a random first lift: 1/3, 1/5, 1/6.
        assert len(driver.initial) == [3, 5, 6][level - 1]
        assert scene.metadata["random_baseline"] == 1 / len(driver.initial)
        assert len(driver.stages) == [1, 6, 6][level - 1]
        for t in np.linspace(0, driver.end_time, 100):
            poses = driver.poses(t)
            assert np.allclose(poses[-1, :2], poses[driver.hidden, :2])
        assert np.allclose(
            driver.poses(driver.end_time)[: len(driver.initial), :2], driver.final
        )
        assert scene.config["limits"]["timeout_s"] == pytest.approx(
            driver.end_time + (135 if level == 3 else 90)
        )


@pytest.mark.parametrize("level", [1, 2])
def test_m2_goal_targets_follow_the_mirrored_bowl_and_cups(level):
    sides = set()
    for seed in range(8):
        scene = generate_scene("M2", level, seed)
        sides.add(scene.config["randomization"]["bowl_side"])
        bodies = {b["id"]: b for b in scene.bodies}
        targets = {t["body"]: t["position"] for t in scene.goal["targets"]}
        hidden = f"cup_{scene.metadata['hidden_cup']}"
        np.testing.assert_allclose(targets["ball"][:2], bodies["bowl"]["position"][:2])
        np.testing.assert_allclose(targets[hidden][:2], bodies[hidden]["position"][:2])
    assert sides == {"left", "right"}


def test_d3_ball_has_wall_clearance_at_start():
    from scipy.spatial.transform import Rotation

    for level in [1, 2, 3]:
        scene = generate_scene("D3", level, 0)
        disk = next(b for b in scene.bodies if b["id"] == "maze_disk")
        ball = next(b for b in scene.bodies if b["id"] == "ball")
        local = np.subtract(ball["position"], disk["position"])
        for part in scene.assets[disk["asset_id"]]["collision"]:
            if part["shape"] != "box":
                continue
            point = (
                Rotation.from_quat(part.get("quaternion", [0, 0, 0, 1]))
                .inv()
                .apply(local - np.array(part.get("position", [0, 0, 0])))
            )
            distance = np.linalg.norm(
                np.maximum(np.abs(point) - np.array(part["size"]) / 2, 0)
            )
            assert distance >= 0.006 - 1e-8


def test_d3_labyrinth_has_one_route_and_authored_difficulty():
    from sim_exam.tasks.d3 import geometry, layout

    expected = {1: (0, 3), 2: (0, 4), 3: (2, 4)}
    for level, (branches, legs) in expected.items():
        plan = layout(level)
        report = geometry.unique_route_report(plan)
        assert report["paths"] == 1
        assert report["blind_branches"] == branches
        assert report["route_segments"] == legs
        assert len(plan.traps) == (2 if level == 3 else 0)
        # Every opening clears the ball with margin on both sides.
        for wall in range(len(plan.walls) + 1):
            radius = plan.wall_radius[wall]
            for _, half in geometry.wall_openings(plan, wall):
                assert 2 * np.radians(half) * radius >= geometry.BALL_DIAMETER + 0.008


def test_d3_route_stays_inside_corridors_and_exits_through_rim_opening():
    from sim_exam.tasks.d3 import geometry, layout

    for level in [1, 2, 3]:
        plan = layout(level)
        route = geometry.route_xy(plan)
        radii = np.linalg.norm(route[:-1], axis=1)
        centres = np.array(plan.corridors)
        assert np.all(np.min(np.abs(radii[:, None] - centres[None, :]), axis=1) < 1e-6)
        exit_deg = np.degrees(np.arctan2(route[-1, 1], route[-1, 0])) % 360
        assert exit_deg == pytest.approx(plan.gaps[-1][1] % 360)
        assert np.linalg.norm(route[-1]) == pytest.approx(geometry.EXIT_ROUTE_RADIUS)
        # Consecutive samples are close enough for 10 Hz milestone scoring.
        assert np.max(np.linalg.norm(np.diff(route, axis=0), axis=1)) < 0.04


def test_d3_visual_is_baked_wood_and_collision_stays_analytic():
    scene = generate_scene("D3", 2, 0)
    disk = next(b for b in scene.bodies if b["id"] == "maze_disk")
    asset = scene.assets[disk["asset_id"]]
    assert asset["visual"][0]["shape"] == "mesh"
    assert asset["visual"][0]["preserve_material_groups"]
    assert asset["preserve_material"]
    shapes = {part["shape"] for part in asset["collision"]}
    assert shapes == {"box", "cylinder"}
    assert scene.metadata["unique_exit_path"]
    assert scene.metadata["generator"].startswith("published disjoint")
    assert (
        generate_scene("D3", 2, 11).scene_hash != generate_scene("D3", 2, 3).scene_hash
    )


@pytest.mark.parametrize("level", [1, 2, 3])
def test_d3_exit_marker_is_visual_only_and_rendered_with_the_tray(level):
    from sim_exam.core.assets import visual_mesh
    from sim_exam.tasks.d3 import geometry

    scene = generate_scene("D3", level, 0)
    asset = scene.assets[
        next(b for b in scene.bodies if b["id"] == "maze_disk")["asset_id"]
    ]
    marker = [part for part in asset["visual"] if part.get("overlay")]
    assert len(marker) == 1
    assert not any(part.get("overlay") for part in asset["collision"])
    plan = scene.config["randomization"]["maze"]
    exit_deg = np.radians(plan["gaps"][-1][1])
    strip = np.asarray(marker[0]["position"][:2])
    assert strip @ [np.cos(exit_deg), np.sin(exit_deg)] == pytest.approx(
        np.linalg.norm(strip)
    )
    # The strip lies on the floor top, below the ball's centre at rest.
    assert marker[0]["position"][2] + marker[0]["size"][2] / 2 < 0.001
    mesh = visual_mesh(asset)
    names = [m.name for m in mesh.visual.material.materials]
    assert names.count("exit_marker") == 1
    assert marker[0]["position"][2] < geometry.WALL_HEIGHT
