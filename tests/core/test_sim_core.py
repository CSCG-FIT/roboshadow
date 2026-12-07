"""Simulation core without the simulator: tasks, validation, scoring, contacts."""

import copy
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam import task_catalog
from sim_exam.core.contacts import ContactIncidents, held_by
from sim_exam.core.observation import (
    contact_wrenches,
    policy_observation,
    proprioception,
)
from sim_exam.core.reward import RewardEvaluator, time_factor, tolerance_kernel
from sim_exam.core.scene import Scene
from sim_exam.core.state import initial_state
from sim_exam.tasks import generate_scene as fresh_scene
from sim_exam.tasks import level_config, registry, validate_scene
from tests.scene_cache import generate_scene


def state_at(scene, time, cube=None, *, held=False, contacts=()):
    state = copy.deepcopy(initial_state(scene))
    state["time"] = time
    if cube is not None:
        state["bodies"]["cube"]["position"] = list(cube)
    if held:
        state["grippers"] = {
            "left": {
                "closed": True,
                "finger_bodies": ["left/link7", "left/link8"],
                "position": state["bodies"]["cube"]["position"],
                "linear_velocity": [0, 0, 0],
            }
        }
        state["contacts"] = [
            {"a": "cube", "b": f"left/link{i}", "force": [1, 0, 0, 0, 0, 0]}
            for i in (7, 8)
        ]
    state["contacts"] = state.get("contacts", []) + list(contacts)
    return state


def target_position(scene):
    return scene.goal["targets"][0]["position"]


# -- tasks ---------------------------------------------------------------------


def test_catalog_lists_three_levels_per_task():
    catalog = {task["id"]: task for task in task_catalog()}
    assert [level["level"] for level in catalog["example"]["levels"]] == [1, 2, 3]
    assert catalog["example"]["benchmark"] is False


def test_levels_tighten_the_tolerance():
    tolerances = [
        level_config("example", n)["tolerance"]["position_m"] for n in (1, 2, 3)
    ]
    assert tolerances == sorted(tolerances, reverse=True)
    with pytest.raises(ValueError):
        level_config("example", 4)


def test_scene_generation_is_deterministic_and_variants_share_the_initial_scene():
    a, b = fresh_scene("example", 1, 7), fresh_scene("example", 1, 7)
    assert a.to_dict() == b.to_dict()
    red = fresh_scene("example", 1, 7, variant=0)
    blue = fresh_scene("example", 1, 7, variant=1)
    assert red.scene_hash == blue.scene_hash and red.goal != blue.goal
    assert fresh_scene("example", 1, 8).scene_hash != a.scene_hash


def test_unknown_task_and_variant_are_rejected():
    with pytest.raises(ValueError):
        generate_scene("missing")
    with pytest.raises(ValueError):
        generate_scene("example", variant=5)


def test_validation_rejects_shortcuts():
    for mutate in [
        lambda s: s.goals.pop(),
        lambda s: s.goal["checkpoints"][0].update(weight=0.5),
        lambda s: s.goal["checkpoints"][0].update(requires=["placed"]),
        lambda s: s.goals[1].update(copy.deepcopy(s.goals[0])),
        lambda s: s.goal["views"][0].update(
            camera_to_world=s.cameras[0]["camera_to_world"]
        ),
        lambda s: s.assets["cube"].update(pool="train"),
    ]:
        scene = generate_scene("example", variant=0)
        mutate(scene)
        with pytest.raises(ValueError):
            validate_scene(scene)


# validate_scene already runs on every generated scene (goal count, distinct
# goals, checkpoint weights, asset pools) and the snapshots pin seed 0; these
# two contracts are what it cannot see: only printed goal cues (``goal_card``
# bodies) may follow the variant, and no variant is met by the initial scene.
# D2's quality reads the carrier's measured drive, which exists only once
# physics runs.
@pytest.mark.parametrize("task", sorted(registry()))
def test_goal_variants_share_the_bodies_and_start_unmet(task):
    for level in registry()[task].levels:
        scenes = [generate_scene(task, level, 0, variant=0)]
        scenes += [
            generate_scene(task, level, 0, variant=variant)
            for variant in range(1, len(scenes[0].goals))
        ]
        physical = [
            [b for b in scene.bodies if "goal_card" not in b["tags"]]
            for scene in scenes
        ]
        assert all(bodies == physical[0] for bodies in physical), f"L{level}"
        assert all(scene.robots == scenes[0].robots for scene in scenes)
        if task == "D2":
            continue
        for scene in scenes:
            state = initial_state(scene)
            state.update(
                physics_frame=0, mechanisms={}, contact_incidents=[], drop_events=[]
            )
            assert not RewardEvaluator(scene).observe(state)["SR"], f"L{level}"


# -- reward --------------------------------------------------------------------


def test_tolerance_kernel():
    assert tolerance_kernel(0.003, 0.003) == 1
    assert tolerance_kernel(0.0045, 0.003) == pytest.approx(0.5)
    assert tolerance_kernel(0.01, 0.003) == 0


def test_report_keeps_initial_scene_identity_while_scene_hash_remains_dynamic():
    scene = generate_scene("example", 1, 0)
    initial_hash = scene.scene_hash
    evaluator = RewardEvaluator(scene)
    assert evaluator.report()["scene_hash"] == initial_hash

    scene.bodies[0]["position"][0] += 0.01
    changed_hash = scene.scene_hash
    assert changed_hash != initial_hash
    assert evaluator.report()["scene_hash"] == initial_hash
    assert RewardEvaluator(scene).report()["scene_hash"] == changed_hash

    # The evaluator's public Scene also retains the ordinary dynamic hash
    # semantics; editing a definition does not relabel this episode's origin.
    evaluator.scene.bodies[0]["position"][0] += 0.02
    assert evaluator.scene.scene_hash != initial_hash
    assert evaluator.report()["scene_hash"] == initial_hash


def test_placing_after_grasping_succeeds_with_full_score():
    scene = generate_scene("example", 1, 0, variant=0)
    evaluator = RewardEvaluator(scene)
    evaluator.observe(state_at(scene, 0.0))
    report = evaluator.observe(state_at(scene, 1.0, held=True))
    assert report["P"] == pytest.approx(0.3) and not report["finished"]
    report = evaluator.observe(state_at(scene, 2.0, target_position(scene)))
    assert report["SR"] == 1 and report["termination_reason"] == "success"
    assert report["Q"] == 1 and report["penalty"] == 0 and report["Score"] == 100


def test_time_factor_is_one_to_the_standard_time_and_0_6_at_the_limit():
    assert time_factor(48, 48, 60) == 1
    assert time_factor(54, 48, 60) == pytest.approx(0.8)
    assert time_factor(51, 48, 60) == pytest.approx(0.6 + 0.2 * (1 + 0.5**0.5))
    assert time_factor(60, 48, 60) == pytest.approx(0.6)
    assert time_factor(59, None, 60) == 1


def test_a_checkpoint_after_the_standard_time_loses_score():
    scene = generate_scene("example", 1, 0, variant=0)
    assert scene.config["limits"]["timeout_s"] == 60
    evaluator = RewardEvaluator(scene)
    assert evaluator.standard_s == 48
    evaluator.observe(state_at(scene, 0.0, held=True))
    report = evaluator.observe(state_at(scene, 54.0, target_position(scene)))
    assert report["SR"] == 1 and report["P"] == 1
    # grasp 0.3 in time, placed 0.7 halfway through the late part.
    assert report["Score"] == pytest.approx(100 * (0.3 + 0.7 * 0.8))
    assert report["penalty"] == pytest.approx(100 - report["Score"])


def test_a_late_terminal_checkpoint_keeps_its_own_time():
    # A terminal action after an early ordinary one must not borrow its time.
    scene = generate_scene("example", 1, 0, variant=0)
    placed = next(c for c in scene.goal["checkpoints"] if c["id"] == "placed")
    placed["terminal_only"] = True
    evaluator = RewardEvaluator(scene)
    evaluator.observe(state_at(scene, 0.0, held=True))
    report = evaluator.observe(state_at(scene, 54.0, target_position(scene)))
    assert report["SR"] == 1
    assert report["Score"] == pytest.approx(100 * (0.3 + 0.7 * 0.8))


@pytest.mark.parametrize(
    ("task", "level", "late"),
    [("P1", 1, None), ("M2", 1, 18), ("M2", 3, 27), ("M1", 3, 18), ("M1", 1, None)],
)
def test_the_late_part_is_a_fifth_of_the_robots_own_budget(task, level, late):
    scene = generate_scene(task, level, 1000)
    timeout = scene.config["limits"]["timeout_s"]
    expected = timeout * 0.8 if late is None else timeout - late
    assert RewardEvaluator(scene).standard_s == pytest.approx(expected)


def test_d3_scores_time_in_its_quality_and_has_no_time_factor():
    assert RewardEvaluator(generate_scene("D3", 1, 1000)).standard_s is None


def test_placement_without_grasp_is_not_progress():
    scene = generate_scene("example", 1, 0, variant=0)
    evaluator = RewardEvaluator(scene)
    report = evaluator.observe(state_at(scene, 0.0, target_position(scene)))
    assert report["P"] == 0 and report["SR"] == 0


def test_progress_is_kept_when_the_final_step_fails():
    scene = generate_scene("example", 1, 0, variant=0)
    evaluator = RewardEvaluator(scene)
    evaluator.observe(state_at(scene, 0.0, held=True))
    report = evaluator.observe(state_at(scene, 60.0))
    assert report["termination_reason"] == "timeout"
    assert (
        report["P"] == pytest.approx(0.3)
        and report["SR"] == 0
        and report["penalty"] == 0
    )


def test_protective_stop_ends_the_episode():
    scene = generate_scene("example", 1, 0, variant=0)
    evaluator = RewardEvaluator(scene)
    evaluator.observe(state_at(scene, 0.0, held=True))
    impact = {"a": "left/link3", "b": "table", "force": [80, 0, 0, 0, 0, 0]}
    report = evaluator.observe(state_at(scene, 0.1, contacts=[impact]))
    assert report["termination_reason"] == "protective_stop" and report["SR"] == 0
    assert report["counts"]["protective_stop"] == 1


def test_drops_and_retries_are_counted_and_the_retry_budget_fails_a_checkpoint():
    scene = generate_scene("example", 1, 0, variant=0)
    evaluator = RewardEvaluator(scene)
    for _ in range(scene.config["limits"]["max_retry"]):
        evaluator.retry("placed")
    report = evaluator.observe(state_at(scene, 0.0, [0.3, 0, -0.2]))
    assert report["counts"] == {
        "contact": 0,
        "protective_stop": 0,
        "press": 0,
        "drop": 1,
        "retry": 4,
    }
    assert report["penalty"] == 0 and report["Score"] == 0
    assert "placed" in evaluator.failed


def test_samples_closer_than_the_policy_period_are_ignored():
    scene = generate_scene("example", 1, 0, variant=0)
    evaluator = RewardEvaluator(scene)
    evaluator.observe(state_at(scene, 0.0))
    assert evaluator.observe(state_at(scene, 0.05, held=True))["P"] == 0
    evaluator.observe(state_at(scene, 0.2))
    with pytest.raises(ValueError):
        evaluator.observe(state_at(scene, 0.1))


@pytest.mark.parametrize("hz", [10, 25])
def test_released_stability_spans_its_duration_at_any_action_rate(hz):
    # The evaluator keeps a sample every 0.1 s or more: every 0.12 s for a
    # policy acting at 25 Hz, none of them exactly one duration back.
    scene = generate_scene("example", 1, 0, variant=0)
    shifted = np.add(initial_state(scene)["bodies"]["cube"]["position"], [0.01, 0, 0])
    for moved_at in [None, 0.6]:
        evaluator = RewardEvaluator(scene)
        for step in range(round(1.5 * hz) + 1):
            time = step / hz
            moved = moved_at is not None and time >= moved_at
            state = state_at(scene, time, shifted if moved else None)
            evaluator.observe(state)
            stable = evaluator.stable(["cube"], 1.0, state, released=True)
            # Never before a full duration of samples; still while moving.
            assert not stable or (time >= 1.0 and moved_at is None)
        assert stable == (moved_at is None)


# -- contacts and observations ------------------------------------------------------


def test_contact_incidents_distinguish_protective_stops_from_rubbing():
    incidents = ContactIncidents(force_limit=50, duration_limit=0.5)
    rub = {"a": "left/link4", "b": "shelf", "force": [5, 0, 0, 0, 0, 0]}
    finger = {"a": "left/link7", "b": "shelf", "force": [5, 0, 0, 0, 0, 0]}
    for step in range(8):
        incidents.observe(step * 0.1, [rub, finger])
    incidents.observe(0.8, [{**rub, "b": "table", "force": [60, 0, 0, 0, 0, 0]}])
    kinds = [event["kind"] for event in incidents.events]
    assert kinds == ["contact", "protective_stop"]


def test_a_contact_that_drops_out_for_single_substeps_is_counted_once():
    incidents = ContactIncidents(force_limit=50, duration_limit=0.5)
    rub = {"a": "left/base_link", "b": "seat", "force": [1, 0, 0, 0, 0, 0]}
    for step in range(3000):
        # The resting seat loses contact for one 1 ms substep every 200 ms.
        incidents.observe(step * 0.001, [] if step % 200 == 199 else [rub])
    assert [event["kind"] for event in incidents.events] == ["contact"]
    # Apart for longer than the gap, then rubbing again: a new contact.
    for step in range(3000, 3200):
        incidents.observe(step * 0.001, [])
    for step in range(3200, 3800):
        incidents.observe(step * 0.001, [rub])
    assert [event["kind"] for event in incidents.events] == ["contact", "contact"]


def test_protective_stop_requires_a_sustained_overload():
    incidents = ContactIncidents(force_limit=50, sustain=0.005)
    spike = {"a": "left/link5", "b": "shelf", "force": [60, 0, 0, 0, 0, 0]}
    calm = {**spike, "force": [5, 0, 0, 0, 0, 0]}
    incidents.observe(0.0, [calm])
    # One 1 ms solver spike, then back to a light touch.
    incidents.observe(0.001, [spike])
    incidents.observe(0.002, [calm])
    assert incidents.events == []
    for step in range(3, 9):
        incidents.observe(step * 0.001, [spike])
    assert [event["kind"] for event in incidents.events] == ["protective_stop"]


@pytest.mark.parametrize(
    "pair, kind",
    [
        (("left/link7", "cup"), "press"),
        (("left/link8", "table"), "press"),
        (("right/link6", "shelf"), "press"),
        (("left/link7", "deformable_material"), "press"),
        (("right/link7", "right/link8"), "press"),
        (("left/link6", "right/link8"), "press"),
        (("left/link3", "table"), "protective_stop"),
        (("right/base_link", "column"), "protective_stop"),
        (("left/link6", "right/link5"), "protective_stop"),
        (("left/link2", "left/link5"), "protective_stop"),
    ],
)
def test_overload_stops_only_arm_body_collisions(pair, kind):
    # An arm-body link (base_link-link5) pressing on anything stops at once;
    # the hand (link6-link8) pressing on anything else is a press.
    incidents = ContactIncidents(force_limit=50, sustain=0.005, hold_limit=1.0)
    load = {"a": pair[0], "b": pair[1], "force": [80, 0, 0, 0, 0, 0]}
    for step in range(10):
        incidents.observe(step * 0.001, [load])
    assert [event["kind"] for event in incidents.events] == [kind]
    if kind == "protective_stop":
        assert incidents.events[0]["cause"] == "collision"


def test_hand_presses_are_counted_but_neither_scored_nor_stopping():
    scene = generate_scene("example", 1, 0, variant=0)
    evaluator = RewardEvaluator(scene)
    evaluator.observe(state_at(scene, 0.0, held=True))
    press = {"a": "left/link7", "b": "table", "force": [80, 0, 0, 0, 0, 0]}
    report = evaluator.observe(state_at(scene, 0.1, contacts=[press]))
    assert not report["finished"]
    assert report["counts"]["press"] == 1 and report["penalty"] == 0


def test_a_hand_press_is_one_event_per_overload_interval():
    incidents = ContactIncidents(force_limit=50, sustain=0.005, hold_limit=1.0)
    press = {"a": "right/link7", "b": "shelf", "force": [80, 0, 0, 0, 0, 0]}
    light = {**press, "force": [10, 0, 0, 0, 0, 0]}
    peak = {**press, "force": [300, 0, 0, 0, 0, 0]}
    steps = [press] * 200 + [light] * 50 + [peak] * 10 + [press] * 100
    for step, contact in enumerate(steps):
        incidents.observe(step * 0.001, [contact])
    # A 50 ms dip below the limit does not start a second press.
    (event,) = incidents.events
    assert event["kind"] == "press" and event["peak_force"] == pytest.approx(300)
    assert event["duration"] == pytest.approx(0.359, abs=0.002)
    # After a pause longer than the press gap, the next overload is a new press.
    for step in range(len(steps), len(steps) + 150):
        incidents.observe(step * 0.001, [light])
    for step in range(len(steps) + 150, len(steps) + 200):
        incidents.observe(step * 0.001, [press])
    assert [e["kind"] for e in incidents.events] == ["press", "press"]


def test_a_hand_press_held_past_the_hold_limit_is_an_overload_stop():
    incidents = ContactIncidents(force_limit=50, sustain=0.005, hold_limit=0.5)
    press = {"a": "left/link7", "b": "table", "force": [90, 0, 0, 0, 0, 0]}
    for step in range(499):
        incidents.observe(step * 0.001, [press])
    assert [e["kind"] for e in incidents.events] == ["press"]
    for step in range(499, 700):
        incidents.observe(step * 0.001, [press])
    stop = incidents.events[1]
    assert (stop["kind"], stop["cause"]) == ("protective_stop", "overload")
    assert stop["time"] == pytest.approx(0.5, abs=0.002)
    assert len(incidents.events) == 2


def test_held_requires_both_fingers_and_matching_velocity():
    scene = generate_scene("example")
    state = state_at(scene, 0.0, held=True)
    assert held_by("cube", state) == "left"
    state["contacts"].pop()
    assert held_by("cube", state) is None


def test_proprioception_and_wrench():
    state = {"bodies": {}, "grippers": {}, "contacts": []}
    for index, side in enumerate(["left", "right"]):
        state["bodies"][f"{side}/link6"] = {
            "quaternion": Rotation.from_euler("xyz", [0.1, 0.2, 0.3]).as_quat().tolist()
        }
        state["grippers"][side] = {
            "position": [index, 2, 3],
            "opening": 0.025,
            "finger_bodies": [f"{side}/link7", f"{side}/link8"],
        }
    np.testing.assert_allclose(
        proprioception(state),
        [0, 2, 3, 0.1, 0.2, 0.3, 0.025, 1, 2, 3, 0.1, 0.2, 0.3, 0.025],
    )
    state["grippers"]["left"]["position"] = [0, 0, 0]
    state["bodies"]["object"] = {"center_of_mass_position": [1, 0, 0]}
    state["contacts"] = [
        {"a": "object", "b": "left/link7", "force": [0, 2, 0, 0, 0, 3]}
    ]
    np.testing.assert_allclose(contact_wrenches(state)[0], [0, -2, 0, 0, 0, -5])


def test_policy_observation_carries_no_goal_images():
    scene = generate_scene("example")
    frames = {
        role: {"rgb": np.zeros((720, 1280, 3), np.uint8), "depth": np.ones((720, 1280))}
        for role in ["top", "left", "right"]
    }
    arm, joints = np.zeros(14), np.arange(12) / 10
    result = policy_observation(scene, frames, 0, arm, joints)
    # Goal pictures reach the policy only through cards printed in the scene.
    assert set(result) == {
        "cameras",
        "instruction",
        "joint_positions",
        "proprioception",
        "time_s",
    }
    assert result["instruction"] == scene.goal["instruction"]
    assert "depth" not in result["cameras"]["left"]
    np.testing.assert_allclose(result["joint_positions"], joints)
    assert result["joint_positions"].dtype == np.float32
    with pytest.raises(ValueError, match="12 finite arm joint angles"):
        policy_observation(scene, frames, 0, arm, joints[:6])


def test_init_writes_scene_and_references(tmp_path, monkeypatch, capsys):
    from sim_exam import scene_cli

    monkeypatch.setattr(
        "sys.argv",
        [
            "sim_exam",
            "init",
            "example",
            "--level",
            "2",
            "--seed",
            "1",
            "--output",
            str(tmp_path),
            "--references",
        ],
    )
    scene_cli.main()
    printed = json.loads(capsys.readouterr().out)
    scene = Scene.from_dict(json.loads((tmp_path / "scene.json").read_text()))
    assert scene.scene_hash == printed["scene_hash"]
    assert printed["references"]
    for name in printed["references"]:
        assert (tmp_path / "references" / name).stat().st_size > 0
    assert RewardEvaluator(scene).observe(initial_state(scene))["P"] == 0
