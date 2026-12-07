"""The task observes actual column/support transitions before awarding Hanoi."""

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.reward import RewardEvaluator
from sim_exam.tasks.r8.game import HanoiTracking
from tests.scene_cache import generate_scene


def observation(scene):
    return dict(
        time=0.0,
        bodies={b["id"]: deepcopy(b) for b in scene.bodies},
        grippers={},
        contacts=[],
        mechanisms={},
    )


def supports(scene, state, stacks):
    state["contacts"] = []
    for peg, stack in stacks.items():
        below = peg
        for index, ring in enumerate(stack):
            weight = sum(scene.assets[name]["mass"] for name in stack[index:]) * 9.81
            state["contacts"].append(
                dict(a=ring, b=below, force=[0, 0, weight, 0, 0, 0])
            )
            below = ring


def place(state, tracking, ring, peg, below):
    geometry = tracking.geometry
    shaft = geometry.pegs[peg]
    reference = state["bodies"][peg]
    rotation = Rotation.from_quat(reference["quaternion"])
    align = Rotation.align_vectors([shaft.axis], [[0, 0, 1]])[0]
    state["bodies"][ring]["quaternion"] = (rotation * align).as_quat().tolist()
    origin = np.asarray(reference["position"]) + rotation.apply(shaft.origin)
    state["bodies"][ring]["position"] = origin.tolist()
    low = geometry.ring_projected_height(state, ring, peg)[0]
    support = (
        geometry.ring_projected_height(state, below[-1], peg)[1]
        if below
        else shaft.base_top
    )
    state["bodies"][ring]["position"] = (
        origin + rotation.apply(shaft.axis) * (support - low)
    ).tolist()
    assert geometry.locations(state)[ring] == peg


def sample(tracking, evaluator, state, time):
    state["time"] = time
    tracking.observe(state)
    state["mechanisms"] = {"hanoi": tracking.snapshot()}
    return evaluator.observe(state)


def test_observed_seven_move_sequence_passes_original_final_pose_and_release_gates():
    scene = generate_scene("R8", seed=0)
    tracking, evaluator = HanoiTracking(scene), RewardEvaluator(scene)
    state = observation(scene)
    large, middle, small = scene.goal["hanoi"]["rings"]
    source, target = (
        scene.goal["hanoi"]["source_peg"],
        scene.goal["hanoi"]["target_peg"],
    )
    spare = next(
        peg for peg in scene.goal["hanoi"]["pegs"] if peg not in (source, target)
    )
    stacks = {peg: [] for peg in scene.goal["hanoi"]["pegs"]}
    stacks[source] = [large, middle, small]
    supports(scene, state, stacks)
    sample(tracking, evaluator, state, 0.0)
    sequence = [
        (small, target),
        (middle, spare),
        (small, spare),
        (large, target),
        (small, source),
        (middle, target),
        (small, target),
    ]
    time = 0.0
    for ring, destination in sequence:
        start = next(peg for peg, stack in stacks.items() if ring in stack)
        assert stacks[start].pop() == ring
        state["bodies"][ring]["position"][2] += 0.3
        supports(scene, state, stacks)
        state["contacts"].append(dict(a=ring, b="left/link7", force=[1, 0, 1, 0, 0, 0]))
        sample(tracking, evaluator, state, time + 0.1)
        place(state, tracking, ring, destination, stacks[destination])
        stacks[destination].append(ring)
        supports(scene, state, stacks)
        sample(tracking, evaluator, state, time + 0.2)
        time += 1.0
        report = sample(tracking, evaluator, state, time)
        assert tracking.snapshot()["legal"]
    assert tracking.snapshot()["complete"]
    assert len(tracking.snapshot()["moves"]) == 7
    assert report["SR"] == 1


def test_a_static_final_tower_without_legal_history_is_rejected_by_the_task():
    scene = generate_scene("R8", seed=0)
    tracking, evaluator = HanoiTracking(scene), RewardEvaluator(scene)
    state = observation(scene)
    target = scene.goal["hanoi"]["target_peg"]
    stacks = {peg: [] for peg in scene.goal["hanoi"]["pegs"]}
    for ring in scene.goal["hanoi"]["rings"]:
        place(state, tracking, ring, target, stacks[target])
        stacks[target].append(ring)
    supports(scene, state, stacks)
    report = sample(tracking, evaluator, state, 0.1)
    assert not report["SR"]
    assert report["termination_reason"] == "illegal_hanoi_move"


def test_column_yaw_is_irrelevant_but_relocating_a_column_is_illegal():
    scene = generate_scene("R8", seed=0)
    tracking, evaluator = HanoiTracking(scene), RewardEvaluator(scene)
    state = observation(scene)
    peg = scene.goal["hanoi"]["target_peg"]
    initial = Rotation.from_quat(state["bodies"][peg]["quaternion"])
    state["bodies"][peg]["quaternion"] = (
        (initial * Rotation.from_euler("z", 1.0)).as_quat().tolist()
    )
    assert not sample(tracking, evaluator, state, 0.1)["SR"]
    assert tracking.snapshot()["legal"]
    state["bodies"][peg]["position"][0] += (
        1.5 * scene.config["params"]["hanoi_rules"]["column_tolerance_m"]
    )
    report = sample(tracking, evaluator, state, 0.2)
    assert report["termination_reason"] == "illegal_hanoi_move"


def test_column_rocking_about_its_foot_is_legal_but_tipping_it_over_is_not():
    scene = generate_scene("R8", seed=0)
    tracking, evaluator = HanoiTracking(scene), RewardEvaluator(scene)
    state = observation(scene)
    peg = scene.goal["hanoi"]["target_peg"]
    initial = Rotation.from_quat(state["bodies"][peg]["quaternion"])
    # A ring pressed onto the shaft rocks the peg about its foot (R8 s1000).
    state["bodies"][peg]["quaternion"] = (
        (initial * Rotation.from_euler("x", np.deg2rad(5))).as_quat().tolist()
    )
    sample(tracking, evaluator, state, 0.1)
    assert tracking.snapshot()["legal"]
    # Tipped over about the rim of its base, the foot leaves its place.
    rim = 0.03
    tilt = Rotation.from_euler("x", np.deg2rad(60))
    state["bodies"][peg]["quaternion"] = (initial * tilt).as_quat().tolist()
    offset = initial.apply([0, rim, 0]) - (initial * tilt).apply([0, rim, 0])
    state["bodies"][peg]["position"] = (
        np.asarray(state["bodies"][peg]["position"]) + offset
    ).tolist()
    report = sample(tracking, evaluator, state, 0.2)
    assert report["termination_reason"] == "illegal_hanoi_move"
    assert tracking.snapshot()["violations"][0]["reason"] == "column_moved"


def test_table_buffer_is_illegal_even_when_idle_robot_also_touches_the_table():
    scene = generate_scene("R8", seed=0)
    tracking, evaluator = HanoiTracking(scene), RewardEvaluator(scene)
    state = observation(scene)
    large, middle, small = scene.goal["hanoi"]["rings"]
    source = scene.goal["hanoi"]["source_peg"]
    stacks = {peg: [] for peg in scene.goal["hanoi"]["pegs"]}
    stacks[source] = [large, middle]
    state["bodies"][small]["position"][2] += 0.3
    supports(scene, state, stacks)
    state["contacts"].append(dict(a=small, b="left/link7", force=[1, 0, 1, 0, 0, 0]))
    sample(tracking, evaluator, state, 0.1)
    assert tracking.snapshot()["active"]["body"] == small

    supports(scene, state, stacks)
    state["contacts"].extend(
        [
            dict(a=small, b="table", force=[0, 0, 1, 0, 0, 0]),
            dict(a="table", b="right/link7", force=[0, 0, -1, 0, 0, 0]),
        ]
    )
    report = sample(tracking, evaluator, state, 0.2)
    assert not report["SR"]
    assert report["termination_reason"] == "illegal_hanoi_move"
    assert tracking.snapshot()["violations"][0]["reason"] == "released_outside_columns"
    state["contacts"].append(dict(a=small, b="left/link7", force=[1, 0, 1, 0, 0, 0]))
    sample(tracking, evaluator, state, 0.3)
    assert not tracking.snapshot()["legal"]
