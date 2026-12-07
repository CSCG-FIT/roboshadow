"""A decided episode ends early and keeps the score it would have had at the limit."""

import copy

import pytest

from sim_exam.core.reward import RewardEvaluator
from sim_exam.core.state import initial_state
from tests.scene_cache import generate_scene


def achieve(evaluator, *open_ids):
    evaluator.first_achieved = {
        c["id"]: 0.0 for c in evaluator.checkpoints if c["id"] not in open_ids
    }


def run(evaluator, state, *, until=None):
    """Feed one unchanged state at 10 Hz until the episode ends or ``until``."""
    report = None
    for tick in range(int((until or evaluator.limits["timeout_s"]) * 10) + 1):
        measured = copy.deepcopy(state)
        measured["time"] = tick / 10
        report = evaluator.observe(measured)
        if report["finished"]:
            break
    return report


def e1(speed):
    scene = generate_scene("D2", 1, 0)
    state = initial_state(scene)
    state["mechanisms"] = {"carrier_pd": {"first_relative_speed_m_s": speed}}
    return scene, state


def test_d2_placed_with_a_fast_first_contact_ends_with_the_score_of_a_timeout():
    scene, state = e1(1.0)
    early = RewardEvaluator(scene)
    achieve(early)
    report = run(early, state)
    assert report["termination_reason"] == "outcome_decided"
    assert report["SR"] == 0

    late = RewardEvaluator(scene)
    late.quality_settled = {}
    achieve(late)
    final = run(late, state)
    assert final["termination_reason"] == "timeout"
    for key in ["P", "Q", "SR", "penalty", "Score"]:
        assert report[key] == final[key]
    assert report["Score"] == pytest.approx(50)


def test_d2_runs_on_while_success_is_still_possible():
    # Q = 1 and every checkpoint achieved, but the cup has left the coaster.
    scene, state = e1(0.0)
    evaluator = RewardEvaluator(scene)
    achieve(evaluator)
    assert not run(evaluator, state, until=5)["finished"]


def test_d2_runs_on_while_a_checkpoint_can_still_be_earned():
    scene, state = e1(1.0)
    evaluator = RewardEvaluator(scene)
    achieve(evaluator, "placed")
    assert not run(evaluator, state, until=5)["finished"]


def test_d2_runs_on_before_any_contact_is_rated():
    scene, state = e1(None)
    evaluator = RewardEvaluator(scene)
    achieve(evaluator)
    assert not run(evaluator, state, until=5)["finished"]


def test_a_quality_read_from_the_current_state_stays_open():
    # The policy can still improve Q by moving the blocks.
    scene = generate_scene("P1", 1, 0, variant=0)
    evaluator = RewardEvaluator(scene)
    achieve(evaluator)
    report = run(evaluator, initial_state(scene), until=5)
    assert report["Q"] < 1 and not report["finished"]


def test_a_dead_prerequisite_closes_its_dependants():
    scene = generate_scene("D4", 1, 0)
    evaluator = RewardEvaluator(scene)
    dead = next(c for c in evaluator.checkpoints if not c.get("terminal_only"))
    closed = {dead["id"]}
    for checkpoint in evaluator.checkpoints:
        if closed.intersection(checkpoint.get("requires", [])):
            closed.add(checkpoint["id"])
    achieve(evaluator, *closed)
    state = initial_state(scene)
    assert not evaluator._outcome_decided(state)
    evaluator.failed.add(dead["id"])
    assert evaluator._outcome_decided(state)


def test_a_failed_terminal_checkpoint_can_still_be_earned():
    # observe() evaluates terminal checkpoints without looking at ``failed``.
    scene, state = e1(1.0)
    evaluator = RewardEvaluator(scene)
    achieve(evaluator, "placed")
    evaluator.failed.add("placed")
    assert not evaluator._outcome_decided(state)


def test_a_checkpoint_failed_after_it_was_achieved_counts_as_achieved():
    scene, state = e1(0.0)
    evaluator = RewardEvaluator(scene)
    achieve(evaluator)
    evaluator.failed.add("lift")
    assert not evaluator._outcome_decided(state)
