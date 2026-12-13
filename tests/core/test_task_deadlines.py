"""Task deadlines remain bounded, including conveyor items removed early."""

from dataclasses import replace

import numpy as np
import pytest

from sim_exam import tasks
from sim_exam.core.reward import RewardEvaluator
from sim_exam.core.state import initial_state


def test_m1_times_out_even_if_items_never_depart_the_inspection_zone():
    scene = tasks.generate_scene("M1", 3, 0)
    ev = RewardEvaluator(scene)
    state = initial_state(scene)
    deadline = scene.config["limits"]["timeout_s"]
    state["time"] = deadline - 0.1
    assert not ev.observe(state)["finished"]
    state["time"] = deadline
    assert ev.observe(state)["termination_reason"] == "timeout"


def test_action_physics_does_not_freeze_at_nominal_deadline(monkeypatch):
    from sim_exam.core.physics import PhysicsEnvironment

    scene = tasks.generate_scene("example")
    scene.config["limits"]["timeout_s"] = 0.1
    armed = {"deadline": None}
    definition = replace(
        tasks.get_task("example"), deadline=lambda scene, state: armed["deadline"]
    )
    monkeypatch.setitem(tasks.registry(), "example", definition)
    with PhysicsEnvironment(scene, device="cpu") as env:
        action = np.zeros(14)
        action[[6, 13]] = 0.07
        env.step(action=action)
        assert env.step(action=action)["time"] == pytest.approx(0.2)
        armed["deadline"] = 0.25
        assert env.step(action=action)["time"] == pytest.approx(0.25)
