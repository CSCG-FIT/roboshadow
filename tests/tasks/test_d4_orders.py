"""Measured delivery triggers the new order; a held return dish never scores."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.core.reward import RewardEvaluator
from sim_exam.core.state import initial_state
from sim_exam.tasks.d4 import RING_RADIUS, TURNTABLE_X, served_to_slot
from tests.scene_cache import generate_scene


def delivery_states(scene, indices):
    state = initial_state(scene)
    for target in scene.goal["reference_objects"]:
        if int(target["body"].split("_")[1]) in indices:
            state["bodies"][target["body"]].update(
                position=target["position"], quaternion=target["quaternion"]
            )
    for n in range(13):
        sample = copy.deepcopy(state)
        sample["time"] = n / 10
        yield sample


@pytest.mark.parametrize("variant", [0, 1])
def test_order_change_waits_for_all_released_stable_first_order_dishes(variant):
    from sim_exam.tasks.d4.mechanism import Dining

    scene = generate_scene("D4", 3, 0, variant=variant)
    for complete in [False, True]:
        mechanism = Dining(scene)
        indices = scene.goal["pickup_indices"][: 2 if complete else 1]
        for state in delivery_states(scene, indices):
            state["mechanisms"] = {mechanism.name: mechanism.snapshot()}
            mechanism.after_step(SimpleNamespace(snapshot=lambda: state), state["time"])
            if state["time"] < 1:
                assert mechanism.change_start is None
        if complete:
            assert mechanism.change_start == pytest.approx(1.1)
            # The first-order checkpoint remains visible to the external
            # scorer on the delivery step; the display moves next step.
            assert mechanism.snapshot()["order_phase"] == "initial"
        else:
            assert mechanism.change_start is None


@pytest.mark.parametrize("robot_contact", [False, True])
def test_return_requires_two_seconds_of_released_dish_following_slot(robot_contact):
    scene = generate_scene("D4", 3, 0, variant=0)
    ev = RewardEvaluator(scene)
    source = initial_state(scene)
    food_offset = (
        source["bodies"]["food_7"]["position"][2]
        - source["bodies"]["bowl_7"]["position"][2]
    )
    for n in range(21):
        state = copy.deepcopy(source)
        state["time"] = n / 10
        angle = -0.4 * state["time"]
        state["mechanisms"] = {"rotating_dining": {"angle_rad": angle}}
        phase = angle + scene.metadata["initial_phase"] + 7 * np.pi / 4
        position = [
            TURNTABLE_X + RING_RADIUS * np.cos(phase),
            RING_RADIUS * np.sin(phase),
            source["bodies"]["bowl_0"]["position"][2],
        ]
        for body, dz in [("bowl_7", 0), ("food_7", food_offset)]:
            state["bodies"][body].update(
                position=(np.asarray(position) + [0, 0, dz]).tolist(),
                quaternion=Rotation.from_euler("z", angle).as_quat().tolist(),
            )
        if robot_contact:
            state["contacts"] = [
                {"a": "left/link7", "b": "bowl_7", "force": [1, 0, 0, 0, 0, 0]}
            ]
        result = served_to_slot(ev, state)
        assert result == (n == 20 and not robot_contact)
        ev.history.append(state)
