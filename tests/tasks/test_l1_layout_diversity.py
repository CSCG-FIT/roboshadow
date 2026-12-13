"""Seeded L1 layouts move their supports and retain the physical task contract."""

from types import SimpleNamespace

import numpy as np
import pytest

from sim_exam import generate_scene
from sim_exam.tasks.s2.brush import SHAPE, Brush
from sim_exam.tasks.t3 import HandoffEvidence


def test_l1_positions_have_centimetre_diversity_and_supports_follow():
    for task in ["B2", "P3", "D1", "T1"]:
        signatures = []
        for seed in range(12):
            scene = generate_scene(task, 1, seed, variant=0)
            bodies = {body["id"]: body for body in scene.bodies}
            if task == "D1":
                for vessel, pad in (
                    ("source", "source_pad"),
                    ("receiver", "receiver_pad"),
                ):
                    np.testing.assert_array_equal(
                        bodies[vessel]["position"][:2], bodies[pad]["position"][:2]
                    )
                distance = np.linalg.norm(
                    np.subtract(
                        bodies["source"]["position"][:2],
                        bodies["receiver"]["position"][:2],
                    )
                )
                assert distance >= 0.16 / 2 + 0.11 / 2 + 0.01
                name = "source"
            elif task == "T1":
                np.testing.assert_array_equal(
                    bodies["broom"]["position"][:2], bodies["rack"]["position"][:2]
                )
                name = "pan"
            elif task == "B2":
                name = "leg_left_0"
                assert (
                    abs(
                        bodies["leg_left_1"]["position"][0]
                        - bodies[name]["position"][0]
                    )
                    > 0.05
                )
            else:
                name = "brick_a"
                assert (
                    bodies["brick_a"]["position"][1] * bodies["brick_b"]["position"][1]
                    < 0
                )
            signatures.append(bodies[name]["position"][:2])
        assert np.ptp(np.asarray(signatures)[:, 0]) > 0.02


@pytest.mark.parametrize(
    "task,key,body",
    [
        ("D2", "landing_side", "landing"),
        ("D4", "serving_side", "tray"),
        ("M2", "bowl_side", "bowl"),
        ("T2", "tag_side", "teabag"),
        ("T3", "donor_side", "bottle"),
    ],
)
def test_l1_layouts_use_both_sides_and_record_the_actual_role(task, key, body):
    sides = set()
    for seed in range(12):
        scene = generate_scene(task, 1, seed, variant=0)
        side = scene.config["randomization"][key]
        sides.add(side)
        position = next(b["position"] for b in scene.bodies if b["id"] == body)
        assert (position[1] > 0) == (side == "left")
        if task == "T3":
            check = next(
                c for c in scene.goal["checkpoints"] if c["id"] == "donor_pick"
            )
            assert check["args"]["side"] == side
    assert sides == {"left", "right"}


@pytest.mark.parametrize("seed", [0, 1])
def test_handoff_completion_requires_release_by_the_sampled_donor(seed):
    scene = generate_scene("T3", 1, seed, variant=0)
    roles = scene.config["randomization"]
    evidence = HandoffEvidence(scene)
    state = {
        "bodies": {
            "bottle": {
                "position": roles["handoff_position_m"],
                "linear_velocity": [0, 0, 0],
            }
        },
        "contacts": [],
    }

    def observe(time, sides):
        state["contacts"] = [
            {"a": "bottle", "b": f"{side}/link{finger}", "force": [2, 0, 0, 0, 0, 0]}
            for side in sides
            for finger in (7, 8)
        ]
        evidence.before_substep(SimpleNamespace(snapshot=lambda: state), time)

    observe(0, ["left", "right"])
    observe(0.001, [roles["donor_side"]])
    assert not evidence.snapshot()["air_handoff"]
    observe(0.002, ["left", "right"])
    observe(0.003, [roles["receiver_side"]])
    assert evidence.snapshot()["air_handoff"]


def test_ink_density_darkens_existing_marks_without_changing_measured_deposition():
    scene = generate_scene("S2", 1, 0, variant=0)
    brush = Brush(scene)
    opacity = np.zeros(SHAPE, dtype=np.float32)
    opacity[180:195, 200:215] = 0.25
    saved = opacity.copy()
    brush.simulation = SimpleNamespace(opacity_numpy=lambda: opacity)
    scene.config["params"]["ink_optical_density"] = 1.0
    light = brush.texture()
    scene.config["params"]["ink_optical_density"] = 3.0
    dark = brush.texture()
    np.testing.assert_array_equal(opacity, saved)
    np.testing.assert_array_equal(light[opacity == 0], dark[opacity == 0])
    assert np.all(dark[opacity > 0] < light[opacity > 0])
