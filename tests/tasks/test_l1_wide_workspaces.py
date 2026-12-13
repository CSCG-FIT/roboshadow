"""Wider L1 staging changes relative layouts without obstructing supports."""

import numpy as np
import pytest

from sim_exam.tasks import config, generate_scene
from sim_exam.tasks.d2.trajectory import CarrierPath

# D2 has one goal (goal_mode: scene_objective).
VARIANTS = {"B2": 2, "D1": 2, "D2": 1}


@pytest.mark.parametrize("task", ["B2", "D1", "D2"])
def test_wide_l1_domains_change_relative_object_positions(task):
    sources, destinations, offsets = [], [], []
    for seed in range(48):
        scene = generate_scene(task, 1, seed, variant=seed % VARIANTS[task])
        bodies = {body["id"]: body for body in scene.bodies}
        if task == "B2":
            source = np.asarray(bodies["leg_left_0"]["position"][:2])
            destination = np.asarray(bodies["leg_right_0"]["position"][:2])
            for side in ("left", "right"):
                first = bodies[f"leg_{side}_0"]
                second = bodies[f"leg_{side}_1"]
                assert second["position"][0] - first["position"][0] > 0.05
                np.testing.assert_equal(first["position"][1], second["position"][1])
        elif task == "D1":
            source = np.asarray(bodies["source"]["position"][:2])
            destination = np.asarray(bodies["receiver"]["position"][:2])
            for vessel in ("source", "receiver"):
                np.testing.assert_array_equal(
                    bodies[vessel]["position"][:2],
                    bodies[f"{vessel}_pad"]["position"][:2],
                )
            np.testing.assert_array_equal(
                bodies["source"]["position"], bodies["water_initial"]["position"]
            )
            assert np.linalg.norm(destination - source) >= 0.16 / 2 + 0.11 / 2 + 0.01
            offset = np.asarray(scene.goal["targets"][0]["position"][:2]) - source
            np.testing.assert_allclose(offset, [0.032 if seed % 2 else 0, 0])
        else:
            source = np.asarray(bodies["toy"]["position"][:2])
            destination = np.asarray(bodies["landing"]["position"][:2])
            np.testing.assert_array_equal(
                scene.goal["targets"][0]["position"][:2], destination
            )
            path = CarrierPath(1, -1, parameters=scene.config["randomization"]["path"])
            cart_half = np.abs(path.rotation) @ (
                np.asarray(scene.assets[bodies["carrier"]["asset_id"]]["size"][:2]) / 2
            )
            pad_half = (
                np.asarray(scene.assets[bodies["landing"]["asset_id"]]["size"][:2]) / 2
            )
            low, high = path.envelope()
            assert np.any(
                (destination - pad_half >= high + cart_half + 0.01)
                | (destination + pad_half <= low - cart_half - 0.01)
            )
        sources.append(source)
        destinations.append(destination)
        offsets.append(destination - source)
    sources, destinations, offsets = map(np.asarray, (sources, destinations, offsets))
    varied = destinations if task == "D2" else sources
    assert np.ptp(varied[:, 0]) > 0.11
    assert np.ptp(varied[:, 1]) > 0.10
    # Independent staging/target draws must change the task's relative depth.
    assert np.ptp(offsets[:, 0]) > (0.20 if task == "B2" else 0.12)


@pytest.mark.parametrize("task", ["D1", "D2"])
def test_impossible_staging_domain_fails_without_reusing_a_fixed_layout(
    task, monkeypatch
):
    module = __import__(f"sim_exam.tasks.{task.lower()}", fromlist=["CONFIG"])
    layout = config.level_layout(module.CONFIG, 1)
    if task == "D1":
        layout["position_ranges_m"] = {
            name: [[0.36, 0.36], [0.20, 0.20]] for name in ("source", "receiver")
        }
    else:
        layout["pad_ranges_m"] = {
            side: [[0.30, 0.30], [0.0, 0.0]] for side in ("left", "right")
        }
    original = config.level_layout
    monkeypatch.setattr(
        config,
        "level_layout",
        lambda document, level: (
            layout if document is module.CONFIG else original(document, level)
        ),
    )
    with pytest.raises(ValueError, match="No .* position"):
        generate_scene(task, 1, variant=0)
