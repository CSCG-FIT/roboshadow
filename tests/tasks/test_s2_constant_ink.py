"""S2 keeps its loaded ink while depositing and lifting the physical brush."""

from types import SimpleNamespace

import numpy as np

from sim_exam.tasks.s2.brush import Brush
from tests.scene_cache import generate_scene


def test_writing_keeps_the_initial_full_ink_and_lifting_stops_deposition():
    scene = generate_scene("S2", 3, 0, variant=0)
    brush = Brush(scene)
    brush.attach(SimpleNamespace(model=SimpleNamespace(device="cpu")))
    simulation = brush.simulation
    try:
        initial = simulation.state_numpy()["wetness"]
        for x in np.linspace(0.29, 0.31, 4):
            simulation.step([x, 0, scene.metadata["paper_z"] - 0.001], [0, 0, 1], 0.1)
        assert np.array_equal(simulation.state_numpy()["wetness"], initial)
        ink = simulation.opacity_numpy()
        assert np.count_nonzero(ink > 0.1) > 0
        simulation.step([0.31, 0, scene.metadata["paper_z"] + 0.02], [0, 0, 1], 0.1)
        assert np.array_equal(simulation.opacity_numpy(), ink)
        assert np.array_equal(simulation.state_numpy()["wetness"], initial)
    finally:
        simulation.close()


def test_current_shallow_stroke_is_narrower_than_the_previous_full_ink_stroke():
    from dataclasses import replace

    from simphysica.runtime import BrushSimulation

    scene = generate_scene("S2", 2, 0)
    brush = Brush(scene)
    brush.attach(SimpleNamespace(model=SimpleNamespace(device="cpu")))
    current = brush.simulation
    previous = BrushSimulation(replace(current.config, ink_rate=45), device="cpu")
    try:
        for simulation, depth in [(current, 0.0005), (previous, 0.001)]:
            for x in np.linspace(0.28, 0.32, 16):
                simulation.step(
                    [x, 0, scene.metadata["paper_z"] - depth], [0, 0, 1], 0.1
                )
        new = current.opacity_numpy()
        old = previous.opacity_numpy()
        assert 0 < np.count_nonzero(new > 0.1) < 0.85 * np.count_nonzero(old > 0.1)
        assert new.sum() < old.sum()
        np.testing.assert_array_equal(
            current.state_numpy()["wetness"], previous.state_numpy()["wetness"]
        )
    finally:
        current.close()
        previous.close()
