"""Reference-speed and continuity checks for the force-driven D2 carrier."""

import numpy as np
import pytest

from sim_exam.tasks.d2.trajectory import CarrierPath
from tests.scene_cache import generate_scene


def test_figure_eight_uses_six_centimeters_per_second_arc_speed():
    path = CarrierPath(2, 7, phase=1.23)
    times = np.linspace(0, 25, 501)
    speeds = [
        np.linalg.norm(path.position(t + 0.001) - path.position(t)) / 0.001
        for t in times
    ]
    np.testing.assert_allclose(speeds, 0.06, atol=3e-5, rtol=0)


def test_random_reference_is_continuous_with_stops_and_reversals():
    path = CarrierPath(3, 0)
    samples = np.array([path.position(t) for t in np.arange(0, 20, 0.001)])
    speeds = np.linalg.norm(np.diff(samples, axis=0), axis=1) / 0.001
    assert speeds.max() <= 0.08 + 1e-9
    assert np.count_nonzero(speeds < 1e-9) >= 250
    assert np.count_nonzero(abs(speeds - 0.08) < 1e-9) > 1000
    incoming = path.points[3] - path.points[2]
    outgoing = path.points[4] - path.points[3]
    np.testing.assert_allclose(outgoing, -incoming)
    again = CarrierPath(3, 0)
    np.testing.assert_array_equal(path.points, again.points)


@pytest.mark.parametrize("level", [1, 2, 3])
def test_spawn_matches_the_same_reference_used_by_the_controller(level):
    scene = generate_scene("D2", level, 17)
    path = CarrierPath(level, scene.seed, scene.metadata["path_phase"])
    for body in scene.bodies:
        if body["id"] in {"carrier", "toy"}:
            np.testing.assert_allclose(
                body["position"][:2], path.position(0), atol=1e-12
            )
