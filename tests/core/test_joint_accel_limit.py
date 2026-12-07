"""The joint acceleration bound of absolute joint and end-effector actions."""

import numpy as np
import pytest

from sim_exam.core.control import (
    JOINT_ACCEL_HISTORY,
    JOINT_ACCEL_LIMIT,
    JOINT_ACCEL_WINDOW_S,
    accel_limited_increment,
)


def bound(dt):
    return JOINT_ACCEL_LIMIT * dt**2, JOINT_ACCEL_LIMIT * JOINT_ACCEL_WINDOW_S * dt


def run(targets, dt=0.04):
    ramp, jump = bound(dt)
    reach = np.full(6, 3 * dt)
    position, history = np.zeros(6), [np.zeros(6)]
    steps = []
    for target in targets:
        step = accel_limited_increment(target - position, history, ramp, jump, reach)
        steps.append(step)
        history = [*history, step][-JOINT_ACCEL_HISTORY:]
        position = position + step
    return position, np.array(steps)


def assert_within_window(steps, dt):
    ramp, jump = bound(dt)
    for back in range(1, JOINT_ACCEL_HISTORY):
        changes = np.abs(steps[back:] - steps[:-back])
        assert changes.max() <= max(jump, back * ramp) + 1e-12


@pytest.mark.parametrize("dt", [0.04, 0.1])
def test_a_jump_is_ramped_and_settles_on_the_target(dt):
    target = np.array([0.5, -0.3, 0.1, 0.02, 0.0, -0.8])
    position, steps = run([target] * 300, dt)
    assert_within_window(steps, dt)
    assert np.allclose(position, target, atol=1e-9)
    assert np.allclose(steps[-1], 0, atol=1e-9)


def test_a_reversal_stays_within_the_window():
    rng = np.random.default_rng(0)
    _, steps = run(np.cumsum(rng.normal(scale=0.05, size=(400, 6)), axis=0))
    assert_within_window(steps, 0.04)


def test_the_smoothed_check_of_docs_robot_stays_at_the_limit():
    dt = 0.04
    rng = np.random.default_rng(1)
    _, steps = run(np.cumsum(rng.normal(scale=0.05, size=(600, 6)), axis=0), dt)
    speed = np.apply_along_axis(
        lambda c: np.convolve(c, np.ones(5) / 5, mode="valid"), 0, steps / dt
    )
    assert np.abs(np.diff(speed, axis=0) / dt).max() <= JOINT_ACCEL_LIMIT + 1e-9


def test_one_25_hz_step_may_use_the_whole_jump():
    _, steps = run([np.full(6, 5.0)] * 2)
    assert np.allclose(steps[0], 0.02)


def test_speed_is_capped():
    _, steps = run([np.full(6, 5.0)] * 200)
    assert np.abs(steps).max() <= 3 * 0.04 + 1e-12


def test_a_small_target_is_reached_in_one_step():
    target = np.full(6, 0.001)
    position, _ = run([target])
    assert np.allclose(position, target)
