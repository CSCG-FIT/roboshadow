"""Substep support survives manifold refresh; short robot touches are retained."""

import numpy as np
import pytest
import warp as wp
from scipy.spatial.transform import Rotation


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("tilted", [False, True])
def test_integrated_support_and_brief_touch_are_independent_of_final_contact(
    reverse, tilted
):
    from sim_exam.tasks.d2.support import PadSupport, sample_support

    rotation = Rotation.from_euler("x", -90 if tilted else 0, degrees=True)
    up = rotation.apply([0, 0, 1])
    poses = np.tile([0, 0, 0, 0, 0, 0, 1], (3, 1)).astype(float)
    poses[1, 3:] = rotation.as_quat()
    q = wp.array(poses, dtype=wp.transform, device="cpu")
    bodies = wp.array([0, 1, 2], dtype=int, device="cpu")
    robots = wp.array([0, 0, 1], dtype=int, device="cpu")
    count = wp.zeros(1, dtype=int, device="cpu")
    shape0 = wp.array([1 if reverse else 0, 0], dtype=int, device="cpu")
    shape1 = wp.array([0 if reverse else 1, 2], dtype=int, device="cpu")
    forces = wp.array(
        [np.r_[up * (-2 if reverse else 2), [0, 0, 0]], [2, 0, 0, 0, 0, 0]],
        dtype=wp.spatial_vector,
        device="cpu",
    )
    observer = PadSupport()
    observer.total = wp.zeros(3, dtype=float, device="cpu")
    # Alternating load/no-contact substeps average to 1 N. A single 1 ms
    # robot touch must still invalidate a released window at the task level.
    for i in range(100):
        count.assign([2 if i == 50 else 1 if i % 2 == 0 else 0])
        wp.launch(
            sample_support,
            1,
            inputs=[
                q,
                bodies,
                robots,
                count,
                shape0,
                shape1,
                forces,
                0,
                1,
                0.001,
                observer.total,
            ],
            device="cpu",
        )
    assert count.numpy()[0] == 0
    observer.after_step(None, 0.1)
    state = observer.snapshot()
    assert state["mean_force_n"] == pytest.approx(1, abs=1e-5)
    assert state["sample_duration_s"] == pytest.approx(0.1, abs=1e-6)
    assert state["robot_contact_peak_n"] == 2
    np.testing.assert_array_equal(observer.total.numpy(), 0)
