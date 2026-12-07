"""First-contact quality uses pre-impact TCP speed, including wrist rotation."""

import numpy as np
import pytest
import warp as wp


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_preimpact_tcp_speed_is_latched_only_by_a_finger_contact(device):
    from sim_exam.tasks.d2.mechanism import grasp_contact_speed

    q = wp.array([[0, 0, 0, 0, 0, 0, 1]] * 7, dtype=wp.transform, device=device)
    velocity = np.zeros((7, 6), np.float32)
    velocity[0, 0] = 0.33
    velocity[1, [0, 4]] = [0.1, 2.0]
    qd = wp.array(velocity, dtype=wp.spatial_vector, device=device)
    centre = np.zeros((7, 3), np.float32)
    centre[1, 2] = 0.0358  # TCP-COM=0.1m; omega cross r adds 0.2m/s.
    com = wp.array(centre, dtype=wp.vec3, device=device)
    bodies = wp.array(range(7), dtype=int, device=device)
    count = wp.array([1], dtype=int, device=device)
    shape0 = wp.array([0], dtype=int, device=device)
    shape1 = wp.array([1], dtype=int, device=device)
    force = wp.array([[1, 0, 0, 0, 0, 0]], dtype=wp.spatial_vector, device=device)
    fingers = wp.array([3, 4, 5, 6], dtype=int, device=device)
    previous = wp.zeros(2, dtype=float, device=device)
    result = wp.array([-1.0, -1.0], dtype=float, device=device)

    def sample(time):
        wp.launch(
            grasp_contact_speed,
            1,
            inputs=[
                q,
                qd,
                com,
                bodies,
                count,
                shape0,
                shape1,
                force,
                0,
                1,
                2,
                fingers,
                previous,
                result,
                time,
            ],
            device=device,
        )

    sample(0.001)
    assert result.numpy()[0] == -1  # Wrist impact is not a grasp contact.
    assert previous.numpy()[0] == pytest.approx(0.03, abs=1e-7)
    qd.zero_()  # Impact arrests motion; the post-impact relative speed is zero.
    shape1.assign([3])
    sample(0.002)
    np.testing.assert_allclose(result.numpy(), [0.03, 0.002], atol=1e-7)
    sample(0.003)
    np.testing.assert_allclose(result.numpy(), [0.03, 0.002], atol=1e-7)
