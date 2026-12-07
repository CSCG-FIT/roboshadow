"""Both elastic terminations preserve force/torque balance when batched."""

import numpy as np
import pytest


@pytest.mark.parametrize(
    "device, graph",
    [
        ("cpu", False),
        pytest.param("cuda:0", False, marks=pytest.mark.gpu),
        pytest.param("cuda:0", True, marks=pytest.mark.gpu),
    ],
)
def test_batched_terminations_match_elastic_force_and_reaction(device, graph):
    import warp as wp
    from scipy.spatial.transform import Rotation

    from sim_exam.tasks.t3.cable import cable_anchor_force

    rng = np.random.default_rng(19)
    q = np.column_stack(
        (
            rng.normal(size=(2, 3)),
            Rotation.from_rotvec(rng.normal(size=(2, 3))).as_quat(),
        )
    ).astype(np.float32)
    rot = Rotation.from_quat(q[:, 3:]).as_matrix()
    com = rng.normal(size=(2, 3)).astype(np.float32) * 0.01
    local = rng.normal(size=(6, 3)).astype(np.float32) * 0.01
    bodies = np.repeat(np.arange(2), 3)
    anchors = np.einsum("nij,nj->ni", rot[bodies], local) + q[bodies, :3]
    p = anchors + rng.normal(size=(6, 3)) * 0.03
    # Exercise both unclamped and clamped forces.
    p[0] = anchors[0] + 1e-5
    p = p.astype(np.float32)
    v = rng.normal(size=(6, 3)).astype(np.float32) * 0.1
    qd = rng.normal(size=(2, 6)).astype(np.float32) * 0.1
    arm = anchors - (np.einsum("nij,nj->ni", rot[bodies], com[bodies]) + q[bodies, :3])
    f = 100 * (anchors - p) + 0.008 * (
        qd[bodies, :3] + np.cross(qd[bodies, 3:], arm) - v
    )
    f *= np.minimum(1, 1 / np.linalg.norm(f, axis=1))[:, None]
    reaction = np.column_stack((-f, np.cross(arm, -f))).reshape(2, 3, 6).sum(axis=1)
    initial_pf = rng.normal(size=(6, 3)).astype(np.float32)
    initial_bf = rng.normal(size=(2, 6)).astype(np.float32)

    def array(a, dtype):
        return wp.array(a, dtype=dtype, device=device)

    pf, bf = array(initial_pf, wp.vec3), array(initial_bf, wp.spatial_vector)
    inputs = [
        array(p, wp.vec3),
        array(v, wp.vec3),
        pf,
        array(q, wp.transform),
        array(qd, wp.spatial_vector),
        bf,
        array(com, wp.vec3),
        array([0, 3], int),
        array([0, 1], int),
        array(local, wp.vec3),
        100.0,
        0.008,
        1.0,
    ]

    def launch():
        wp.launch(cable_anchor_force, dim=6, inputs=inputs, device=device)

    if graph:
        wp.load_module(module=cable_anchor_force.module, device=device)
        with wp.ScopedCapture(device=device) as capture:
            launch()
        wp.capture_launch(capture.graph)
    else:
        launch()
    # float32 transforms subtract metre-scale positions; allow < 0.1 mN.
    np.testing.assert_allclose(pf.numpy(), initial_pf + f, rtol=2e-5, atol=1e-4)
    np.testing.assert_allclose(bf.numpy(), initial_bf + reaction, rtol=2e-5, atol=1e-4)
    np.testing.assert_allclose(
        (pf.numpy() - initial_pf).sum(axis=0)
        + (bf.numpy() - initial_bf)[:, :3].sum(axis=0),
        0,
        atol=1e-6,
    )
