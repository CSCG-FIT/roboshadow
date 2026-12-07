"""Compound gripper guides keep joint adjacency filters and real grasp contacts."""

import numpy as np


def test_fixed_carrier_merge_filters_parent_but_preserves_grasp_and_sibling_contacts():
    import newton

    from sim_exam.core.physics import build_model, station_label
    from sim_exam.tasks import generate_scene

    scene = generate_scene("S4", 3, 0, variant=0)
    model, _ = build_model(scene, "cpu", robots=True, solver="mujoco")
    labels = [station_label(label) for label in model.body_label]
    bodies = model.shape_body.numpy()
    flags = model.shape_flags.numpy()
    excluded = {tuple(sorted(pair)) for pair in model.shape_collision_filter_pairs}

    def shapes(name):
        return np.flatnonzero(
            (bodies == labels.index(name))
            & ((flags & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0)
        )

    def pairs(first, second):
        return {tuple(sorted((a, b))) for a in shapes(first) for b in shapes(second)}

    for side in ["left", "right"]:
        for finger in ["link7", "link8"]:
            np.testing.assert_allclose(
                model.shape_gap.numpy()[shapes(f"{side}/{finger}")], 0.0001
            )
            assert pairs(f"{side}/link6", f"{side}/{finger}") <= excluded
            assert not pairs(f"{side}/{finger}", "product_0") & excluded
        assert not pairs(f"{side}/link7", f"{side}/link8") & excluded
    assert not pairs("left/link7", "right/link7") & excluded
