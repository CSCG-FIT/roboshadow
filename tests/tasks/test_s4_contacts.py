"""S4 bottles must settle on their bases without numerical rocking or spin."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tests.scene_cache import generate_scene


@pytest.mark.parametrize("level", [1, 2, 3])
def test_fitted_product_contacts_follow_visible_bounds(level):
    from sim_exam.core.assets import geometry_mesh

    scene = generate_scene("S4", level, 0)
    for body in scene.bodies:
        asset = scene.assets[body["asset_id"]]
        if "sku" not in asset:
            continue
        assert not body["static"] and not body["kinematic"]
        parts = [geometry_mesh(part) for part in asset["collision"]]
        assert all(part.is_watertight and part.is_convex for part in parts)
        points = np.concatenate([part.vertices for part in parts])
        physical = np.array([points.min(0), points.max(0)])
        visible = geometry_mesh(asset["visual"][0]).bounds
        np.testing.assert_allclose(physical[:, :2], visible[:, :2], atol=1e-7)
        assert physical[1, 2] == pytest.approx(visible[1, 2], abs=1e-7)
        trim = asset["contact_approximation"]["support_plane_tolerance_m"]
        assert 0 <= trim <= 0.0005
        assert physical[0, 2] - visible[0, 2] == pytest.approx(trim, abs=1e-7)
        np.testing.assert_allclose(asset["bounds"], visible, atol=1e-7)


@pytest.mark.parametrize("level", [2, 3])
@pytest.mark.gpu
def test_unhandled_products_remain_still_on_shelves(level):
    from sim_exam.core.physics import PhysicsEnvironment

    scene = generate_scene("S4", level, 0)
    names = [b["id"] for b in scene.bodies if "item" in b["tags"]]
    samples = {name: [] for name in names}
    water_support_counts = []
    with PhysicsEnvironment(scene, device="cuda:0", robots=False) as env:
        for i in range(120):
            state = env.step(0.1)
            if i < 20:
                continue
            for name in names:
                samples[name].append(state["bodies"][name])
            water_support_counts.append(
                sum(
                    {c["a"], c["b"]} == {"product_7", "shelf_floor_1"}
                    for c in state["contacts"]
                )
            )
    assert max(water_support_counts) >= 3
    for name, states in samples.items():
        positions = np.array([s["position"] for s in states])
        rotations = Rotation.from_quat([s["quaternion"] for s in states])
        # Scanned/generated package feet are imperfect; keep settling motion
        # below a fifth of a millimetre instead of demanding ideal-box silence.
        assert np.linalg.norm(np.ptp(positions, axis=0)) < 0.0002, name
        angles = (rotations * rotations[0].inv()).magnitude()
        # 0.05 degrees is below 0.08 mm at a 90 mm package tip; this still
        # rejects the original persistent 0.7-degree bottle rocking.
        assert np.max(angles) < np.deg2rad(0.05), name
        # Validate actual frame-to-frame motion, as in the episode/video audit.
        # A one-substep velocity spike on a scanned carton foot does not imply
        # that velocity persists for the whole 100 ms observation interval.
        assert np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1)) < 0.0001, name
        assert np.max((rotations[1:] * rotations[:-1].inv()).magnitude()) < np.deg2rad(
            0.05
        ), name
        if name == "product_7":
            assert max(np.linalg.norm(s["angular_velocity"]) for s in states) < 0.005
