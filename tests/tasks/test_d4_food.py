"""Larger servings must fit open bowls in initial and goal scenes."""

import numpy as np
import pytest

from sim_exam.core.assets import visual_mesh
from tests.geometry import overlap, solids, transform
from tests.scene_cache import generate_scene


@pytest.mark.parametrize("level", [1, 2, 3])
def test_food_fits_bowl_and_goal_without_floor_penetration(level):
    scene = generate_scene("D4", level, 0)
    bodies = {b["id"]: b for b in scene.bodies}
    for i in range(8):
        food, bowl = bodies[f"food_{i}"], bodies[f"bowl_{i}"]
        asset = scene.assets[food["asset_id"]]
        size = np.asarray(asset["size"])
        assert np.linalg.norm(size[:2] / 2) < 0.046
        local_height = food["position"][2] - bowl["position"][2]
        assert local_height - size[2] / 2 >= -0.015
        food_hull = solids(asset, transform([0, 0, local_height], [0, 0, 0, 1]))[0]
        assert not any(
            overlap(h, food_hull) for h in solids(scene.assets[bowl["asset_id"]])
        )
        assert size[0] >= 0.039
        assert asset["collision"][0]["size"] == asset["size"]
        np.testing.assert_allclose(visual_mesh(asset).extents, size, atol=1e-6)
        for goal in scene.goals:
            targets = {t["body"]: t for t in goal["reference_objects"]}
            if food["id"] in targets:
                assert targets[food["id"]]["position"][2] - size[
                    2
                ] / 2 == pytest.approx(
                    targets[bowl["id"]]["position"][2] + local_height - size[2] / 2
                )


def test_adhesion_uses_food_height_and_still_breaks_on_separation():
    import warp as wp

    from sim_exam.tasks.d4.mechanism import adhesion

    device = "cpu"
    rest = 0.003
    for offset, expected_alive in [(rest, 1), (rest + 0.03, 0)]:
        poses = wp.array(
            [[0, 0, 0, 0, 0, 0, 1], [0, 0, offset, 0, 0, 0, 1]],
            dtype=wp.transform,
            device=device,
        )
        velocity = wp.zeros(2, dtype=wp.spatial_vector, device=device)
        force = wp.zeros(2, dtype=wp.spatial_vector, device=device)
        alive = wp.ones(1, dtype=int, device=device)
        wp.launch(
            adhesion,
            dim=1,
            inputs=[poses, velocity, force, 0, 1, alive, 0, rest],
            device=device,
        )
        assert alive.numpy()[0] == expected_alive
        np.testing.assert_allclose(force.numpy(), 0, atol=1e-7)
