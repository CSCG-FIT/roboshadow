"""Static inspection cannot be passed by sending each item to its near tray."""

import pytest

from tests.scene_cache import generate_scene


@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize("split", ["train", "test"])
def test_static_scenes_always_require_both_cross_side_routes(level, split):
    for seed in range(24):
        scene = generate_scene("M1", level, seed, split=split, variant=0)
        sources = {b["id"]: b for b in scene.bodies}
        directions = set()
        for target in scene.goal["targets"]:
            source = sources[target["body"]]
            left = source["position"][1] > 0
            rejected = target["region"] == "reject"
            directions.add((left, rejected))
        assert {(True, False), (False, True)} <= directions, (level, split, seed)
        assert (
            1
            <= sum(t["region"] == "reject" for t in scene.goal["targets"])
            <= (2 if level == 1 else 3)
        )
