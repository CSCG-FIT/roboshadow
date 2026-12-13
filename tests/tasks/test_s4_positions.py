"""Shelf, inventory and tray augmentation remain consistent across L1/L2."""

import numpy as np

from tests.scene_cache import generate_scene


def test_two_shelf_level_keeps_the_full_one_shelf_position_domain():
    layouts = set()
    mirrors = set()
    for seed in range(16):
        low = generate_scene("S4", 1, seed)
        high = generate_scene("S4", 2, seed)
        positions = high.config["randomization"]["positions"]
        assert positions == low.config["randomization"]["positions"]
        assert (
            positions
            == generate_scene("S4", 2, seed, variant=1).config["randomization"][
                "positions"
            ]
        )
        for scene in (low, high):
            bodies = {body["id"]: body for body in scene.bodies}
            for index in range(4 if scene.level == 1 else 8):
                assert (
                    bodies[f"product_{index}"]["position"][:2]
                    == positions["stock_slot_xy_m"][index]
                )
            assert bodies["basket_floor"]["position"][:2] == positions["tray_xy_m"]
            assert scene.regions["basket"]["center"][:2] == positions["tray_xy_m"]
            assert scene.metadata["tray_candidate_spots_m"] == positions["tray_spots_m"]
            floor = bodies["shelf_floor_0"]
            center = np.asarray(floor["position"][:2])
            half = np.asarray(scene.assets[floor["asset_id"]]["size"][:2]) / 2
            for index in range(4 if scene.level == 1 else 8):
                item = bodies[f"product_{index}"]
                extent = np.asarray(scene.assets[item["asset_id"]]["size"][:2]) / 2
                assert np.all(
                    np.abs(np.asarray(item["position"][:2]) - center) + extent < half
                )
        layouts.add(tuple(map(tuple, positions["stock_slot_xy_m"])))
        mirrors.add(positions["mirror_side"])
    assert len(layouts) == 16
    assert mirrors == {-1, 1}
