"""Orders and return cues must agree with the selected D4 scene."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.core.scene import scene_bounds
from tests.scene_cache import generate_scene


@pytest.mark.parametrize("seed", [0, 1])
def test_mirrored_l1_order_print_faces_robot_bases(seed):
    scene = generate_scene("D4", 1, seed, variant=0)
    card = next(body for body in scene.bodies if body["id"] == "order_card")
    # Primitive texture V decreases along local +Y: this is the printed top.
    # Both robots sit on the -X side, regardless of which arm reads the card.
    printed_top = Rotation.from_quat(card["quaternion"]).apply([0, 1, 0])
    np.testing.assert_allclose(printed_top, [1, 0, 0], atol=1e-12)
    assert scene.metadata["serving_side"] == ("right" if seed == 0 else "left")


@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("variant", [0, 1])
def test_order_card_and_return_layout(level, variant):
    scene = generate_scene("D4", level, 0, variant=variant)
    bodies = {b["id"]: b for b in scene.bodies}
    assert scene.metadata["order_card"]["classes"] == scene.goal["order_classes"]
    card = scene.assets[bodies["order_card"]["asset_id"]]
    from sim_exam.tasks.d4.cards import order_image

    assert card["texture"]["image"] == order_image(scene.goal["order_classes"])
    assert len(scene.goal["order_classes"]) == (3 if level == 2 else 2)
    slots = np.asarray(scene.metadata["tray_slots_xy_m"])
    bowl = scene.assets[bodies["bowl_0"]["asset_id"]]
    opening = max(site["opening_m"] for site in bowl["grasp_sites"])
    for i, slot in enumerate(slots):
        for other in slots[i + 1 :]:
            # The former L2 packing left only 6 mm between bowl rims, so the
            # 18 mm release and padded payload descent had no free corridor.
            assert np.linalg.norm(slot - other) - bowl["size"][0] >= opening
    # The card lies on the free arm's side, clear of turntable and serving mat.
    lo, hi = scene_bounds(bodies["order_card"], card)
    if scene.metadata["serving_side"] == "right":
        assert lo[1] > 0.2 and hi[1] < 0.6
    else:
        assert hi[1] < -0.2 and lo[1] > -0.6
    turntable = np.array(bodies["turntable"]["position"][:2])
    nearest = np.clip(turntable, lo[:2], hi[:2])
    assert np.linalg.norm(nearest - turntable) > 0.2 + 0.02
    if level == 3:
        assert scene.metadata["order_initial"] == scene.goal["pickup_indices"]
        assert scene.metadata["order_replacement"] == scene.goal["replacement_indices"]
        assert len(scene.goal["targets"]) == 4
        slots = np.asarray(scene.metadata["tray_slots_xy_m"])
        tray = scene.assets[bodies["tray"]["asset_id"]]
        for i, slot in enumerate(slots):
            assert np.all(
                abs(slot - bodies["tray"]["position"][:2]) + 0.05
                < np.asarray(tray["size"][:2]) / 2
            )
            for other in slots[i + 1 :]:
                assert np.linalg.norm(slot - other) > 0.12
        regular = scene.assets[bodies["bowl_0"]["asset_id"]]
        returned = scene.assets[bodies["bowl_7"]["asset_id"]]
        assert returned["grasp_sites"] == regular["grasp_sites"]
        assert returned["grasp_preload_n"] == regular["grasp_preload_n"]
        rear = scene.assets[bodies["replacement_order_card"]["asset_id"]]
        assert rear["texture"]["image"] == order_image(
            scene.goal["replacement_classes"], replacement=True
        )
        assert bodies["order_card"]["kinematic"]
        assert bodies["replacement_order_card"]["kinematic"]
        assert (
            sum(
                b["id"].startswith("bowl_") and b["position"][1] < 0.2
                for b in scene.bodies
            )
            == 7
        )
        assert bodies["empty_slot_marker"]["kinematic"]
        marker = scene.assets[bodies["empty_slot_marker"]["asset_id"]]
        assert not marker["collision"]
        xy = np.asarray(marker["visual"][0]["position"][:2]) + [0.34, 0]
        angle = scene.metadata["initial_phase"] + 7 * np.pi / 4
        np.testing.assert_allclose(
            xy, [0.34 + 0.15 * np.cos(angle), 0.15 * np.sin(angle)]
        )
        assert (
            np.linalg.norm(
                np.array(bodies["bowl_7"]["position"][:2])
                - bodies["return_mat"]["position"][:2]
            )
            < 0.001
        )
        # A return bowl must not overlap the delivery area before any motion.
        lo, hi = scene_bounds(
            bodies["bowl_7"], scene.assets[bodies["bowl_7"]["asset_id"]]
        )
        a, b = scene_bounds(bodies["tray"], scene.assets[bodies["tray"]["asset_id"]])
        assert np.any(hi[:2] < a[:2]) or np.any(b[:2] < lo[:2])
