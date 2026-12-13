"""The physical pictorial order card is legible and upright in the top view."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import _asset_image
from sim_exam.tasks import generate_scene


def test_menu_matches_order_and_uses_versioned_pictograms():
    for variant in [0, 1]:
        scene = generate_scene("S4", 3, 0, variant=variant)
        menu = scene.assets["paper_list"]
        wanted = {
            i["sku"]: i["quantity"] for i in menu["menu_items"] if i["status"] == "pick"
        }
        assert wanted == scene.goal["shopping_list"]
        for status, field in [
            ("excluded", "excluded"),
            ("out_of_stock", "out_of_stock"),
        ]:
            assert [
                i["sku"] for i in menu["menu_items"] if i["status"] == status
            ] == scene.goal[field]
        assert "printed_text" not in menu
        image = _asset_image(menu["texture"]["image"])
        assert image.size == (1800, 1320)
        assert scene.goal["views"][0]["image"] == menu["texture"]["image"]
        assert len(image.getcolors(maxcolors=1800 * 1320)) > 100


def test_menu_faces_top_camera_and_fits_its_native_image():
    scene = generate_scene("S4", 3, 0, variant=0)
    body = next(b for b in scene.bodies if b["id"] == "paper_list")
    asset = scene.assets[body["asset_id"]]
    camera = next(c for c in scene.cameras if c["id"] == "top")
    matrix = np.asarray(camera["camera_to_world"])
    position = np.asarray(body["position"])
    rotation = Rotation.from_quat(body["quaternion"])
    from sim_exam.core.station import TABLE_TOP_Z

    np.testing.assert_allclose(rotation.apply([0, 0, 1]), [0, 0, 1], atol=1e-8)
    assert position[2] - asset["size"][2] / 2 == pytest.approx(TABLE_TOP_Z)
    assert "menu_stand" not in {b["id"] for b in scene.bodies}
    width, height, thickness = asset["size"]
    assert width * height >= 5 * 0.13 * 0.09
    assert not body["static"] and not body["kinematic"]
    corners = (
        rotation.apply(
            [
                [x, y, thickness / 2]
                for x in [-width / 2, width / 2]
                for y in [-height / 2, height / 2]
            ]
        )
        + position
    )
    local = (corners - matrix[:3, 3]) @ matrix[:3, :3]
    intr = camera["intrinsics"]
    pixels = local[:, :2] / local[:, 2, None] * [intr["fx"], intr["fy"]] + [
        intr["cx"],
        intr["cy"],
    ]
    assert np.all(local[:, 2] > 0)
    assert np.all(pixels > 10) and np.all(
        pixels < [camera["width"] - 10, camera["height"] - 10]
    )
    assert np.all(np.ptp(pixels, axis=0) > [110, 70])
    # Upper and lower printed edges remain left-to-right; top appears above bottom.
    assert pixels[1, 1] < pixels[0, 1] and pixels[3, 1] < pixels[2, 1]
    assert pixels[2, 0] > pixels[0, 0] and pixels[3, 0] > pixels[1, 0]
    np.testing.assert_allclose(asset["uv_scale"], [1 / width, -1 / height])


@pytest.mark.gpu(count=2)
def test_menu_rests_on_real_support_without_losing_camera_alignment():
    from sim_exam.core.physics import PhysicsEnvironment

    scene = generate_scene("S4", 3, 0, variant=0)
    initial = next(b for b in scene.bodies if b["id"] == "paper_list")
    with PhysicsEnvironment(scene, device="cuda:1", robots=False) as env:
        states = [env.step(0.1) for _ in range(50)]
    for state in states[10:]:
        paper = state["bodies"]["paper_list"]
        assert (
            np.linalg.norm(np.asarray(paper["position"]) - initial["position"]) < 0.002
        )
        relative = (
            Rotation.from_quat(paper["quaternion"])
            * Rotation.from_quat(initial["quaternion"]).inv()
        )
        assert relative.magnitude() < np.deg2rad(0.2)
        assert any(
            {c["a"], c["b"]} == {"paper_list", "table"} for c in state["contacts"]
        )
