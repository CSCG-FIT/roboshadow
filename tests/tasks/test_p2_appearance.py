"""Compact P2 layout, shared PBR exports, and physically open compartments."""

import numpy as np
import pytest
from PIL import ImageDraw
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import geometry_mesh, visual_mesh
from sim_exam.core.image_recipe import recipe_image
from sim_exam.tasks import generate_scene


@pytest.mark.parametrize(
    "level,order",
    [
        (1, ["triangle", "square", "circle"]),
        (3, ["triangle", "square", "circle", "star", "hexagon"]),
    ],
)
def test_p2_card_contains_only_shapes_and_arrows(monkeypatch, level, order):
    def reject_text(*args, **kwargs):
        pytest.fail("P2's physical reference card must not contain text")

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", reject_text)
    from sim_exam.tasks.p2.cards import sequence_image

    card = recipe_image(sequence_image(order))
    assert card.size == (1500, 1050)
    assert card.getpixel((150, 460)) != card.getpixel((750, 460))
    assert card.getpixel((450 if level == 1 else 300, 460)) != card.getpixel((0, 0))


@pytest.mark.parametrize("level", [1, 2, 3])
def test_compact_sorter_and_pieces_have_clear_initial_space(level):
    scene = generate_scene("P2", level, 17, variant=0)
    assert len([body for body in scene.bodies if "goal_card" in body["tags"]]) == 1
    low, high = np.asarray(scene.metadata["sorter_bounds_xy"])
    assert high[0] - low[0] < 0.09
    assert high[1] - low[1] < 0.35
    assert (high[1] - low[1]) / (high[0] - low[0]) == pytest.approx(len(scene.regions))
    assert np.ptp([region["center"][0] for region in scene.regions.values()]) == 0
    outlines = []
    for body in scene.bodies:
        if "sorter_piece" not in body["tags"]:
            continue
        asset = scene.assets[body["asset_id"]]
        v = np.concatenate([geometry_mesh(p).vertices for p in asset["collision"]])
        v = Rotation.from_quat(body["quaternion"]).apply(v) + body["position"]
        a, b = v[:, :2].min(0), v[:, :2].max(0)
        assert np.any(b < low) or np.any(a > high)
        for c, d in outlines:
            assert np.any(b < c) or np.any(a > d)
        outlines.append((a, b))
    for goal in [scene.goal]:
        body = next(b for b in scene.bodies if b["id"] == goal["card_body"])
        size = scene.assets[body["asset_id"]]["size"]
        assert size[:2] == [0.48, 0.34]
        rotation = Rotation.from_quat(body["quaternion"])
        np.testing.assert_allclose(rotation.apply([1, 0, 0]), [0, -1, 0], atol=1e-7)
        np.testing.assert_allclose(rotation.apply([0, 1, 0]), [1, 0, 0], atol=1e-7)
        camera = next(camera for camera in scene.cameras if camera["id"] == "top")
        world_to_camera = np.linalg.inv(camera["camera_to_world"])
        for local_x in [-size[0] / 2, size[0] / 2]:
            for local_y in [-size[1] / 2, size[1] / 2]:
                position = rotation.apply([local_x, local_y, 0]) + body["position"]
                camera_point = world_to_camera @ [*position, 1]
                intrinsics = camera["intrinsics"]
                pixel_x = (
                    intrinsics["fx"] * camera_point[0] / camera_point[2]
                    + intrinsics["cx"]
                )
                pixel_y = (
                    intrinsics["fy"] * camera_point[1] / camera_point[2]
                    + intrinsics["cy"]
                )
                assert 0 < pixel_x < camera["width"]
                assert 0 < pixel_y < camera["height"]
        with recipe_image(goal["card_image"]) as card:
            assert card.size == (1500, 1050)


def test_one_b1_card_matches_selected_goal():
    for variant in (0, 1):
        scene = generate_scene("P2", 3, 0, variant=variant)
        cards = [body for body in scene.bodies if "goal_card" in body["tags"]]
        assert len(cards) == 1
        assert cards[0]["id"] == scene.goal["card_body"]
        asset = scene.assets[cards[0]["asset_id"]]
        assert asset["texture"]["image"] == scene.goal["card_image"]


@pytest.mark.parametrize("split", ["train", "test"])
def test_p2_wood_keeps_solids_and_lid_grain_runs_across_cells(split):
    scene = generate_scene("P2", 2, 0, split=split, variant=0)
    for body in scene.bodies:
        if not {"sorter", "sorter_piece"} & set(body["tags"]):
            continue
        asset = scene.assets[body["asset_id"]]
        texture = asset["texture"]
        assert texture["image"].startswith(f"common/wood-pbr/{split}/")
        mesh = visual_mesh(asset)
        source = np.concatenate([geometry_mesh(p).vertices for p in asset["visual"]])
        np.testing.assert_allclose(
            mesh.bounds, [source.min(0), source.max(0)], atol=1e-9
        )
        if "sorter" not in body["tags"]:
            continue
        # Top faces of every lid segment, panel and the base share one
        # world-anchored board mapping, grain along the sorter's y axis.
        tile = np.asarray(texture["projection"]["tile_m"])
        up = mesh.face_normals[:, 2] > 0.99
        world = mesh.triangles[up][:, :, :2] + body["position"][:2]
        expected = world / tile + 0.5
        expected[..., 1] = 1 - expected[..., 1]  # glTF image rows run downwards
        uv = mesh.visual.uv[mesh.faces[up]]
        np.testing.assert_allclose(uv, expected, atol=1e-9)


@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.gpu
def test_aligned_blocks_fall_through_compact_sorter_holes(level):
    from sim_exam.core.physics import PhysicsEnvironment
    from sim_exam.tasks.p2.scoring import inside

    scene = generate_scene("P2", level, 0, variant=0)
    # Deliberate initial-condition geometry probe, not a policy rollout.
    for body in scene.bodies:
        if "required" in body["tags"]:
            shape = body["id"].removeprefix("block_")
            region = scene.regions[shape]
            asset = scene.assets[body["asset_id"]]
            body["position"] = [
                *region["center"][:2],
                region["opening_z"] + asset["size"][2] / 2 + 0.005,
            ]
            body["quaternion"] = [0, 0, 0, 1]
    with PhysicsEnvironment(scene, device="cuda:0", robots=False) as env:
        env.step(1.5)
        before = env.snapshot()["bodies"]
        state = env.step(0.5)
        for target in scene.goal["targets"]:
            body = target["body"]
            assert inside(scene, state, body, target["cavity"])
            # Mean speed over the last 0.5 s: a resting block chatters at the
            # substep level on the GPU, so one sampled speed swings between a
            # few and about 20 mm/s while the block stays put.
            moved = np.subtract(
                state["bodies"][body]["position"], before[body]["position"]
            )
            assert np.linalg.norm(moved) / 0.5 < 0.01
