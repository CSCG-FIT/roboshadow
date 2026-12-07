"""Vulkan policy RGB, optical depth, texture transport and camera mounts."""

import copy

import numpy as np
import pytest
from PIL import Image

from sim_exam.core import assets
from sim_exam.core.cameras import CameraRenderer
from sim_exam.core.scene import Scene, add_body, primitive_asset

pytestmark = [pytest.mark.gpu, pytest.mark.render]


def camera_fixture():
    """A 0.8 x 0.6 m red board 1 m below a downward 64 x 48 camera."""
    scene = Scene("camera_fixture", 1, 0, "test", "Camera fixture", {})
    add_body(
        scene,
        "board",
        primitive_asset("board", [0.8, 0.6, 0.02], "#ff0000"),
        [0, 0, -0.01],
        static=True,
    )
    matrix = np.diag([1.0, -1.0, -1.0, 1.0])
    matrix[2, 3] = 1.0
    scene.cameras = [
        {
            "id": "top",
            "width": 64,
            "height": 48,
            "camera_to_world": matrix.tolist(),
            "mount_body": None,
            "mount_transform": None,
            "intrinsics": {"fx": 60, "fy": 60, "cx": 32, "cy": 24},
        }
    ]
    state = {
        "time": 0.0,
        "physics_frame": 0,
        "bodies": {b["id"]: copy.deepcopy(b) for b in scene.bodies},
    }
    return scene, state


def capture(scene, state):
    renderer = CameraRenderer(scene, list(state["bodies"]))
    try:
        return renderer.capture(state)
    finally:
        renderer.close()


def test_calibrated_wrist_keeps_near_fingers_without_oversized_housing():
    from scipy.spatial.transform import Rotation

    from sim_exam.core.station import robot_link_poses
    from sim_exam.tasks import generate_scene

    scene = generate_scene("example")
    camera = next(c for c in scene.cameras if c["id"] == "left")
    camera["width"], camera["height"] = 320, 180
    camera["intrinsics"] = {k: v / 4 for k, v in camera["intrinsics"].items()}
    scene.cameras = [camera]
    state = {
        "time": 0.0,
        "physics_frame": 0,
        "bodies": {b["id"]: copy.deepcopy(b) for b in scene.bodies},
    }
    for robot in scene.robots:
        for link, pose in robot_link_poses(robot).items():
            state["bodies"][f"{robot['id']}/{link}"] = {
                "position": pose[:3, 3].tolist(),
                "quaternion": Rotation.from_matrix(pose[:3, :3]).as_quat().tolist(),
            }
    frame = capture(scene, state)
    ids = frame.shape_ids[0]
    housing = [
        i
        for i, label in enumerate(frame.shape_labels)
        if label.startswith("left/gripper_base/")
    ]
    # The incorrect 164 mm housing fills this area at only 2--3 cm depth.
    assert not np.isin(ids[125:, 120:200], housing).any()
    fingers = [
        i
        for i, label in enumerate(frame.shape_labels)
        if label.startswith(("left/link7/", "left/link8/"))
    ]
    visible = np.isin(ids, fingers)
    assert visible.any()
    assert frame.frames["left"]["depth"][visible].min() < 0.1


def test_solid_gltf_material_without_texture_image(monkeypatch):
    """Official DAE imports carry material colours, without image textures."""
    import trimesh

    scene, state = camera_fixture()
    baseline = capture(scene, state)
    mesh = trimesh.creation.box(extents=[0.8, 0.6, 0.02])
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.zeros((len(mesh.vertices), 2)),
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=[64, 16, 8, 255],
            metallicFactor=0,
            roughnessFactor=1,
        ),
    )
    monkeypatch.setattr("sim_exam.core.cameras.visual_mesh", lambda asset: mesh)
    rendered = capture(scene, state)
    pixel = rendered.frames["top"]["rgb"][24, 32]
    assert 100 < pixel[0] < 160
    assert pixel[0] > pixel[1] > pixel[2] > 0
    np.testing.assert_array_equal(
        baseline.frames["top"]["depth"],
        rendered.frames["top"]["depth"],
    )


def test_measured_texture_update_changes_pixels_not_depth_or_other_instances():
    scene, state = camera_fixture()
    duplicate = copy.deepcopy(scene.bodies[0])
    duplicate.update(id="second_board", position=[2, 0, -0.01])
    scene.bodies.append(duplicate)
    state["bodies"]["second_board"] = copy.deepcopy(duplicate)
    before = copy.deepcopy(state)
    renderer = CameraRenderer(scene, list(state["bodies"]))
    try:
        original = renderer.capture(state)
        renderer.set_body_texture("board", np.full((4, 4, 3), [0.0, 0.0, 1.0]))
        updated = renderer.capture(state)
        blue = updated.frames["top"]["rgb"][24, 32]
        assert blue[2] > 3 * max(int(blue[0]), int(blue[1]))
        np.testing.assert_array_equal(
            original.frames["top"]["depth"], updated.frames["top"]["depth"]
        )
        assert state == before
        assert (
            updated.time == original.time
            and updated.physics_frame == original.physics_frame
        )
        # Bring the other instance into this camera in a synthetic render state.
        swapped = copy.deepcopy(state)
        swapped["bodies"]["board"]["position"][0] = 2
        swapped["bodies"]["second_board"]["position"][0] = 0
        red = renderer.capture(swapped).frames["top"]["rgb"][24, 32]
        assert red[0] > 3 * max(int(red[1]), int(red[2]))
        with pytest.raises(ValueError):
            renderer.set_body_texture("board", np.full((2, 2, 3), np.nan))
    finally:
        renderer.close()


@pytest.mark.parametrize("rebuild_bvh", [False, True])
def test_deformed_mesh_updates_depth_and_bounds_in_parent_frame(rebuild_bvh):
    scene, state = camera_fixture()
    vertices = np.array(
        [
            [-0.08, -0.08, 0.11],
            [0.08, -0.08, 0.11],
            [0.08, 0.08, 0.11],
            [-0.08, 0.08, 0.11],
        ],
        dtype=np.float32,
    )
    visual = {
        "name": "cloth",
        "body": "board",
        "vertices": vertices,
        "triangles": [[0, 1, 2], [0, 2, 3]],
        "color": [0, 255, 0, 255],
    }
    before = copy.deepcopy(state)
    visual["rebuild_bvh"] = rebuild_bvh
    renderer = CameraRenderer(scene, list(state["bodies"]), deformables=[visual])
    try:
        first = renderer.capture(state)
        assert first.frames["top"]["depth"][24, 32] == pytest.approx(0.9, abs=2e-6)
        moved = vertices + [0.25, 0, 0.2]
        renderer.set_mesh_vertices("cloth", moved)
        second = renderer.capture(state)
        assert second.frames["top"]["depth"][24, 53] == pytest.approx(0.7, abs=2e-6)
        assert second.frames["top"]["depth"][24, 32] == pytest.approx(1, abs=2e-6)
        pixel = second.frames["top"]["rgb"][24, 53]
        assert pixel[1] > 3 * max(int(pixel[0]), int(pixel[2]))
        assert state == before and second.time == first.time
        # Parent motion composes with the measured local deformation.
        shifted = copy.deepcopy(state)
        shifted["bodies"]["board"]["position"][2] += 0.05
        assert renderer.capture(shifted).frames["top"]["depth"][
            24, 55
        ] == pytest.approx(0.65, abs=2e-6)
        with pytest.raises(ValueError):
            renderer.set_mesh_vertices("cloth", moved[:3])
    finally:
        renderer.close()


def test_rebuilt_surface_parks_slots_as_points_and_can_grow_its_buffer():
    """A reconstructed surface (D1/T2 water) parks unused slots as points."""
    scene, state = camera_fixture()
    corners = np.array(
        [
            [-0.08, -0.08, 0.11],
            [0.08, -0.08, 0.11],
            [0.08, 0.08, 0.11],
            [-0.08, 0.08, 0.11],
        ],
        dtype=np.float32,
    )
    soup = corners[[0, 1, 2, 0, 2, 3]]
    visual = {
        "name": "water",
        "body": "board",
        "vertices": soup,
        "triangles": [[0, 1, 2], [3, 4, 5]],
        "color": [0, 255, 0, 255],
        "rebuild_bvh": True,
    }
    renderer = CameraRenderer(scene, list(state["bodies"]), deformables=[visual])

    def depths(vertices, triangles=None):
        """Depth over the +x triangle and over the -x triangle."""
        renderer.set_mesh_vertices("water", vertices, triangles)
        frame = renderer.capture(state).frames["top"]
        return float(frame["depth"][24, 36]), float(frame["depth"][24, 28])

    try:
        assert depths(soup) == pytest.approx((0.9, 0.9), abs=2e-6)
        parked = soup.copy()
        parked[3:] = soup[3]
        assert depths(parked) == pytest.approx((0.9, 1.0), abs=2e-6)
        assert depths(np.repeat(soup[:1], 6, axis=0)) == pytest.approx(
            (1.0, 1.0), abs=2e-6
        )
        # A larger buffer (a third, parked slot) is registered in both renderers.
        larger = np.r_[soup, np.repeat(soup[:1], 3, axis=0)]
        assert depths(larger, np.arange(9).reshape(3, 3)) == pytest.approx(
            (0.9, 0.9), abs=2e-6
        )
        pixel = renderer.capture(state).frames["top"]["rgb"][24, 36]
        assert pixel[1] > 3 * max(int(pixel[0]), int(pixel[2]))
        with pytest.raises(ValueError):
            renderer.set_mesh_vertices("water", soup)
        with pytest.raises(ValueError):
            renderer.set_mesh_vertices("water", larger, [[0, 1, 9]])
    finally:
        renderer.close()


def test_dynamic_transmission_reveals_the_background_without_changing_geometry():
    import trimesh

    scene, state = camera_fixture()
    mesh = trimesh.creation.box(extents=[0.16, 0.16, 0.04])
    mesh.apply_translation([0, 0, 0.15])
    frames = []
    for transmission in (0, 1):
        visual = {
            "name": "water",
            "body": "board",
            "vertices": mesh.vertices,
            "triangles": mesh.faces,
            "material": {
                "base_color": [0.96, 0.99, 1.0],
                "roughness": 0.025,
                "metallic": 0,
                "ior": 1.333,
                "transmission": transmission,
                "opacity": 1,
                "max_bounces": 16,
            },
        }
        renderer = CameraRenderer(scene, list(state["bodies"]), deformables=[visual])
        try:
            frames.append(renderer.capture(state).frames["top"])
        finally:
            renderer.close()
    np.testing.assert_array_equal(frames[0]["depth"], frames[1]["depth"])
    colors = [
        frame["rgb"][22:26, 30:34].astype(float).mean(axis=(0, 1)) for frame in frames
    ]
    # The clear medium reveals the red board below its measured surface.
    assert colors[1][0] - colors[1][1] > colors[0][0] - colors[0][1] + 20


def test_plane_has_optical_depth_and_native_pbr_color():
    scene, state = camera_fixture()
    renderer = CameraRenderer(scene, list(state["bodies"]))
    try:
        frame = renderer.capture(state)
        depth = frame.frames["top"]["depth"]
        np.testing.assert_allclose(depth[8:40, 10:54], 1, atol=2e-6)
        assert depth[0, 0] == 0
        pixel = frame.frames["top"]["rgb"][24, 32]
        assert pixel[0] > 3 * max(int(pixel[1]), int(pixel[2]))
        # The external CUDA image must match Vulkan's direct CPU readback.
        np.testing.assert_array_equal(
            frame.frames["top"]["rgb"],
            renderer.rgb_renderer.renderer.readback_rgba()[..., :3],
        )
        np.testing.assert_allclose(
            frame.camera_matrices["top"], scene.cameras[0]["camera_to_world"], atol=1e-6
        )
        assert renderer.rgb_renderer.stats["output_frames"] == 1
        again = renderer.capture(state)
        assert renderer.rgb_renderer.stats["output_frames"] == 1
        np.testing.assert_array_equal(
            again.frames["top"]["rgb"], frame.frames["top"]["rgb"]
        )
        assert frame.time == again.time == 0 and frame.physics_frame == 0
        state.update(time=0.1, physics_frame=1)
        renderer.capture(state)
        assert renderer.rgb_renderer.stats["output_frames"] == 2
    finally:
        renderer.close()


def test_noncentral_intrinsics_have_the_declared_projected_edges():
    scene, state = camera_fixture()
    scene.cameras[0]["intrinsics"].update(fx=45, fy=55, cx=25, cy=20, skew=2)
    renderer = CameraRenderer(scene, list(state["bodies"]))
    try:
        depth = renderer.capture(state).frames["top"]["depth"]
        projection = renderer.rgb_renderer.renderer.capture_camera()[
            "projection_unjittered"
        ]
        # Native row-vector projection must retain skew and both focal lengths.
        assert projection[1, 0] == pytest.approx(-4 / 64)
        assert projection[0, 0] == pytest.approx(90 / 64)
        assert projection[1, 1] == pytest.approx(-110 / 48)
    finally:
        renderer.close()
    np.testing.assert_allclose(depth[8:30, 10:40], 1, atol=2e-6)
    assert depth[20, 45] == 0 and depth[20, 40] > 0


def test_inactive_geometry_disappears():
    scene, state = camera_fixture()
    state["bodies"]["board"]["active"] = False
    frame = capture(scene, state)
    assert not np.any(frame.frames["top"]["depth"]) and not np.any(
        frame.frames["top"]["rgb"]
    )


def test_texture_uv_orientation_and_colored_components(monkeypatch):
    image = Image.new("RGB", (64, 48))
    image.paste((255, 0, 0), (0, 0, 32, 24))  # image top-left: +x back, +y left
    image.paste((0, 255, 0), (32, 0, 64, 24))
    image.paste((0, 0, 255), (0, 24, 32, 48))
    monkeypatch.setattr(assets, "_asset_image", lambda path: image)
    scene, state = camera_fixture()
    scene.assets["board"]["texture"] = {"image": "test.png"}
    pixels = capture(scene, state).frames["top"]["rgb"]
    for y, x, channel in [(15, 20, 0), (15, 44, 1), (33, 20, 2)]:
        pixel = pixels[y, x].astype(float)
        assert pixel[channel] > 3 * np.max(np.delete(pixel, channel))
    # The black quadrant can reflect the lights in a PBR renderer.
    assert pixels[33, 44].mean() < pixels[15, 20].max() / 3

    del scene.assets["board"]["texture"]
    part = copy.deepcopy(scene.assets["board"]["visual"][0])
    part.update(size=[0.2, 0.2, 0.05], position=[0.2, 0, 0.02], color="#00ff00")
    scene.assets["board"]["visual"].append(part)
    pixels = capture(scene, state).frames["top"]["rgb"]
    for x, channel in [(44, 1), (20, 0)]:
        pixel = pixels[24, x].astype(float)
        assert pixel[channel] > 3 * np.max(np.delete(pixel, channel))


def test_normal_map_changes_shading_but_not_depth(monkeypatch):
    flat = np.full((48, 64, 3), [128, 128, 255], np.uint8)
    tilted = flat.copy()
    tilted[:, 32:] = [200, 128, 200]
    frames = []
    for normal in [flat, tilted]:
        images = {
            "base.png": Image.new("RGB", (64, 48), (200, 200, 200)),
            "n.png": Image.fromarray(normal),
        }
        monkeypatch.setattr(assets, "_asset_image", images.__getitem__)
        scene, state = camera_fixture()
        scene.assets["board"]["texture"] = {"image": "base.png", "normal_map": "n.png"}
        frames.append(capture(scene, state).frames["top"])
    np.testing.assert_array_equal(frames[0]["depth"], frames[1]["depth"])
    changed = np.any(frames[0]["rgb"] != frames[1]["rgb"], axis=2)
    assert changed[8:40, 40:54].all()
    # PBR indirect lighting and denoising can also change neighboring pixels.
    difference = np.abs(frames[0]["rgb"].astype(float) - frames[1]["rgb"])
    assert difference[8:40, 40:54].mean() > 5 * difference[8:40, 10:28].mean()


def test_mounts_follow_state_and_frames_keep_the_native_timestamp():
    scene, state = camera_fixture()
    mount = add_body(
        scene, "mount", primitive_asset("mount", [0.01] * 3, "#000000"), [0, 0, 0]
    )
    mount["visible"] = False
    state["bodies"]["mount"] = copy.deepcopy(mount)
    scene.cameras[0].update(
        mount_body="mount", mount_transform=scene.cameras[0]["camera_to_world"]
    )
    renderer = CameraRenderer(scene, list(state["bodies"]))
    try:
        before = renderer.capture(state)
        state["time"], state["physics_frame"] = 0.2, 7
        state["bodies"]["mount"]["position"][0] = 0.1
        after = renderer.capture(state)
        assert after.camera_matrices["top"][0][3] == pytest.approx(0.1)
        assert before.camera_matrices["top"][0][3] == 0
        assert after.time == 0.2 and after.physics_frame == 7
        assert after.frames["top"]["depth"][24, 54] == 0
        assert before.frames["top"]["depth"][24, 54] > 0
    finally:
        renderer.close()


@pytest.mark.parametrize("with_gbuffer", [True, False])
def test_interleaved_camera_history_matches_separate_views(monkeypatch, with_gbuffer):
    """Other cameras cannot contaminate RGB, rigid/deformable motion or warmup."""
    from sim_exam.core import policy_renderer

    # PolicyRenderer reads the switch per instance, so the batched path runs
    # here. The native renderer reads it once per process at start-up and
    # cannot be restarted in-process (a second init segfaults), so whether the
    # native side has descriptor reuse depends on which test started it.
    monkeypatch.setenv("VIBOT_FRAME_DESCRIPTOR_SETS", "1")
    monkeypatch.setattr(
        policy_renderer,
        "GBUFFER_CHANNELS",
        [*policy_renderer.GBUFFER_CHANNELS, "motion"],
    )
    scene, initial = camera_fixture()
    cameras = []
    for i, x in enumerate((-0.12, 0.0, 0.12)):
        camera = copy.deepcopy(scene.cameras[0])
        camera["id"] = f"view_{i}"
        camera["camera_to_world"][0][3] = x
        camera["intrinsics"]["fx"] += i * 3
        cameras.append(camera)
    vertices = np.array(
        [
            [-0.08, -0.08, 0.11],
            [0.08, -0.08, 0.11],
            [0.08, 0.08, 0.11],
            [-0.08, 0.08, 0.11],
        ],
        dtype=np.float32,
    )
    visual = dict(
        name="cloth",
        body="board",
        vertices=vertices,
        triangles=[[0, 1, 2], [0, 2, 3]],
        color=[0, 255, 0, 255],
    )

    def sequence(selected):
        scene.cameras = copy.deepcopy(selected)
        renderer = CameraRenderer(scene, list(initial["bodies"]), deformables=[visual])
        results = []
        channels = tuple(c["id"] for c in selected) if with_gbuffer else ()
        try:
            for frame in range(3):
                state = copy.deepcopy(initial)
                state["time"], state["physics_frame"] = frame * 0.04, frame * 40
                state["bodies"]["board"]["position"][0] += frame * 0.01
                renderer.set_mesh_vertices("cloth", vertices + [frame * 0.015, 0, 0])
                results.append(renderer.capture(state, gbuffer=channels))
                before = dict(renderer.rgb_renderer.stats)
                repeat = renderer.capture(state, gbuffer=channels)
                assert renderer.rgb_renderer.stats == before
                for camera in selected:
                    np.testing.assert_array_equal(
                        repeat.frames[camera["id"]]["rgb"],
                        results[-1].frames[camera["id"]]["rgb"],
                    )
            assert len(renderer.rgb_renderer.warmup) == len(selected)
            assert all(w["frames"] == 4 for w in renderer.rgb_renderer.warmup)
            assert renderer.rgb_renderer.stats["output_frames"] == 3 * len(selected)
            assert renderer.rgb_renderer.stats["path_samples"] == 12 * len(selected)
            assert renderer.rgb_renderer.stats["history_commits"] == 3 * len(selected)
            batched = "ticket_readback_seconds" in renderer.rgb_renderer.timings[-1]
            assert batched == (not with_gbuffer and len(selected) > 1)
            return results
        finally:
            renderer.close()

    mixed = sequence(cameras)
    for camera in cameras:
        independent = sequence([camera])
        for together, alone in zip(mixed, independent, strict=True):
            if with_gbuffer:
                for channel in policy_renderer.GBUFFER_CHANNELS:
                    np.testing.assert_array_equal(
                        together.frames[camera["id"]]["gbuffer"][channel],
                        alone.frames[camera["id"]]["gbuffer"][channel],
                        err_msg=f"{camera['id']} {channel} at {together.time}",
                    )
            for channel in ("rgb", "depth"):
                np.testing.assert_array_equal(
                    together.frames[camera["id"]][channel],
                    alone.frames[camera["id"]][channel],
                    err_msg=f"{camera['id']} {channel} at {together.time}",
                )
