"""Native cameras move/hide cosmetic caster parts with the measured parent."""

import copy

import numpy as np
import pytest

from sim_exam.core.cameras import CameraRenderer
from sim_exam.core.scene import camera_pose
from tests.scene_cache import generate_scene


@pytest.mark.render
@pytest.mark.gpu
def test_native_camera_animates_casters_without_mutating_physics_and_hides_all_parts():
    scene = generate_scene("D2", 1, 0)
    scene.bodies = [b for b in scene.bodies if b["id"] == "carrier"]
    scene.robots = []
    scene.cameras = [
        {
            "id": "detail",
            "width": 128,
            "height": 96,
            "camera_to_world": camera_pose([0.52, -0.25, 0.09], [0.3, 0, 0.023]),
            "mount_body": None,
            "mount_transform": None,
            "intrinsics": {"fx": 140, "fy": 140, "cx": 64, "cy": 48},
        }
    ]
    state = {
        "time": 0.0,
        "physics_frame": 0,
        "bodies": {"carrier": copy.deepcopy(scene.bodies[0])},
    }
    renderer = CameraRenderer(scene, ("carrier",))
    try:
        before = renderer.capture(state)
        poses = renderer.state.body_q.numpy().copy()
        state["bodies"]["carrier"]["position"][1] += 0.01
        state.update(time=0.1, physics_frame=1)
        measured = copy.deepcopy(state)
        after = renderer.capture(state)
        assert state == measured
        assert not np.array_equal(
            before.frames["detail"]["rgb"], after.frames["detail"]["rgb"]
        )
        wheel_index = renderer.body_ids["carrier/visual_caster_0/wheel"]
        assert not np.allclose(
            poses[wheel_index, 3:], renderer.state.body_q.numpy()[wheel_index, 3:]
        )
        state["bodies"]["carrier"]["active"] = False
        hidden = renderer.capture(state)
        assert np.count_nonzero(hidden.frames["detail"]["depth"]) == 0
    finally:
        renderer.close()
