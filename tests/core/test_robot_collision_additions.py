"""The complete physics model must retain the hardware passed to robot builders."""

import newton
import warp as wp

from sim_exam.core.physics import build_model, station_label
from tests.scene_cache import generate_scene


def test_final_model_preserves_camera_collisions_and_adds_no_finger_pads():
    scene = generate_scene("example")
    scene.bodies, scene.assets = [], {}
    with wp.ScopedDevice("cpu"):
        model, _ = build_model(scene, "cpu", solver="mujoco")
    labels = [station_label(label) for label in model.body_label]
    shape_body, shape_flags = model.shape_body.numpy(), model.shape_flags.numpy()
    for robot in scene.robots:
        side = robot["id"]
        assert set(robot["collision_additions"]) == {"link6"}
        hardware = [
            i
            for i, label in enumerate(model.shape_label)
            if "/hardware/" in label and labels[shape_body[i]].startswith(side + "/")
        ]
        assert len(hardware) == len(robot["collision_additions"]["link6"])
        assert all(shape_flags[i] & newton.ShapeFlags.COLLIDE_SHAPES for i in hardware)
        # The V100 sponge is drawn, not simulated: no shape on either finger.
        fingers = {labels.index(f"{side}/link7"), labels.index(f"{side}/link8")}
        assert not any(shape_body[i] in fingers for i in hardware)
