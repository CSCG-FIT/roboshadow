"""Actuator limits: the real rig's V100 drives set every joint's effort limit."""

from sim_exam.core.physics import build_model
from sim_exam.core.station import real_rig
from tests.scene_cache import generate_scene


def robot_scene():
    scene = generate_scene("D1", 1, 0)
    scene.bodies = []
    scene.assets = {}
    scene.robots = scene.robots[:1]
    return scene


def test_v100_drives_set_the_effort_limits():
    model, _ = build_model(robot_scene(), "cpu", solver="mujoco")
    limits = model.joint_effort_limit.numpy()
    starts = model.joint_qd_start.numpy()
    efforts = {
        name.rsplit("/", 1)[-1]: limits[starts[index]]
        for index, name in enumerate(model.joint_label)
    }
    drives = real_rig()["robots"]["left"]["joint_actuation"]
    assert [efforts[f"joint{i}"] for i in range(1, 9)] == [
        drives[f"joint{i}"]["effort_limit"] for i in range(1, 9)
    ]
