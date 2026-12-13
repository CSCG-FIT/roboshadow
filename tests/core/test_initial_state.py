"""Authored dynamic initial conditions survive model construction and FK."""

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.physics import build_model, station_label
from tests.scene_cache import generate_scene


def test_free_body_initial_velocity_is_world_com_twist():
    import newton

    scene = generate_scene("example", 1, 0)
    cube = next(body for body in scene.bodies if body["id"] == "cube")
    cube["quaternion"] = Rotation.from_euler("xyz", [0.2, -0.3, 0.4]).as_quat().tolist()
    cube["center_of_mass"] = [0.012, -0.007, 0.005]
    cube["linear_velocity"] = [0.1, -0.2, 0.3]
    cube["angular_velocity"] = [0.4, -0.5, 0.6]
    model, ids = build_model(scene, "cpu", robots=False)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    np.testing.assert_allclose(
        state.body_qd.numpy()[ids["cube"]],
        [*cube["linear_velocity"], *cube["angular_velocity"]],
        atol=1e-7,
    )
    np.testing.assert_allclose(
        state.body_q.numpy()[ids["cube"]],
        [*cube["position"], *cube["quaternion"]],
        atol=1e-7,
    )


def test_robot_initial_fingers_and_joint_velocities_are_independent():
    scene = generate_scene("example", 1, 0)
    robot = scene.robots[0]
    robot["joints"].update(joint7=0.018, joint8=-0.015)
    robot["gripper_opening"] = 0.033
    velocities = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.003, -0.007]
    robot["joint_velocities"] = {
        f"joint{number}": value for number, value in enumerate(velocities, 1)
    }
    model, _ = build_model(scene, "cpu")
    names = {station_label(label): i for i, label in enumerate(model.joint_label)}
    indices = [names[f"left/joint{number}"] for number in range(1, 9)]
    qids = model.joint_q_start.numpy()[indices]
    vids = model.joint_qd_start.numpy()[indices]
    np.testing.assert_allclose(model.joint_q.numpy()[qids][-2:], [0.018, -0.015])
    np.testing.assert_allclose(model.joint_qd.numpy()[vids], velocities)
