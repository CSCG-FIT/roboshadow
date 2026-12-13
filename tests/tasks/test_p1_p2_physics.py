"""Native Solver checks for robot contacts and generated solids."""

import json

import numpy as np
import pytest
import trimesh

from sim_exam.core.physics import (
    PhysicsEnvironment,
    _robot_builder,
    build_model,
    station_label,
)
from sim_exam.paths import asset_root
from tests.scene_cache import generate_scene


def test_robot_contact_override_preserves_the_other_arms_defaults():
    scene = generate_scene("example")
    baseline, _ = build_model(scene, "cpu")
    scene.robots[0]["contact"] = {"stiffness": 12345, "damping": 234}
    changed, _ = build_model(scene, "cpu")
    for side in ["left", "right"]:
        bodies = [
            i
            for i, name in enumerate(changed.body_label)
            if station_label(name).startswith(side + "/")
        ]
        shapes = np.isin(changed.shape_body.numpy(), bodies)
        assert shapes.any()
        if side == "left":
            np.testing.assert_array_equal(
                changed.shape_material_ke.numpy()[shapes], 12345
            )
            np.testing.assert_array_equal(
                changed.shape_material_kd.numpy()[shapes], 234
            )
        else:
            np.testing.assert_array_equal(
                changed.shape_material_ke.numpy()[shapes],
                baseline.shape_material_ke.numpy()[shapes],
            )
            np.testing.assert_array_equal(
                changed.shape_material_kd.numpy()[shapes],
                baseline.shape_material_kd.numpy()[shapes],
            )


def test_authored_inertia_scales_with_instance_mass_and_keeps_its_centroid():
    scene = generate_scene("P1", 2, 0, variant=0)
    body = next(b for b in scene.bodies if b["id"] == "dome")
    asset = scene.assets[body["asset_id"]]
    body["mass"] = 1.7 * asset["mass"]
    model, ids = build_model(scene, "cpu", robots=False)
    index = ids[body["id"]]
    np.testing.assert_allclose(
        model.body_com.numpy()[index], asset["center_of_mass"], atol=1e-9
    )
    np.testing.assert_allclose(
        model.body_inertia.numpy()[index],
        1.7 * np.asarray(asset["inertia"]),
        rtol=1e-6,
        atol=1e-12,
    )


def test_finger_contact_hulls_keep_the_original_gripping_surfaces():
    import xml.etree.ElementTree as ET

    from scipy.spatial.transform import Rotation

    robot = generate_scene("example").robots[0]
    builder = _robot_builder(json.dumps(robot, sort_keys=True))
    urdf = asset_root() / robot["urdf"]
    links = {link.get("name"): link for link in ET.parse(urdf).getroot().iter("link")}
    directions = np.random.default_rng(0).normal(size=(2048, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    for name in ("link7", "link8"):
        parts = links[name].findall("collision")
        assert len(parts) == 16
        for ordinal, part in enumerate(parts):
            original = trimesh.load(
                urdf.parent / part.find("geometry/mesh").get("filename")
            ).vertices
            origin = part.find("origin")
            original = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            ).apply(original) + np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            shape = builder.authored_collision_shapes[(name, ordinal)]
            collision = np.asarray(builder.shape_source[shape].vertices)
            collision = np.asarray(
                builder.shape_transform[shape][:3]
            ) + Rotation.from_quat(builder.shape_transform[shape][3:]).apply(collision)
            # Support distances test each V100 part's surface in many
            # directions, independent of hull vertex ordering; 20 um is well
            # below the tightest task clearance.
            np.testing.assert_allclose(
                (collision @ directions.T).max(axis=0),
                (original @ directions.T).max(axis=0),
                atol=2e-5,
            )


@pytest.mark.gpu
def test_p2_oversized_pieces_start_on_the_table_outside_the_sorter():
    scene = generate_scene("P2", 3, 0, variant=0)
    with PhysicsEnvironment(scene, device="cuda:0", robots=False) as env:
        state = env.step(0.3)
        assert state["mechanisms"]["sorter_contacts"]["oversized_attempts"] == []
        for body in scene.bodies:
            if "oversized" in body["tags"]:
                actual = state["bodies"][body["id"]]
                assert abs(actual["position"][2] - body["position"][2]) < 0.002
                assert np.linalg.norm(actual["linear_velocity"]) < 0.005
