"""The calibrated station keeps the source frames and closes on the wood."""

import importlib

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import visual_mesh
from sim_exam.core.scene import Scene
from sim_exam.core.station import add_station
from sim_exam.tasks import config, level_config
from sim_exam.tasks.common.real_replay import build, recording, rig_calibration

TASKS = [f"R{number}" for number in range(1, 10)]


def layout_for(task):
    package = importlib.import_module(f"sim_exam.tasks.{task.lower()}")
    return config.level_layout(config.load(package.__file__), 1)


def test_calibrated_plate_closes_on_wood_and_preserves_station_order():
    for task in TASKS:
        layout = layout_for(task)
        scene = build(task, layout, level_config(task, 1), 0, "test")
        source = recording(task)
        measured = rig_calibration()["mount_plate"]
        bodies = {body["id"]: body for body in scene.bodies}
        plate = bodies["mount_plate"]
        asset = scene.assets[plate["asset_id"]]
        size = np.asarray(measured["size_m"])
        rotation = Rotation.from_quat(plate["quaternion"])
        mesh = visual_mesh(asset)
        visual = rotation.apply(mesh.vertices) + plate["position"]
        corners = np.array(
            [[x, y, z] for x in [-1, 1] for y in [-1, 1] for z in [-1, 1]]
        )
        collision = rotation.apply(corners * size / 2) + plate["position"]
        assert asset["collision"] == [{"shape": "box", "size": size.tolist()}]
        # The original CAD has chamfers and open slots, so its rotated world
        # AABB need not equal the solid box AABB. Their nominal local extent
        # and mounting frame agree; neither claim equates their solid volumes.
        np.testing.assert_allclose(
            mesh.bounds,
            [-size / 2, size / 2],
            atol=2e-8,  # Original GLB vertices use float32.
            rtol=0,
        )
        assert collision[:, 2].min() == pytest.approx(source["tabletop_z_m"], abs=1e-12)
        assert collision[:, 2].max() == pytest.approx(
            source["tabletop_z_m"] + size[2], abs=1e-12
        )
        np.testing.assert_allclose(
            [visual[:, 2].min(), visual[:, 2].max()],
            [source["tabletop_z_m"], source["tabletop_z_m"] + size[2]],
            atol=2e-8,
            rtol=0,
        )
        wood = visual_mesh(scene.assets["table"]).bounds + bodies["table"]["position"]
        assert np.all(visual[:, :2] >= wood[0, :2])
        assert np.all(visual[:, :2] <= wood[1, :2])

        # The far edge lies on the measured line; the plate centres between the bases.
        far = rotation.apply(
            [[size[0] / 2, y, size[2] / 2] for y in [-size[1] / 2, size[1] / 2]]
        )
        far += plate["position"]
        point = np.asarray(measured["far_edge_point_m"])
        along = np.asarray(measured["far_edge_direction"])
        normal = np.array([-along[1], along[0]])
        np.testing.assert_allclose((far[:, :2] - point) @ normal, 0, atol=1e-9)
        middle = np.mean([r["position"][:2] for r in scene.robots], axis=0)
        assert (np.asarray(plate["position"][:2]) - middle) @ along == pytest.approx(
            0, abs=1e-9
        )
        assert np.all(far[:, 0] > plate["position"][0])

        plain = Scene(task, 1, 0, "test", "station", level_config(task, 1))
        add_station(plain)
        assert [b["id"] for b in scene.bodies[: len(plain.bodies)]] == [
            b["id"] for b in plain.bodies
        ]
        assert asset["color"] == plain.assets["mount_plate"]["color"]
        assert (
            asset["preserve_material"]
            == plain.assets["mount_plate"]["preserve_material"]
        )
        assert [
            {k: v for k, v in part.items() if k != "scale"} for part in asset["visual"]
        ] == plain.assets["mount_plate"]["visual"]
        underframe = bodies["table_underframe"]
        assert underframe["visible"] is False
        assert underframe["static"]
        assert scene.assets[underframe["asset_id"]]["collision"] == []
