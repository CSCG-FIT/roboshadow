"""Imported tip registration and the actual open holder cavity."""

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import geometry_mesh, visual_mesh
from tests.scene_cache import generate_scene


def test_imported_brush_tip_and_inverted_holder_placement():
    scene = generate_scene("S2", 2, 0)
    bodies = {b["id"]: b for b in scene.bodies}
    brush = scene.assets[bodies["brush"]["asset_id"]]
    mesh = visual_mesh(brush)
    tip = np.array(brush["tool_tip_m"])
    points = mesh.vertices[mesh.vertices[:, 2] < mesh.bounds[0, 2] + 0.0005]
    assert np.linalg.norm(points.mean(axis=0) - tip) < 0.001
    assert np.isclose(mesh.extents[2], brush["size"][2])
    orientation = Rotation.from_quat(bodies["brush"]["quaternion"])
    world_tip = orientation.apply(tip) + bodies["brush"]["position"]
    assert world_tip[2] > bodies["brush"]["position"][2] + 0.09
    holder = scene.assets[bodies["brush_holder"]["asset_id"]]
    top = bodies["brush_holder"]["position"][2] + holder["size"][2] / 2
    assert world_tip[2] > top
    tail = orientation.apply([0, 0, 0.1]) + bodies["brush"]["position"]
    assert tail[2] < top


def test_holder_collision_has_open_cavity_and_supporting_bottom():
    scene = generate_scene("S2", 2, 0)
    asset = scene.assets["wood_brush_holder"]
    hulls = [
        ConvexHull(geometry_mesh(part).vertices).equations
        for part in asset["collision"]
    ]

    def inside(point):
        return any(np.max(eq @ np.r_[point, 1]) <= 1e-8 for eq in hulls)

    for height in [-0.020, 0.0, 0.028]:
        assert not inside([0, 0, height])
        assert inside([0.023, 0, height])
    assert inside([0, 0, -0.028])
