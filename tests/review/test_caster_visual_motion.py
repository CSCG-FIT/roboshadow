"""Rolling cosmetics follow measured travel while preserving physical geometry."""

import copy

import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import visual_mesh
from sim_exam.core.visual_motion import VisualMotion, render_asset, rigid, visual_frames
from tests.scene_cache import generate_scene


def initial(scene):
    return {
        body["id"]: [*body["position"], *body["quaternion"]] for body in scene.bodies
    }


def test_one_circumference_rolls_one_turn_and_repeated_stops_do_not_spin():
    scene = generate_scene("D2", 1, 0)
    motion = VisualMotion(scene)
    measured = initial(scene)
    original = copy.deepcopy(measured)
    radius = motion.rigs["carrier"]["wheel_radius_m"]
    # Travel along the initial wheel heading; D2 now has a seeded carrier yaw.
    # A world-Y path would first swivel the casters and therefore is not a
    # pure one-circumference rolling test.
    axis = Rotation.from_quat(original["carrier"][3:]).apply([0, 1, 0])
    for distance in np.linspace(0, 2 * np.pi * radius, 101):
        measured["carrier"][:3] = (
            np.asarray(original["carrier"][:3]) + distance * axis
        ).tolist()
        derived = motion.update(measured)
    for _, heading, spin in motion.state.values():
        assert heading == pytest.approx(np.arctan2(axis[1], axis[0]))
        assert spin == pytest.approx(2 * np.pi)
    for _ in range(20):
        assert motion.update(measured) == derived
    assert measured["toy"] == original["toy"]
    assert not set(derived) & set(measured)


def test_reversing_and_turning_swivels_smoothly_without_moving_the_axle_off_ground():
    scene = generate_scene("D2", 1, 0)
    motion = VisualMotion(scene)
    measured = initial(scene)
    motion.update(measured)
    measured["carrier"][1] += 0.02
    motion.update(measured)
    measured["carrier"][1] -= 0.001
    motion.update(measured)
    headings = [heading for _, heading, _ in motion.state.values()]
    assert all(0 < abs(heading - np.pi / 2) < np.pi / 2 for heading in headings)
    for _ in range(40):
        measured["carrier"][0] += 0.001
        derived = motion.update(measured)
    for _, heading, _ in motion.state.values():
        assert abs(heading) < 0.1
    for label, position in derived.items():
        if label.endswith("/wheel"):
            assert position[2] == pytest.approx(measured["carrier"][2] - 0.05 + 0.011)


def test_turning_carrier_changes_each_caster_from_its_own_measured_pivot_travel():
    scene = generate_scene("D2", 1, 0)
    measured = initial(scene)
    motion = VisualMotion(scene)
    motion.update(measured)
    measured["carrier"][3:] = Rotation.from_euler("z", 0.4).as_quat().tolist()
    motion.update(measured)
    headings = [heading for _, heading, _ in motion.state.values()]
    assert np.ptp(headings) > 0.5


def test_frame_selection_keeps_all_motion_history_and_source_poses_untouched():
    scene = generate_scene("D2", 1, 0)
    frames = []
    for angle in np.linspace(0, 2 * np.pi, 101):
        measured = initial(scene)
        measured["carrier"][:2] = [0.3 + 0.04 * np.cos(angle), 0.04 * np.sin(angle)]
        frames.append(measured)
    original = copy.deepcopy(frames)
    derived, metadata = visual_frames(scene, frames)
    motion = VisualMotion(scene)
    for frame in frames:
        expected = motion.update(frame)
    assert derived[-1] == expected
    assert frames == original
    # Identical first/last root poses must retain the intervening wheel travel.
    assert derived[0] != derived[-1]
    assert metadata["physics_modified"] is False


def test_split_rig_reconstructs_the_static_cart_without_duplicate_wheels():
    scene = generate_scene("D2", 1, 0)
    measured = initial(scene)
    motion = VisualMotion(scene)
    asset = scene.assets["e1_carrier"]
    whole = visual_mesh(asset)
    whole.apply_transform(rigid(measured["carrier"]))
    parts = [visual_mesh(render_asset(asset))]
    parts[0].apply_transform(rigid(measured["carrier"]))
    derived = motion.update(measured)
    for label, part in motion.parts.items():
        mesh = visual_mesh(part)
        mesh.apply_transform(rigid(derived[label]))
        parts.append(mesh)
    assembled = trimesh.util.concatenate(parts)
    assert len(assembled.faces) == len(whole.faces)
    distances = cKDTree(whole.vertices).query(assembled.vertices)[0]
    assert distances.max() < 2e-8
