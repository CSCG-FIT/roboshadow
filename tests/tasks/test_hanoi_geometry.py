"""Hanoi locations require a finite shaft inside the real compound-ring hole."""

import copy
import json
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from sim_exam.core.scene import Scene
from sim_exam.paths import REPO_ROOT
from sim_exam.tasks.common.real_replay import recording, teleop
from sim_exam.tasks.r8.geometry import HanoiGeometry


def ring_parts(inner_apothem=0.012, height=0.016):
    parts = []
    inner_radius = inner_apothem / np.cos(np.pi / 6)
    for index in range(6):
        angles = np.arange(index, index + 2) * np.pi / 3
        corners = np.vstack(
            [
                radius * np.column_stack((np.cos(angles), np.sin(angles)))
                for radius in (inner_radius, 0.03)
            ]
        )
        vertices = np.vstack(
            [np.column_stack((corners, np.full(4, z))) for z in (0, height)]
        )
        parts.append(
            dict(
                shape="convex",
                vertices=vertices.tolist(),
                faces=ConvexHull(vertices).simplices.tolist(),
            )
        )
    return parts


def scene_with_holes():
    pegs, rings = ["peg1", "peg2", "peg3"], ["blue", "red", "black"]
    scene = Scene(
        "R8",
        1,
        0,
        "test",
        "Hanoi geometry",
        {"params": {"hanoi_rules": {"contact_tolerance_m": 0.0002}}},
        goals=[{"hanoi": {"pegs": pegs, "rings": rings}}],
    )
    scene.assets["peg"] = dict(
        collision=[
            dict(shape="cylinder", size=[0.06, 0.06, 0.006], position=[0, 0, 0.003]),
            dict(shape="cylinder", size=[0.006, 0.006, 0.094], position=[0, 0, 0.053]),
        ]
    )
    scene.assets["ring"] = dict(collision=ring_parts())
    for index, name in enumerate(pegs):
        scene.bodies.append(
            dict(
                id=name,
                asset_id="peg",
                position=[0.2 * index, 0, 0],
                quaternion=[0, 0, 0, 1],
            )
        )
    for index, name in enumerate(rings):
        scene.bodies.append(
            dict(
                id=name,
                asset_id="ring",
                position=[0, 0, 0.006 + index * 0.016],
                quaternion=[0, 0, 0, 1],
            )
        )
    return scene


def measured(scene):
    return {"bodies": {body["id"]: copy.deepcopy(body) for body in scene.bodies}}


def test_compound_holes_accept_the_tower_without_filling_the_holes_or_mutating_inputs():
    scene = scene_with_holes()
    state = measured(scene)
    before_scene, before_state = scene.to_dict(), copy.deepcopy(state)
    geometry = HanoiGeometry(scene)

    assert geometry.locations(state) == dict.fromkeys(("blue", "red", "black"), "peg1")
    assert geometry.pegs["peg1"].radius == pytest.approx(0.003)
    assert geometry.pegs["peg1"].bounds == pytest.approx((0.006, 0.1))
    assert geometry.pegs["peg1"].base_top == pytest.approx(0.006)
    assert geometry.pegs["peg1"].base_bottom == pytest.approx(0)
    assert len(geometry.rings["blue"].hole_planes) == 6
    assert geometry.rings["blue"].z_bounds == pytest.approx((0, 0.016))
    assert geometry.ring_projected_height(state, "red", "peg1") == pytest.approx(
        (0.022, 0.038)
    )
    assert scene.to_dict() == before_scene
    assert state == before_state
    with pytest.raises(TypeError):
        geometry.pegs["other"] = geometry.pegs["peg1"]
    with pytest.raises(FrozenInstanceError):
        geometry.pegs["peg1"].radius = 0


@pytest.mark.parametrize(
    "offset,expected",
    [
        ([0, 0.00919, 0], "peg1"),
        ([0, 0.00921, 0], None),
        ([0, 0.01, 0], None),
        ([0.05, 0, 0], None),
        # A landing ring penetrates the solid base for a contact frame; the
        # base stops it, so it is still threaded (R8 false violations).
        ([0, 0, -0.001], "peg1"),
        ([0, 0, -0.006], "peg1"),
        ([0, 0, -0.0063], None),  # Through the base's underside.
        ([0, 0, 0.086], None),  # The tip is inside the thickness, not through it.
        ([0, 0, 0.11], None),
        ([0, 0, -0.03], None),
    ],
)
def test_locations_require_the_whole_finite_shaft_section_and_only_contact_slop(
    offset, expected
):
    scene = scene_with_holes()
    state = measured(scene)
    state["bodies"]["blue"]["position"] = (
        np.asarray(state["bodies"]["blue"]["position"]) + offset
    ).tolist()
    assert HanoiGeometry(scene).locations(state)["blue"] == expected


@pytest.mark.parametrize(
    "angle,expected", [(20, "peg1"), (28, "peg1"), (29, None), (35, None), (90, None)]
)
def test_tilted_hole_checks_the_complete_thickness_and_elliptical_shaft_section(
    angle, expected
):
    scene = scene_with_holes()
    state = measured(scene)
    state["bodies"]["blue"]["position"][2] = 0.03
    # The axis goes through the ring's local origin for all angles. A test
    # using that point alone would miss the wall reached through its depth.
    state["bodies"]["blue"]["quaternion"] = (
        Rotation.from_euler("x", angle, degrees=True).as_quat().tolist()
    )
    assert HanoiGeometry(scene).locations(state)["blue"] == expected


def test_locations_and_axial_bounds_are_invariant_under_a_common_rigid_transform():
    scene = scene_with_holes()
    state = measured(scene)
    rotation = Rotation.from_euler("xyz", [0.45, -0.7, 1.2])
    translation = np.array([1.5, -3.4, 0.7])
    for body in state["bodies"].values():
        body["position"] = (rotation.apply(body["position"]) + translation).tolist()
        body["quaternion"] = (
            (rotation * Rotation.from_quat(body["quaternion"])).as_quat().tolist()
        )
    geometry = HanoiGeometry(scene)
    assert geometry.locations(state) == dict.fromkeys(("blue", "red", "black"), "peg1")
    assert geometry.ring_projected_height(state, "black", "peg1") == pytest.approx(
        (0.038, 0.054), abs=1e-14
    )


def test_native_cylinder_part_transform_is_used_for_the_actual_shaft_axis():
    scene = scene_with_holes()
    rotation = Rotation.from_euler("xyz", [0.3, -0.2, 0.5])
    translation = np.array([0.013, -0.024, 0.031])
    for part in scene.assets["peg"]["collision"]:
        part["position"] = (rotation.apply(part["position"]) + translation).tolist()
        part["quaternion"] = rotation.as_quat().tolist()
    for name in ("blue", "red", "black"):
        body = next(body for body in scene.bodies if body["id"] == name)
        body["position"] = (rotation.apply(body["position"]) + translation).tolist()
        body["quaternion"] = rotation.as_quat().tolist()
    geometry = HanoiGeometry(scene)
    assert geometry.locations(measured(scene)) == dict.fromkeys(
        ("blue", "red", "black"), "peg1"
    )
    axis = rotation.apply([0, 0, 1])
    np.testing.assert_allclose(geometry.pegs["peg1"].axis, axis, atol=1e-14, rtol=0)
    assert geometry.pegs["peg1"].base_top == pytest.approx(axis @ translation + 0.006)


def test_ambiguous_multiple_shafts_are_not_assigned_to_an_arbitrary_peg():
    scene = scene_with_holes()
    state = measured(scene)
    state["bodies"]["peg2"] = copy.deepcopy(state["bodies"]["peg1"])
    assert HanoiGeometry(scene).locations(state) == dict.fromkeys(
        ("blue", "red", "black"), None
    )


def test_incomplete_compounds_cannot_be_treated_as_native_six_wall_holes():
    scene = scene_with_holes()
    scene.assets["ring"]["collision"].pop()
    with pytest.raises(ValueError, match="six separate native convex walls"):
        HanoiGeometry(scene)


def published_scene():
    """R8's imported objects at their recorded initial poses."""
    scene = scene_with_holes()
    objects = recording("R8")["objects"]
    scene.assets = {body["id"]: {"collision": body["collision"]} for body in objects}
    scene.bodies = [
        dict(
            id=body["id"],
            asset_id=body["id"],
            position=body["position"],
            quaternion=body["quaternion"],
        )
        for body in objects
    ]
    return scene


def test_published_native_six_wall_rings_are_threaded_on_the_recorded_source_peg():
    scene = published_scene()
    geometry = HanoiGeometry(scene)
    assert geometry.locations(measured(scene)) == dict.fromkeys(
        ("blue", "red", "black"), "peg1"
    )


def test_published_rings_and_pegs_have_the_measured_sizes_and_stack_on_them():
    """The operator's measurements (scripts/assets/r8-hanoi-measured.json)."""
    recipe = json.loads(
        (REPO_ROOT / "scripts/assets/r8-hanoi-measured.json").read_text()
    )
    geometry = HanoiGeometry(published_scene())
    sizes = {body["id"]: body["size"] for body in recording("R8")["objects"]}
    for name, ring in recipe["rings"].items():
        # The delivered wall vertices scatter by tens of nanometres.
        hole = [2 * plane[2] for plane in geometry.rings[name].hole_planes]
        assert hole == pytest.approx(
            [ring["across_flats_m"] - 2 * ring["wall_m"]] * 6, abs=1e-7
        )
        assert sizes[name][1:] == pytest.approx(
            [ring["across_flats_m"], ring["height_m"]], abs=1e-7
        )
    for name in recipe["pegs"]["ids"]:
        assert geometry.pegs[name].bounds[1] == pytest.approx(
            recipe["pegs"]["height_m"], abs=1e-9
        )
    # Both recorded towers stand ring on ring at the measured heights.
    reference = teleop("R8")
    final = dict(
        zip(
            (str(name) for name in reference["reference_bodies"]),
            reference["reference_poses"][-1],
        )
    )
    initial = {body["id"]: body["position"] for body in recording("R8")["objects"]}
    for poses in (initial, final):
        tower = sorted(recipe["rings"], key=lambda name: poses[name][2])
        assert np.diff([poses[name][2] for name in tower]) == pytest.approx(
            [recipe["rings"][name]["height_m"] for name in tower[:-1]], abs=1e-5
        )
