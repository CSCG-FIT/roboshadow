"""T2 porcelain teaware import, collision cavities and embedded tea-bag visual."""

import hashlib

import numpy as np
import pytest
import trimesh
from scipy.spatial import ConvexHull

from sim_exam.core.fluid_volume import inside
from sim_exam.paths import asset_root
from sim_exam.tasks.t2 import teabag_visual
from sim_exam.tasks.t2.teaware import FOLDER, catalog, teacup_asset
from tests.scene_cache import generate_scene


def test_teaware_files_match_manifest_and_keep_attribution():
    info = catalog()
    for name, entry in info["files"].items():
        data = (asset_root() / FOLDER / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
    assert info["source"]["license"].startswith("CC-BY-4.0")
    assert "Sami Ullah" in (asset_root() / FOLDER / "ATTRIBUTION.md").read_text()
    # Real teaware proportions, not the source's 1/3-scale units.
    assert info["teacup"]["size_m"][1] == pytest.approx(0.073, abs=5e-4)
    assert 80 < info["teacup"]["capacity_ml"] < 100


def test_teacup_cavity_stays_open_for_bag_and_water():
    asset = teacup_asset("test")
    profile = np.asarray(asset["cavity_profile"])
    probes = [
        [0, 0, z] for z in np.linspace(profile[0, 0] + 0.002, profile[-1, 0], 8)
    ] + [[0.02, 0, 0.0], [-0.02, 0.01, 0.01]]
    assert inside(np.asarray(probes), profile).all()
    for part in asset["collision"]:
        equations = ConvexHull(np.asarray(part["vertices"])).equations
        for probe in probes:
            assert np.max(equations @ np.r_[probe, 1]) > -1e-9


def test_t2_scenes_use_teaware_and_saucer_targets():
    for level in [1, 2, 3]:
        scene = generate_scene("T2", level, variant=0)
        ids = {b["id"] for b in scene.bodies}
        assert {"cup", "saucer_0", "saucer_1"} <= ids
        assert "coaster_0" not in ids
        assert ("kettle" in ids) == (level == 3)
        assert "teapot" not in ids
        for goal in scene.goals:
            target = goal["targets"][-1]["position"]
            saucer = next(
                b for b in scene.bodies if b["id"] == f"saucer_{goal['id'][-1]}"
            )
            assert (
                np.linalg.norm(np.subtract(target[:2], saucer["position"][:2])) < 1e-9
            )
            assert target[2] > saucer["position"][2]


@pytest.mark.parametrize("level", [1, 2, 3])
def test_saucer_names_match_their_layout_on_both_sides(level):
    # The instructions name saucer 0 "nearer to you, farther out to the side"
    # and saucer 1 the other one; that must hold for every seed and swap.
    sides = set()
    for seed in range(16):
        scene = generate_scene("T2", level, seed, variant=0)
        bodies = {b["id"]: b for b in scene.bodies}
        near = np.asarray(bodies["saucer_0"]["position"][:2])
        far = np.asarray(bodies["saucer_1"]["position"][:2])
        assert near[0] < far[0] and abs(near[1]) > abs(far[1])
        assert np.sign(near[1]) == np.sign(far[1])
        side = "left" if near[1] > 0 else "right"
        sides.add(side)
        assert f"two saucers on your {side}" in " ".join(
            scene.goal["instruction"].split()
        )
    assert sides == ({"right"} if level == 3 else {"left", "right"})


def test_teacup_has_no_collision_cap_or_convex_fill_across_its_mouth():
    asset = teacup_asset("test")
    profile = np.asarray(asset["cavity_profile"])
    probes = []
    # Audit the finger insertion corridor from the authored rim grasp height
    # through and above the mouth. The rounded floor is a coarse piecewise
    # convex approximation; it is checked separately by the bag/water probes.
    grip_z = asset["grasp_sites"][0]["position"][2]
    for z in np.linspace(grip_z, asset["functional_parts"]["rim_m"] + 0.005, 24):
        radius = (
            np.interp(z, profile[:, 0], profile[:, 1]) * np.cos(np.pi / 24) - 0.0005
        )
        for r in (0, radius * 0.5, radius):
            for angle in np.linspace(0, 2 * np.pi, 48, endpoint=False):
                probes.append([r * np.cos(angle), r * np.sin(angle), z])
    probes = np.asarray(probes)
    for part in asset["collision"]:
        equations = ConvexHull(np.asarray(part["vertices"])).equations
        occupied = np.all(probes @ equations[:, :3].T + equations[:, 3] < -1e-9, axis=1)
        assert not occupied.any()


def test_tea_bag_visual_follows_the_fem_grid_exactly():
    vertices, triangles, uv = teabag_visual.bag_surface()
    mesh = trimesh.Trimesh(vertices, triangles, process=False)
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    assert uv.min() >= 0 and uv.max() <= 1
    # The visual stays inside the 24 x 8 x 32 mm physical bag.
    assert vertices.min() >= -1e-9
    assert np.all(vertices.max(axis=0) <= teabag_visual.SIZE_M + 1e-9)
    origin = np.array([0.2, 0.1, 0.05])
    rest = teabag_visual._grid_nodes()[::-1] + origin  # arbitrary node order
    embedded = teabag_visual.embedding(vertices, rest, origin)
    np.testing.assert_allclose(
        teabag_visual.deform(rest, embedded), vertices + origin, atol=1e-12
    )
    # A rigid motion of the measured nodes moves the visual rigidly.
    rotation = trimesh.transformations.rotation_matrix(0.4, [0, 1, 1])[:3, :3]
    moved = rest @ rotation.T + [0.01, 0.0, 0.02]
    expected = (vertices + origin) @ rotation.T + [0.01, 0.0, 0.02]
    np.testing.assert_allclose(
        teabag_visual.deform(moved, embedded), expected, atol=1e-12
    )
    with pytest.raises(ValueError):
        teabag_visual.embedding(vertices, rest[:-1], origin)


@pytest.mark.parametrize("level", [1, 2, 3])
def test_diagonal_rim_contacts_are_inside_real_hollow_cup_wall(level):
    scene = generate_scene("T2", level, 7, variant=1)
    cup = scene.assets[next(b["asset_id"] for b in scene.bodies if b["id"] == "cup")]
    diagonal = [
        site
        for site in cup["grasp_sites"]
        if site["name"].startswith("rim_angle_")
        and not site["name"].endswith("_higher")
    ]
    assert len(diagonal) == 16
    planes = [
        ConvexHull(np.asarray(part["vertices"])).equations for part in cup["collision"]
    ]
    for site in diagonal:
        point = np.r_[site["position"], 1]
        assert any(np.max(equations @ point) < 0 for equations in planes)
        assert np.dot(site["position"][:2], site["closing_axis"][:2]) > 0
        assert site["width_m"] < site["opening_m"] <= 0.07


def test_cabinet_and_stand_visuals_stay_within_their_collision():
    from sim_exam.core.assets import visual_mesh

    scene = generate_scene("T2", 2, variant=0)
    for body in ["tea_cabinet", "tea_door", "teabag_box"]:
        asset = scene.assets[
            next(b["asset_id"] for b in scene.bodies if b["id"] == body)
        ]
        assert asset["visual"][0]["path"].endswith(".glb")
        bounds = visual_mesh(asset).bounds
        boxes = [p for p in asset["collision"] if p["shape"] == "box"]
        low = np.min(
            [np.subtract(p["position"], np.divide(p["size"], 2)) for p in boxes], 0
        )
        high = np.max(
            [np.add(p["position"], np.divide(p["size"], 2)) for p in boxes], 0
        )
        if body == "teabag_box":  # round cup around the 16 flat staves
            low, high = low - 0.001, high + 0.001
        # Hinge knuckles sit on the pin line, 5 mm proud of the slab edge.
        slack = 0.006 if body == "tea_door" else 1e-6
        assert np.all(bounds[0] >= low - slack) and np.all(bounds[1] <= high + slack)
