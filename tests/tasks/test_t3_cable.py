"""Continuous flat jacket, deformable front section and measured visual evidence."""

import copy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import geometry_mesh, visual_mesh
from sim_exam.core.vulkan import shaded_glb
from sim_exam.review.soft_visuals import measured_scene, soft_string_tubes
from sim_exam.tasks.t3 import geometry
from sim_exam.tasks.t3.cable_geometry import (
    LANE_COUNT,
    rest_sections,
    ribbon_surface,
    root_section,
    specification,
)
from tests.scene_cache import generate_scene


def test_original_flat_section_continues_at_head_without_exposed_rigid_cable():
    spec = specification()
    assert spec["width_m"] == pytest.approx(0.0088)
    assert spec["thickness_m"] == pytest.approx(0.0025)
    rear = spec["root_local_m"][0]
    for part in geometry.plug_parts():
        assert geometry_mesh(part).vertices[:, 0].max() <= rear + 1e-6
    scene = generate_scene("T3", 2, variant=0)
    preview = next(b for b in scene.bodies if b["id"] == "flat_cable_preview")
    assert scene.assets[preview["asset_id"]]["collision"] == []
    assert "initial_state_only" in preview["tags"]


def test_stadium_surface_dimensions_caps_and_twisted_material_orientation():
    spec = specification()
    root = root_section(spec)
    straight = np.array([root, root + [0.01, 0, 0], root + [0.02, 0, 0]])
    vertices, faces, normals = ribbon_surface(straight, spec["thickness_m"])
    assert np.ptp(vertices[:, 1]) == pytest.approx(spec["width_m"])
    assert np.ptp(vertices[:, 2]) == pytest.approx(spec["thickness_m"])
    assert np.linalg.norm(normals, axis=1) == pytest.approx(1, abs=1e-6)
    # The explicit topology is closed even though caps have separate normals.
    import trimesh

    mesh = trimesh.Trimesh(vertices, faces, process=True)
    assert mesh.is_watertight and mesh.is_winding_consistent
    assert mesh.volume > 0
    rotation = Rotation.from_euler("x", 90, degrees=True)
    rotated = rotation.apply(straight.reshape(-1, 3)).reshape(-1, LANE_COUNT, 3)
    turned, turned_faces, _ = ribbon_surface(rotated, spec["thickness_m"])
    np.testing.assert_array_equal(faces, turned_faces)
    np.testing.assert_allclose(turned, rotation.apply(vertices), atol=1e-8)
    assert np.ptp(turned[:, 2]) == pytest.approx(spec["width_m"])


def feedback(scene):
    spec = scene.metadata["soft_cable"]
    plug = next(b for b in scene.bodies if b["id"] == "plug")
    root = (
        Rotation.from_quat(plug["quaternion"]).apply(root_section(spec))
        + plug["position"]
    )
    end = next(b for b in scene.bodies if b["id"] == "cable_end_plug")
    tip = (
        Rotation.from_quat(end["quaternion"]).apply(root_section(spec)[::-1])
        + end["position"]
    )
    return {
        "soft_cable": {
            "schema": "f2.flat-cable.v4",
            "section_positions": spec["rest_sections"],
            "root_positions": root.tolist(),
            "tip_positions": tip.tolist(),
            "thickness_m": spec["thickness_m"],
            "color_srgb": spec["color_srgb"],
        }
    }


def test_measured_surface_includes_root_and_follows_front_segment_deformation():
    scene = generate_scene("T3", 2, variant=0)
    state = feedback(scene)
    before, faces, _, _, _ = soft_string_tubes(state)["soft_cable"]
    changed = copy.deepcopy(state)
    # Bend only the first 30 mm; the rear cable and head remain at their measured poses.
    points = np.array(changed["soft_cable"]["section_positions"])
    points[1:7, :, 2] += 0.006
    changed["soft_cable"]["section_positions"] = points.tolist()
    after, changed_faces, _, _, _ = soft_string_tubes(changed)["soft_cable"]
    np.testing.assert_array_equal(faces, changed_faces)
    assert np.max(np.linalg.norm(after - before, axis=1)) > 0.005
    # The first ring is at the head outlet, not at the first free particle.
    np.testing.assert_allclose(
        before[:18].mean(axis=0),
        np.mean(state["soft_cable"]["root_positions"], axis=0),
        atol=1e-7,
    )


def test_offline_render_replaces_initial_shape_and_requires_measured_cable():
    scene = generate_scene("T3", 2, variant=0)
    rendered = measured_scene(scene, feedback(scene))
    assert not any("initial_state_only" in b["tags"] for b in rendered.bodies)
    assert any(b["id"] == "flat_cable_preview" for b in scene.bodies)
    with pytest.raises(ValueError, match="measured surface"):
        measured_scene(scene, {})
    with pytest.raises(ValueError, match="measured surface"):
        measured_scene(
            scene, {"soft_cable": {"node_positions": [[0, 0, 0], [1, 0, 0]]}}
        )


def test_authored_rest_sections_are_saved_and_do_not_follow_replayed_head():
    scene = generate_scene("T3", 2, variant=0)
    plug = next(b for b in scene.bodies if b["id"] == "plug")
    end = next(b for b in scene.bodies if b["id"] == "cable_end_plug")
    rest = np.asarray(scene.metadata["soft_cable"]["rest_sections"])
    np.testing.assert_allclose(
        rest,
        rest_sections(
            plug, scene.metadata["cable_rest_z"], scene.metadata["soft_cable"], end
        ),
    )
    plug["position"][0] += 0.2
    from sim_exam.tasks.t3.cable import SoftCable

    cable = SoftCable(scene)
    np.testing.assert_array_equal(cable.spec["rest_sections"], rest)


def test_fixed_network_end_stays_connected_in_both_preview_modes():
    scene = generate_scene("T3", 2, variant=0)
    bodies = {b["id"]: b for b in scene.bodies}
    tail = bodies["cable_end_plug"]
    assert tail["static"] and not bodies["plug"]["static"]
    assert bodies["fixed_switch"]["static"] and not bodies["socket"]["static"]
    assert bodies["fixed_switch"]["asset_id"] == bodies["socket"]["asset_id"]
    assert tail["asset_id"] == bodies["plug"]["asset_id"]
    assert scene.assets[tail["asset_id"]]["collision"]
    from sim_exam.tasks.t3.cable_geometry import preview_geometry

    for head, end in [(bodies["plug"], tail)] + [
        (
            g["targets"][0],
            next(t for t in g["targets"] if t["body"] == "cable_end_plug"),
        )
        for g in scene.goals
    ]:
        spec = scene.metadata["soft_cable"]
        sections, _, tip, _, _, _, _ = preview_geometry(
            head, scene.metadata["cable_rest_z"], spec, tail
        )
        actual = (
            Rotation.from_quat(end["quaternion"]).apply(root_section(spec)[::-1])
            + end["position"]
        )
        np.testing.assert_allclose(tip, actual, atol=1e-8)
        np.testing.assert_allclose(end["position"], tail["position"], atol=1e-8)
        assert np.linalg.norm(
            tip.mean(axis=0) - sections[-1].mean(axis=0)
        ) == pytest.approx(0.0015, abs=1e-6)
        centerline = np.vstack(
            [
                Rotation.from_quat(head["quaternion"]).apply(spec["root_local_m"])
                + head["position"],
                sections.mean(axis=1),
                tip.mean(axis=0),
            ]
        )
        # Chord sampling at 5 mm slightly shortens the curved goal illustration.
        assert np.linalg.norm(
            np.diff(centerline, axis=0), axis=1
        ).sum() == pytest.approx(0.8, abs=0.001)
        assert len(sections) == 161

    for device, head, port in [(bodies["fixed_switch"], tail, geometry.PORT_OFFSET)] + [
        (
            next(t for t in g["targets"] if t["body"] == "socket"),
            g["targets"][0],
            g["targets"][0]["port_offset"],
        )
        for g in scene.goals
    ]:
        rotation = Rotation.from_quat(device["quaternion"])
        relative = rotation.inv().apply(
            np.subtract(head["position"], device["position"])
        )
        np.testing.assert_allclose(
            relative, np.add(port, [geometry.MATED_X, 0, 0]), atol=1e-8
        )
        keyed = rotation * Rotation.from_quat(geometry.PLUG_IN_JACK_ROTATION)
        assert (keyed.inv() * Rotation.from_quat(head["quaternion"])).magnitude() < 1e-8


def test_export_separates_clear_plastic_gold_contacts_and_textured_pvc():
    import json
    import struct

    scene = generate_scene("T3", 2, variant=0)

    def gltf(asset):
        data = shaded_glb(visual_mesh(asset))
        size = struct.unpack_from("<I", data, 12)[0]
        return json.loads(data[20 : 20 + size])

    plug = next(b for b in scene.bodies if b["id"] == "plug")
    materials = {
        m["name"]: m for m in gltf(scene.assets[plug["asset_id"]])["materials"]
    }
    clear = materials["rj45_clear"]
    assert clear["extensions"]["KHR_materials_transmission"]["transmissionFactor"] > 0.9
    assert clear["pbrMetallicRoughness"]["roughnessFactor"] < 0.1
    metal = materials["rj45_gold_contacts"]
    assert metal["pbrMetallicRoughness"]["metallicFactor"] > 0.8
    assert "KHR_materials_transmission" not in metal.get("extensions", {})
    pvc = gltf(scene.assets["f2-flat-cable-preview"])["materials"][0]
    assert "normalTexture" in pvc
    assert "metallicRoughnessTexture" in pvc["pbrMetallicRoughness"]
    assert pvc["pbrMetallicRoughness"]["metallicFactor"] == 0
