"""Public geometry and read-only asset-output contracts for pad rebuilding."""

import copy
import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from scripts.assets.rebuild_finger_pads import (
    convex_piece,
    extract_pad_face,
    intersect_convex,
    partition_convex,
    rebuild_finger_pads,
)


def hexagon_mesh(radius=0.01, height=0.004):
    angles = np.arange(6) * np.pi / 3
    xy = np.c_[np.cos(angles), np.sin(angles)] * radius
    piece = convex_piece(np.r_[np.c_[xy, np.zeros(6)], np.c_[xy, np.full(6, height)]])
    return trimesh.Trimesh(piece.vertices, piece.faces, process=False)


def contains(piece, points, tolerance=1e-10):
    return np.all(
        points @ piece.planes[:, :3].T + piece.planes[:, 3] <= tolerance, axis=1
    )


def test_pad_uses_visual_outer_face_and_extends_one_mm_inward():
    face = extract_pad_face(hexagon_mesh())
    pad = face.prism(0.001)

    assert face.area == pytest.approx(3 * np.sqrt(3) * 0.01**2 / 2)
    np.testing.assert_allclose(face.normal, [0, 0, -1], atol=1e-14)
    np.testing.assert_allclose(face.center, [0, 0, 0], atol=1e-14)
    np.testing.assert_allclose(face.vertices[:, 2], 0, atol=1e-14)
    assert pad.vertices[:, 2].min() == pytest.approx(0)
    assert pad.vertices[:, 2].max() == pytest.approx(0.001)
    assert pad.volume == pytest.approx(face.area * 0.001)


def test_local_partition_conserves_volume_and_preserves_hard_toe():
    face = extract_pad_face(hexagon_mesh())
    mesh = trimesh.creation.box(extents=[0.04, 0.04, 0.0044])
    mesh.apply_translation([0, 0, 0.0018])
    original = convex_piece(mesh.vertices)
    mask = face.removal_planes(0.001)
    retained, removed = partition_convex(original, mask)

    assert removed.volume == pytest.approx(face.area * 0.0014, abs=1e-15)
    assert sum(p.volume for p in retained) + removed.volume == pytest.approx(
        original.volume, abs=1e-15
    )
    # The outboard toe remains exactly where it was, including its hard front.
    toe = np.array([[0.018, 0, -0.0002]])
    assert contains(original, toe)[0]
    assert any(contains(piece, toe)[0] for piece in retained)
    # Original convex intrusion ahead of the visible pad exterior is gone.
    intrusion = np.array([[0, 0, -0.0002]])
    assert contains(original, intrusion)[0]
    assert not any(contains(piece, intrusion)[0] for piece in retained)
    assert not contains(face.prism(0.001), intrusion)[0]


def test_partition_union_matches_original_except_the_declared_removal_region():
    face = extract_pad_face(hexagon_mesh())
    original = convex_piece(trimesh.creation.box(extents=[0.04] * 3).vertices)
    mask = face.removal_planes(0.001)
    retained, removed = partition_convex(original, mask)
    axes = np.meshgrid(
        np.linspace(-0.019, 0.019, 15),
        np.linspace(-0.018, 0.018, 14),
        np.linspace(-0.017, 0.017, 8),
    )
    points = np.stack(axes, axis=-1).reshape(-1, 3)
    values = points @ mask[:, :3].T + mask[:, 3]
    away_from_boundary = np.min(np.abs(values), axis=1) > 1e-8
    points, values = points[away_from_boundary], values[away_from_boundary]
    expected = contains(original, points) & ~np.all(values <= 0, axis=1)
    actual = np.any([contains(piece, points) for piece in retained], axis=0)

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        actual | contains(removed, points), contains(original, points)
    )


def test_face_and_clip_are_covariant_with_a_visual_origin_transform():
    mesh = hexagon_mesh()
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", [13, -27, 8], degrees=True).as_matrix()
    matrix[:3, 3] = [0.03, -0.02, 0.04]
    face = extract_pad_face(mesh, mesh_to_link=matrix)
    original = convex_piece(
        np.asarray(trimesh.creation.box(extents=[0.04] * 3).vertices) @ matrix[:3, :3].T
        + matrix[:3, 3]
    )
    retained, removed = partition_convex(original, face.removal_planes(0.001))

    np.testing.assert_allclose(face.center, matrix[:3, 3], atol=1e-14)
    np.testing.assert_allclose(face.normal, -matrix[:3, 2], atol=1e-14)
    assert face.area == pytest.approx(extract_pad_face(mesh).area)
    assert sum(p.volume for p in retained) + removed.volume == pytest.approx(
        original.volume, abs=1e-15
    )


def test_visual_envelope_removes_only_definite_exterior_overrun():
    visual = trimesh.util.concatenate(
        [
            hexagon_mesh(),
            trimesh.creation.box(extents=[0.04, 0.04, 0.004]).apply_translation(
                [0, 0, 0.004]
            ),
        ]
    )
    envelope = convex_piece(visual.vertices)
    inflated = convex_piece(
        trimesh.creation.box(extents=[0.05, 0.05, 0.01])
        .apply_translation([0, 0, 0.003])
        .vertices
    )

    clipped = intersect_convex(inflated, envelope.planes)

    assert contains(clipped, np.asarray(visual.vertices)).all()
    assert (
        np.max(clipped.vertices @ envelope.planes[:, :3].T + envelope.planes[:, 3])
        < 1e-10
    )
    real_toe = np.array([[0.018, 0, 0.003]])
    exterior_artifact = np.array([[0.023, 0, 0.003]])
    assert contains(inflated, real_toe)[0] and contains(clipped, real_toe)[0]
    assert (
        contains(inflated, exterior_artifact)[0]
        and not contains(clipped, exterior_artifact)[0]
    )


def write_source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    visual = trimesh.util.concatenate(
        [
            hexagon_mesh(),
            trimesh.creation.box(extents=[0.04, 0.04, 0.004]).apply_translation(
                [0, 0, 0.004]
            ),
        ]
    )
    visual.export(source / "visual.obj")
    hard = trimesh.creation.box(extents=[0.0408, 0.0408, 0.0068])
    hard.apply_translation([0, 0, 0.003])
    hard.export(source / "hard.obj")
    robot = ET.Element("robot", name="geometry_fixture")
    ET.SubElement(robot, "link", name="base")
    for name in ("finger_a", "finger_b"):
        link = ET.SubElement(robot, "link", name=name)
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "mass", value="0.04")
        ET.SubElement(inertial, "inertia", ixx="1e-5", iyy="2e-5", izz="3e-5")
        visual = ET.SubElement(link, "visual", name="visible_finger")
        ET.SubElement(visual, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(ET.SubElement(visual, "geometry"), "mesh", filename="visual.obj")
        ET.SubElement(
            ET.SubElement(visual, "material", name="unchanged"),
            "color",
            rgba="0.2 0.3 0.4 1",
        )
        collision = ET.SubElement(link, "collision", name="original_hard")
        ET.SubElement(collision, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(ET.SubElement(collision, "geometry"), "mesh", filename="hard.obj")
        joint = ET.SubElement(robot, "joint", name=name + "_slide", type="prismatic")
        ET.SubElement(joint, "parent", link="base")
        ET.SubElement(joint, "child", link=name)
        ET.SubElement(
            joint, "limit", lower="0", upper="0.05", effort="15", velocity="0.05"
        )
    path = source / "hand.urdf"
    ET.ElementTree(robot).write(path, encoding="utf-8")
    return path


def test_rebuild_preserves_sources_visuals_joints_and_material_provenance(tmp_path):
    source = write_source(tmp_path)
    before = {p.name: p.read_bytes() for p in source.parent.iterdir()}
    scene = {
        "robots": {
            "fixture_arm": {
                "urdf": str(source),
                "source_contact": {
                    "finger_a": [{"condim": 6, "friction": [0.6, 0.006, 0.006]}]
                },
            }
        },
        "contact_pairs": [
            {
                "shape0": {"body": "fixture_arm/finger_a", "collision": 0},
                "shape1": {"body": "payload", "collision": 0},
                "condim": 6,
                "friction": [0.6, 0.6, 0.006, 0.006, 0.006],
            }
        ],
    }
    original_scene = copy.deepcopy(scene)
    output = tmp_path / "rebuilt"
    manifest = rebuild_finger_pads(
        source,
        output,
        links=("finger_a", "finger_b"),
        source_scene=scene,
        robot_id="fixture_arm",
    )

    assert scene == original_scene
    assert {p.name: p.read_bytes() for p in source.parent.iterdir()} == before
    assert manifest["additional_outward_thickness_m"] == 0
    assert manifest["contact_laws_applied"] is False
    original, rebuilt = (
        ET.parse(source).getroot(),
        ET.parse(output / "hand.urdf").getroot(),
    )
    for a, b in zip(original.findall("joint"), rebuilt.findall("joint")):
        assert ET.canonicalize(
            ET.tostring(a, encoding="unicode"), strip_text=True
        ) == ET.canonicalize(ET.tostring(b, encoding="unicode"), strip_text=True)
    for name in ("finger_a", "finger_b"):
        a, b = (
            original.find(f"link[@name='{name}']"),
            rebuilt.find(f"link[@name='{name}']"),
        )
        # Element indentation is not a physical change.
        assert a.find("inertial/mass").attrib == b.find("inertial/mass").attrib
        assert a.find("inertial/inertia").attrib == b.find("inertial/inertia").attrib
        assert (
            a.find("visual/material/color").attrib
            == b.find("visual/material/color").attrib
        )
        visual = output / b.find("visual/geometry/mesh").get("filename")
        assert visual.read_bytes() == before["visual.obj"]
        visual_mesh = trimesh.load(visual, force="mesh", process=False)
        envelope = convex_piece(visual_mesh.vertices)
        collisions = [
            convex_piece(
                trimesh.load(
                    output / node.get("filename"), force="mesh", process=False
                ).vertices
            )
            for node in b.findall("collision/geometry/mesh")
        ]
        assert np.any(
            [contains(piece, visual_mesh.vertices) for piece in collisions], axis=0
        ).all()
        for piece in collisions:
            assert (
                np.max(
                    piece.vertices @ envelope.planes[:, :3].T + envelope.planes[:, 3]
                )
                < 1e-8
            )
    for node in rebuilt.findall(".//mesh"):
        assert (output / node.get("filename")).exists()
    mapping = json.loads((output / "ordinal-map.json").read_text())
    for name in ("finger_a", "finger_b"):
        assert mapping[name]["pad_source_old_ordinals"] == [0]
        assert mapping[name]["pad_ordinal"] == mapping[name]["new_collision_count"] - 1
        assert len(mapping[name]["old_to_new"][0]["new_hard_ordinals"]) > 1
    provenance = json.loads((output / "material-provenance.json").read_text())
    assert (
        provenance["source_contact_laws"]
        == scene["robots"]["fixture_arm"]["source_contact"]
    )
    assert provenance["explicit_pair_laws_by_old_ordinal"]["finger_a/0"][0]["law"][
        "friction"
    ] == [0.6, 0.6, 0.006, 0.006, 0.006]
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest


def test_rebuild_keeps_external_visual_material_and_texture_bytes(tmp_path):
    source = write_source(tmp_path)
    visual = source.parent / "visual.obj"
    visual.write_text("mtllib surface.mtl\nusemtl original\n" + visual.read_text())
    material = source.parent / "surface.mtl"
    material.write_text("newmtl original\nKd 0.2 0.3 0.4\nmap_Kd colour.png\n")
    texture = source.parent / "colour.png"
    Image.new("RGB", (1, 1), (12, 34, 56)).save(texture)
    output = tmp_path / "textured"

    rebuild_finger_pads(source, output, links=("finger_a", "finger_b"))

    tree = ET.parse(output / "hand.urdf")
    target = output / tree.find("link[@name='finger_a']/visual/geometry/mesh").get(
        "filename"
    )
    assert target.read_bytes() == visual.read_bytes()
    assert (target.parent / "surface.mtl").read_bytes() == material.read_bytes()
    assert (target.parent / "colour.png").read_bytes() == texture.read_bytes()
