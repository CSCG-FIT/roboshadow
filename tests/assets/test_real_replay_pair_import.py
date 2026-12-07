"""Source contact laws and analytic object geometry survive asset import."""

import copy
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.assets.apply_finger_pads import remap_finger_contacts
from scripts.assets.real_replay_contacts import contact_pairs, is_collision
from sim_exam.paths import asset_path, sources_root
from sim_exam.tasks.common.real_replay import directory, recording

pytestmark = pytest.mark.sources

# R1 has no MuJoCo package: tests/tasks/test_r1_house.py checks its import.
TASKS = [f"R{number}" for number in range(2, 10)]
# Generators that rewrite delivered bodies after the import, and their
# records: ``objects`` are the rewritten bodies, ``removed_objects`` the
# dropped ones. Those bodies are compared with their own sources elsewhere
# (tests/tasks/test_hanoi_geometry.py, tests/tasks/test_r9_sorter_box.py).
REWRITES = {"R8": "measured-geometry.json", "R9": "sorter-box.json"}


def rewritten(task):
    """Bodies of ``task`` rewritten after the import (any change, or removed)."""
    if task not in REWRITES:
        return set()
    record = json.loads(asset_path(f"{directory(task)}/{REWRITES[task]}").read_text())
    return {*record["objects"], *record.get("removed_objects", [])}


def source_objects(task, imported, source):
    """The imported objects, with source stand-ins for the rewritten ones:
    the import's collision ordinals are those of the source geoms."""
    replaced = rewritten(task)
    objects = [item for item in imported["objects"] if item["id"] not in replaced]
    for name in sorted(replaced):
        body = source.body(name).id
        start, count = source.body_geomadr[body], source.body_geomnum[body]
        geoms = [g for g in range(start, start + count) if is_collision(source, g)]
        objects.append({"id": name, "collision": [None] * len(geoms)})
    return objects


@pytest.fixture(scope="module", params=TASKS)
def source_record(request):
    imported = recording(request.param)
    package = imported["source"]["package"]
    prefix = f"{package}/tasks/{imported['recording']}/"
    archive_path = sources_root() / "tasks" / "real-replay" / f"{package}.zip"
    with zipfile.ZipFile(archive_path) as archive:
        xml = archive.read(prefix + imported["source"]["scene"])
        document = ET.fromstring(xml)
        # The portable delivery XML references these files relative to its own
        # directory. Load only its model assets, never raw recording frames.
        assets = {
            element.attrib["file"]: archive.read(prefix + element.attrib["file"])
            for element in document.iter()
            if "file" in element.attrib
        }
    source = mujoco.MjModel.from_xml_string(xml.decode(), assets=assets)
    return request.param, imported, document, source


def test_all_explicit_source_pairs_keep_their_endpoints_and_full_material(
    source_record,
):
    task, imported, document, source = source_record
    # Current assets intentionally partition the source finger geometry. Test
    # the source-import API on the saved pre-partition materials, independently
    # of the number of pieces in the currently published contact model.
    robots = source_robot_materials(imported)
    delivered = source_objects(task, imported, source)
    pairs = contact_pairs(source, delivered, robots)
    assert len(pairs) == source.npair
    assert source.npair == len(document.findall("contact/pair"))

    robot_links = {
        f"{side}/{link}": materials
        for side, robot in robots.items()
        for link, materials in robot["collision_materials"].items()
    }
    objects = {body["id"]: body for body in delivered}

    def source_geom(endpoint):
        body, ordinal = endpoint["body"], endpoint["collision"]
        assert isinstance(ordinal, int) and not isinstance(ordinal, bool)
        assert ordinal >= 0
        if body in robot_links:
            collisions = robot_links[body]
            assert ordinal < len(collisions)
            geom = source.geom(collisions[ordinal]["name"]).id
            assert source.body(int(source.geom_bodyid[geom])).name == body.replace(
                "/", "_", 1
            )
            return geom
        if body == "table":
            assert ordinal == 0
            return source.geom("table").id
        assert body in objects
        assert ordinal < len(objects[body]["collision"])
        # Object collision ordinals refer to the source body's authored
        # contact geometry, excluding geoms with both collision masks disabled.
        geoms = np.flatnonzero(
            (source.geom_bodyid == source.body(body).id)
            & ((source.geom_contype != 0) | (source.geom_conaffinity != 0))
        )
        assert len(geoms) == len(objects[body]["collision"])
        return int(geoms[ordinal])

    for index, pair in enumerate(pairs):
        assert source_geom(pair["shape0"]) == source.pair_geom1[index]
        assert source_geom(pair["shape1"]) == source.pair_geom2[index]
        assert pair["condim"] == source.pair_dim[index]
        for field in ("friction", "solref", "solreffriction", "solimp"):
            np.testing.assert_array_equal(
                pair[field], getattr(source, f"pair_{field}")[index]
            )
        for field in ("margin", "gap"):
            assert pair[field] == getattr(source, f"pair_{field}")[index]


def source_robot_materials(imported):
    robots = {}
    for side, robot in imported["robots"].items():
        directory = Path(robot["pad_contact_model"]["generator"]["manifest"]).parent
        saved = json.loads(
            asset_path(directory / "material-provenance.json").read_text()
        )
        robots[side] = {"collision_materials": saved["source_contact_laws"]}
    return robots


def test_published_pairs_and_materials_match_source_import_then_finite_pad_remap(
    source_record,
):
    task, imported, _, source = source_record
    robots = source_robot_materials(imported)
    raw = copy.deepcopy(imported)
    # Source pairs need the delivered collision ordinals; the finger pads then
    # pair with the published objects, rewritten ones included.
    raw["contact_pairs"] = contact_pairs(
        source, source_objects(task, imported, source), robots
    )
    rebuilds = {}
    for side, robot in imported["robots"].items():
        materials = robots[side]["collision_materials"]
        for group in materials.values():
            for material in group:
                geom = source.geom(material["name"]).id
                assert material["condim"] == source.geom_condim[geom]
                for field in ("friction", "solref", "solimp"):
                    np.testing.assert_array_equal(
                        material[field], getattr(source, f"geom_{field}")[geom]
                    )
                for field in ("margin", "gap", "priority", "solmix"):
                    assert material[field] == getattr(source, f"geom_{field}")[geom]
        raw["robots"][side]["collision_materials"] = materials
        directory = Path(robot["pad_contact_model"]["generator"]["manifest"]).parent
        tree = ET.parse(asset_path(robot["urdf"]))
        rebuilds[side] = {
            "urdf": robot["urdf"],
            "ordinal_map": json.loads(
                asset_path(directory / "ordinal-map.json").read_text()
            ),
            "collision_names": {
                link.get("name"): [c.get("name") for c in link.findall("collision")]
                for link in tree.findall("link")
            },
            "contact_faces": robot["finger_pad_contact_faces"],
            "provenance": robot["pad_contact_model"]["generator"],
        }
    remapped = remap_finger_contacts(raw, rebuilds)
    assert remapped["contact_pairs"] == imported["contact_pairs"]
    for side, robot in imported["robots"].items():
        assert (
            remapped["robots"][side]["collision_materials"]
            == robot["collision_materials"]
        )


def test_free_body_primitives_keep_analytic_type_local_pose_and_size(source_record):
    task, imported, _, source = source_record
    kinds = {
        mujoco.mjtGeom.mjGEOM_BOX: "box",
        mujoco.mjtGeom.mjGEOM_SPHERE: "sphere",
        mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder",
        mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule",
    }
    for body in imported["objects"]:
        if body["id"] in rewritten(task):
            continue
        body_id = source.body(body["id"]).id
        assert source.body_jntnum[body_id] == 1
        joint = source.body_jntadr[body_id]
        assert source.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE
        geoms = np.flatnonzero(
            (source.geom_bodyid == body_id)
            & ((source.geom_contype != 0) | (source.geom_conaffinity != 0))
        )
        assert len(body["collision"]) == len(geoms)
        for part, geom in zip(body["collision"], geoms, strict=True):
            # Normalize pybind enums before membership: NumPy-scalar equality
            # with these enums is asymmetric for some primitive values.
            kind = mujoco.mjtGeom(int(source.geom_type[geom]))
            if kind not in kinds:
                continue
            assert part["shape"] == kinds[kind]
            np.testing.assert_allclose(
                part["position"], source.geom_pos[geom], atol=1e-12, rtol=0
            )
            source_rotation = Rotation.from_quat(source.geom_quat[geom][[1, 2, 3, 0]])
            imported_rotation = Rotation.from_quat(part["quaternion"])
            assert (source_rotation.inv() * imported_rotation).magnitude() < 1e-12

            # Public sizes are full body-frame extents. MuJoCo stores box
            # half extents, or a radius and cylindrical half length. Capsule
            # end caps add a radius at each end of that cylindrical segment.
            size = source.geom_size[geom]
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                expected = 2 * size
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                expected = np.repeat(2 * size[0], 3)
            else:
                radius, half_length = size[:2]
                full_length = 2 * half_length
                if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                    full_length += 2 * radius
                expected = [2 * radius, 2 * radius, full_length]
            np.testing.assert_allclose(part["size"], expected, atol=1e-12, rtol=0)
