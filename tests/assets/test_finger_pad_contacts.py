"""Contact-law and ordinal invariants for rebuilt finite finger pads."""

import copy

import pytest

from scripts.assets.apply_finger_pads import remap_finger_contacts


def fixture():
    law = dict(condim=6, friction=[0.6, 0.6, 0.006, 0.006, 0.006], solref=[0.004, 1.0])
    material = dict(
        name="source", condim=4, friction=[1.0, 0.02, 0.001], solref=[0.004, 1.0]
    )
    contact = dict(
        friction=0.5,
        torsional_friction=0.01,
        rolling_friction=0.001,
        contact_dimension=4,
        mujoco_solref=[0.004, 1.0],
        mujoco_solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        mujoco_priority=1,
        collision_filter=[0, 0],
        margin=0.0,
        gap=0.0,
    )
    material.update(
        solimp=contact["mujoco_solimp"], priority=0, solmix=1.0, margin=0.0, gap=0.0
    )
    mapping = {
        "old_collision_count": 2,
        "new_collision_count": 3,
        "old_to_new": [
            dict(old_ordinal=0, new_hard_ordinals=[0]),
            dict(old_ordinal=1, new_hard_ordinals=[1]),
        ],
        "pad_ordinal": 2,
        "pad_source_old_ordinals": [0, 1],
        "roles": [
            dict(ordinal=0, role="hard", old_ordinal=0),
            dict(ordinal=1, role="hard", old_ordinal=1),
            dict(ordinal=2, role="pad", source_old_ordinals=[0, 1]),
        ],
    }
    pairs = [
        dict(
            shape0=dict(body="arm/finger", collision=i),
            shape1=dict(body="object", collision=0),
            **copy.deepcopy(law),
        )
        for i in range(2)
    ]
    pairs.append(
        dict(
            shape0=dict(body="object", collision=1),
            shape1=dict(body="table", collision=0),
            **copy.deepcopy(law),
        )
    )
    scene = {
        "robots": {
            "arm": {
                "urdf": "robot/source.urdf",
                "collision_materials": {
                    "finger": [copy.deepcopy(material) for _ in range(2)]
                },
                "joint_limits": {"joint1": [-1.0, 1.0]},
                "initial_joint_positions": {"joint1": 0.2},
            }
        },
        "objects": [
            dict(
                id="object",
                mass=0.2,
                collision=[copy.deepcopy(contact) for _ in range(2)],
            )
        ],
        "table_contact": copy.deepcopy(contact),
        "cameras": {"top": dict(position=[1.0, 2.0, 3.0])},
        "contact_pairs": pairs,
    }
    rebuilt = {
        "arm": {
            "urdf": "robot/rebuilt/arm.urdf",
            "ordinal_map": {"finger": mapping},
            "collision_names": {"finger": ["first_hard", "second_hard", "inner_pad"]},
            "contact_faces": {
                "finger": dict(pad_collision_ordinal=2, thickness_m=0.001)
            },
            "provenance": {"sha256": "fixture"},
        }
    }
    return scene, rebuilt


def test_remapping_partitions_hard_and_pad_laws_without_mutating_source():
    scene, rebuilt = fixture()
    before = copy.deepcopy((scene, rebuilt))

    result = remap_finger_contacts(scene, rebuilt)

    assert (scene, rebuilt) == before
    robot = result["robots"]["arm"]
    assert robot["joint_limits"] == scene["robots"]["arm"]["joint_limits"]
    assert (
        robot["initial_joint_positions"]
        == scene["robots"]["arm"]["initial_joint_positions"]
    )
    assert result["objects"] == scene["objects"]
    assert result["cameras"] == scene["cameras"]
    materials = robot["collision_materials"]["finger"]
    assert [m["condim"] for m in materials] == [3, 3, 4]
    assert [m["friction"] for m in materials] == [
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.02, 0.001],
    ]
    assert all(m["solref"] == [0.004, 1.0] for m in materials)
    assert len({m["name"] for m in materials}) == 3
    assert robot["pad_contact_model"]["additional_outward_thickness_m"] == 0
    mapped = {p["shape0"]["collision"]: p for p in result["contact_pairs"][:-1]}
    assert set(mapped) == {0, 1, 2}
    for i in (0, 1):
        assert mapped[i]["condim"] == 3
        assert mapped[i]["friction"] == [0.6, 0.6, 0.0, 0.0, 0.0]
        assert mapped[i]["solref"] == [0.004, 1.0]
    assert mapped[2]["condim"] == 6
    assert mapped[2]["friction"] == scene["contact_pairs"][0]["friction"]
    assert result["contact_pairs"][-1] == scene["contact_pairs"][-1]


def test_reversed_pair_endpoints_keep_their_laws_and_ordinals():
    scene, rebuilt = fixture()
    for pair in scene["contact_pairs"]:
        pair["shape0"], pair["shape1"] = pair["shape1"], pair["shape0"]
    result = remap_finger_contacts(scene, rebuilt)
    assert [p["shape1"]["collision"] for p in result["contact_pairs"][:-1]] == [0, 2, 1]
    assert result["contact_pairs"][1]["condim"] == 6


@pytest.mark.parametrize("conflict", ["geometry", "pair"])
def test_conflicting_source_laws_cannot_be_merged_into_a_pad(conflict):
    scene, rebuilt = fixture()
    if conflict == "geometry":
        scene["robots"]["arm"]["collision_materials"]["finger"][1]["friction"][0] = 0.9
    else:
        scene["contact_pairs"][1]["friction"][0] = 0.9
    with pytest.raises(ValueError, match="[Cc]onflict"):
        remap_finger_contacts(scene, rebuilt)


def test_discarded_exterior_piece_does_not_leave_a_stale_explicit_pair():
    scene, rebuilt = fixture()
    mapping = rebuilt["arm"]["ordinal_map"]["finger"]
    mapping["old_to_new"][0]["new_hard_ordinals"] = []
    mapping["old_to_new"][1]["new_hard_ordinals"] = [0]
    mapping["new_collision_count"] = 2
    mapping["pad_source_old_ordinals"] = [1]
    mapping["pad_ordinal"] = 1
    rebuilt["arm"]["collision_names"]["finger"] = ["remaining_hard", "inner_pad"]
    mapping["roles"] = [
        dict(ordinal=0, role="hard", old_ordinal=1),
        dict(ordinal=1, role="pad", source_old_ordinals=[1]),
    ]
    rebuilt["arm"]["contact_faces"]["finger"]["pad_collision_ordinal"] = 1
    result = remap_finger_contacts(scene, rebuilt)
    assert len(result["contact_pairs"]) == 3
    assert [p["shape0"]["collision"] for p in result["contact_pairs"][:-1]] == [0, 1]


def test_implicit_hard_contacts_cannot_inherit_a_props_torsional_dimension():
    scene, rebuilt = fixture()
    scene["table_contact"]["collision_filter"] = [1, 3]
    scene["objects"][0]["collision"][1]["collision_filter"] = [1, 3]
    original = copy.deepcopy(scene)
    result = remap_finger_contacts(scene, rebuilt)
    assert scene == original
    pairs = result["contact_pairs"]
    added = [
        p
        for p in pairs
        if p["shape0"]["body"] == "arm/finger"
        and p["shape1"] != dict(body="object", collision=0)
    ]
    assert len(added) == 4
    assert {p["shape0"]["collision"] for p in added} == {0, 1}
    assert {p["shape1"]["body"] for p in added} == {"table", "object"}
    for pair in added:
        assert pair["condim"] == 3
        assert pair["friction"] == [0.5, 0.5, 0.0, 0.0, 0.0]
        assert pair["solref"] == scene["table_contact"]["mujoco_solref"]
        assert pair["solimp"] == scene["table_contact"]["mujoco_solimp"]
    assert (
        result["robots"]["arm"]["pad_contact_model"][
            "implicit_hard_contact_resolution"
        ]["added_pair_count"]
        == 4
    )
    # The original anisotropic/soft explicit override still wins on the pad.
    pad = [p for p in pairs if p["shape0"] == dict(body="arm/finger", collision=2)]
    assert len(pad) == 1 and pad[0]["condim"] == 6


def test_implicit_pair_generation_preserves_masks_and_nonrigid_filtering():
    scene, rebuilt = fixture()
    part = scene["objects"][0]["collision"][1]
    part["collision_filter"] = [4, 8]
    # Neither robot type2 nor affinity1 admits this part. Explicit original
    # object/table pairs are retained even when their masks exclude contact.
    result = remap_finger_contacts(scene, rebuilt)
    assert len(result["contact_pairs"]) == 4
    part["collision_filter"] = [1, 3]
    part["collision_mode"] = "fluid"
    assert (
        remap_finger_contacts(scene, rebuilt)["contact_pairs"]
        == result["contact_pairs"]
    )


def test_point_remapping_does_not_add_sliding_to_frictionless_source_pairs():
    scene, rebuilt = fixture()
    for pair in scene["contact_pairs"][:2]:
        pair["condim"] = 1
    result = remap_finger_contacts(scene, rebuilt)
    assert {p["condim"] for p in result["contact_pairs"][:-1]} == {1}
