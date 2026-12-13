"""Authored pair laws retain physical provenance and original shape identities."""

import copy

import numpy as np
import pytest

from sim_exam.core.physics import PhysicsEnvironment, build_model
from sim_exam.core.scene import Scene, add_body, canonical_hash, primitive_asset


def pair_scene():
    scene = Scene(
        "contact-component",
        1,
        0,
        "test",
        "explicit pair",
        {
            "limits": {"substep_ms": 1, "timeout_s": 1},
            "params": {
                "physics_solver": "rigid",
                "rigid_native_contacts": True,
                "nconmax": 128,
                "njmax": 256,
                "cuda_graph_per_substep": True,
            },
        },
        goals=[{}],
    )
    plane = primitive_asset("floor", [1, 1, 0], "#808080", shape="plane")
    plane["collision"][0]["collision_filter"] = [1, 0]
    add_body(scene, "floor", plane, [0, 0, 0], static=True)
    sphere = primitive_asset("ball", [0.1] * 3, "#a08040", shape="sphere")
    sphere["collision"][0]["collision_filter"] = [2, 0]
    add_body(scene, "ball", sphere, [0, 0, 0.0498])
    scene.contact_pairs = [
        {
            "shape0": {"body": "floor", "collision": 0},
            "shape1": {"body": "ball", "collision": 0},
            "condim": 6,
            "friction": [0.6, 0.7, 0.006, 0.004, 0.005],
            "solref": [0.004, 1.0],
            "solreffriction": [0.0, 0.0],
            "solimp": [0.95, 0.99, 0.001, 0.5, 2.0],
            "margin": 0.0,
            "gap": 0.00001,
        }
    ]
    return scene


def test_empty_pair_list_preserves_physical_hash_and_serialized_scene():
    scene = pair_scene()
    scene.contact_pairs.clear()
    expected = canonical_hash(
        {
            name: getattr(scene, name)
            for name in (
                "assets",
                "bodies",
                "robots",
                "regions",
                "mechanisms",
                "asset_files",
            )
        }
    )
    serialized = scene.to_dict()
    assert "contact_pairs" not in serialized
    assert scene.scene_hash == expected
    assert Scene.from_dict(serialized).scene_hash == expected
    assert Scene.from_dict({**serialized, "contact_pairs": []}).to_dict() == serialized


@pytest.mark.parametrize(
    "field,value",
    [
        ("shape0", {"body": "floor", "collision": 1}),
        ("shape1", {"body": "other", "collision": 0}),
        ("condim", 4),
        ("friction", [0.6, 0.8, 0.006, 0.004, 0.005]),
        ("solref", [0.008, 1.0]),
        ("solreffriction", [0.004, 1.0]),
        ("solimp", [0.9, 0.99, 0.001, 0.5, 2.0]),
        ("margin", 0.0001),
        ("gap", 0.00002),
    ],
)
def test_every_authored_pair_parameter_affects_only_the_physical_hash(field, value):
    scene = pair_scene()
    previous = scene.to_dict()
    scene.contact_pairs[0][field] = value
    current = scene.to_dict()
    assert current["scene_hash"] != previous["scene_hash"]
    assert current["goal_hash"] == previous["goal_hash"]
    assert current["config_hash"] == previous["config_hash"]
    assert Scene.from_dict(current).to_dict() == current


@pytest.mark.parametrize("robot_endpoint", ["shape0", "shape1"])
def test_robotless_models_omit_robot_pairs_and_keep_object_pairs(robot_endpoint):
    scene = pair_scene()
    # No URDF is needed when the complete declared robot is omitted.
    scene.robots = [{"id": "arm"}]
    pair = copy.deepcopy(scene.contact_pairs[0])
    pair[robot_endpoint] = dict(body="arm/finger", collision=0)
    scene.contact_pairs.append(pair)
    original = copy.deepcopy(scene.contact_pairs)
    model, ids = build_model(scene, "cpu", robots=False, solver="rigid")
    assert set(ids) == {"floor", "ball"}
    assert len(model.rigid.pair_condim.numpy()) == 1
    assert model.rigid.pair_condim.numpy()[0] == 6
    assert scene.contact_pairs == original


@pytest.mark.parametrize("object_ordinal", [0, 99])
def test_robot_namespace_does_not_hide_declared_object_endpoints(object_ordinal):
    scene = pair_scene()
    scene.robots = [{"id": "arm"}]
    scene.bodies[1]["id"] = "arm/object"
    scene.contact_pairs[0]["shape1"]["body"] = "arm/object"
    pair = copy.deepcopy(scene.contact_pairs[0])
    pair["shape0"] = dict(body="arm/finger", collision=0)
    pair["shape1"]["collision"] = object_ordinal
    scene.contact_pairs.append(pair)
    if object_ordinal:
        with pytest.raises(ValueError, match="Unknown collision contact-pair endpoint"):
            build_model(scene, "cpu", robots=False, solver="rigid")
    else:
        model, ids = build_model(scene, "cpu", robots=False, solver="rigid")
        assert set(ids) == {"floor", "arm/object"}
        assert len(model.rigid.pair_condim.numpy()) == 1


@pytest.mark.parametrize("solver,native", [("xpbd", True), ("rigid", False)])
def test_pair_laws_cannot_be_silently_ignored_by_another_contact_pipeline(
    solver, native
):
    scene = pair_scene()
    scene.config["params"]["rigid_native_contacts"] = native
    with pytest.raises(ValueError, match="require native rigid contacts"):
        build_model(scene, "cpu", robots=False, solver=solver)


def test_robot_collision_ordinal_survives_fixed_carrier_merge(tmp_path):
    urdf = tmp_path / "carrier.urdf"
    urdf.write_text(
        """<robot name="carrier">
<link name="base_link"><inertial><mass value="1"/><inertia ixx="0.1" iyy="0.1" izz="0.1" ixy="0" ixz="0" iyz="0"/></inertial></link>
<link name="link6"><inertial><mass value="0.1"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
  <collision><geometry><box size="0.02 0.02 0.02"/></geometry></collision></link>
<joint name="joint6" type="revolute"><parent link="base_link"/><child link="link6"/>
  <axis xyz="0 0 1"/><limit lower="-2" upper="2" effort="10" velocity="1"/></joint>
<link name="carrier"><inertial><mass value="0.1"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
  <collision><origin xyz="0.03 0 0"/><geometry><box size="0.02 0.02 0.02"/></geometry></collision>
  <collision><origin xyz="0.07 0 0"/><geometry><sphere radius="0.01"/></geometry></collision></link>
<joint name="carrier_fixed" type="fixed"><parent link="link6"/><child link="carrier"/><origin xyz="0 0 0.1"/></joint>
</robot>"""
    )
    scene = pair_scene()
    scene.robots = [
        {
            "id": "arm",
            "urdf": str(urdf),
            "joints": {"joint6": 0.0},
            "gripper_opening": 0.07,
            "position": [0, 0, 0.2],
            "quaternion": [0, 0, 0, 1],
        }
    ]
    scene.contact_pairs[0]["shape1"] = {"body": "arm/carrier", "collision": 1}
    model, _ = build_model(scene, "cpu", solver="rigid")
    shape = int(model.rigid.pair_geom2.numpy()[0])
    body = int(model.shape_body.numpy()[shape])
    assert model.body_label[body].endswith("/link6")
    assert not any(label.endswith("/carrier") for label in model.body_label)
    np.testing.assert_allclose(model.shape_transform.numpy()[shape, :3], [0.07, 0, 0.1])


@pytest.mark.gpu
def test_native_pair_law_survives_authored_masks_and_reaches_measured_contacts():
    scene = pair_scene()
    original = copy.deepcopy(scene.contact_pairs)
    with PhysicsEnvironment(scene, robots=False, mechanisms=[]) as env:
        backend = env.runtime.backend_solver
        native = backend.rigid_model
        assert native.npair == 1
        assert int(native.pair_dim.numpy()[0]) == 6
        for name in ("friction", "solref", "solreffriction", "solimp", "margin", "gap"):
            np.testing.assert_allclose(
                getattr(native, f"pair_{name}").numpy()[0, 0],
                original[0][name],
                rtol=1e-7,
                atol=1e-10,
            )
        # Explicit native pairs remain active even when geom masks exclude the
        # implicit pair. Candidate rebuilding and CUDA capture must retain it.
        first = int(native.pair_geom1.numpy()[0])
        second = int(native.pair_geom2.numpy()[0])
        contype = native.geom_contype.numpy()
        conaffinity = native.geom_conaffinity.numpy()
        assert not (
            contype[first] & conaffinity[second] or contype[second] & conaffinity[first]
        )
        state = env.step(0.001)
        assert any(
            {row["shape_a"], row["shape_b"]}
            == {"ball/collision_0", "floor/collision_0"}
            for row in state["contacts"]
        )
        data = backend.rigid_data
        count = int(data.nacon.numpy()[0])
        assert count > 0
        assert set(data.contact.dim.numpy()[:count]) == {6}
        for friction in data.contact.friction.numpy()[:count]:
            np.testing.assert_allclose(
                friction, original[0]["friction"], rtol=1e-7, atol=1e-10
            )
    assert scene.contact_pairs == original


@pytest.mark.gpu
@pytest.mark.parametrize("point_override", [False, True])
def test_point_pair_caps_the_actual_contact_when_a_soft_prop_has_priority(
    point_override,
):
    from scripts.assets.contact_law import point_pair_law

    scene = pair_scene()
    laws = []
    for name, dimension, priority, friction in (
        ("floor", 3, 0, [1.0, 0.0, 0.0]),
        ("ball", 4, 2, [0.5, 0.01, 0.001]),
    ):
        part = scene.assets[name]["collision"][0]
        part.update(
            collision_filter=[1, 1],
            friction=friction[0],
            torsional_friction=friction[1],
            rolling_friction=friction[2],
            contact_dimension=dimension,
            contact_priority=priority,
            contact_solref=[0.004, 1.0],
            contact_solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
            margin=0.0,
            gap=0.0,
        )
        laws.append(
            dict(
                condim=dimension,
                priority=priority,
                friction=friction,
                solref=part["contact_solref"],
                solimp=part["contact_solimp"],
                solmix=1.0,
                margin=0.0,
                gap=0.0,
            )
        )
    law = point_pair_law(*laws)
    scene.contact_pairs = (
        [
            dict(
                shape0=dict(body="floor", collision=0),
                shape1=dict(body="ball", collision=0),
                **law,
            )
        ]
        if point_override
        else []
    )
    with PhysicsEnvironment(scene, robots=False, mechanisms=[]) as env:
        state = env.step(0.001)
        assert state["contacts"]
        data = env.runtime.backend_solver.rigid_data
        count = int(data.nacon.numpy()[0])
        assert count > 0
        # A point geom alone does not cap the higher-priority soft prop. The
        # explicit point law must survive export, filters and graph capture.
        assert set(data.contact.dim.numpy()[:count]) == {3 if point_override else 4}
        for actual in data.contact.friction.numpy()[:count, :2]:
            np.testing.assert_allclose(actual, [0.5, 0.5], rtol=1e-7, atol=1e-10)
        if point_override:
            model = env.runtime.backend_solver.rigid_model
            assert model.pair_dim.numpy().tolist() == [3]
            np.testing.assert_allclose(model.pair_solref.numpy()[0, 0], law["solref"])
            np.testing.assert_allclose(model.pair_solimp.numpy()[0, 0], law["solimp"])
