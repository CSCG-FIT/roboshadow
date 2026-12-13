"""Imported contact materials and rigid contact mask semantics survive model building."""

from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.core.physics import build_model, station_label
from sim_exam.core.scene import Scene, add_body, primitive_asset
from tests.scene_cache import generate_scene


def contact_scene():
    return Scene("contact-import", 1, 0, "test", "contact import", {"params": {}})


def excluded_pairs(model):
    return {tuple(sorted(pair)) for pair in model.shape_collision_filter_pairs}


def test_collision_masks_follow_bidirectional_bit_test():
    # The mesh body intentionally has two different collision classes. A
    # single filter per body would incorrectly disable its table supports.
    scene = contact_scene()
    table = primitive_asset("table", [1, 1, 0.02], "#805030")
    table["collision"][0]["collision_filter"] = [8, 3]
    add_body(scene, "table", table, [0, 0, -0.01], static=True)
    block = primitive_asset("block", [0.02] * 3, "#a08040", mass=0.01)
    block["collision"][0]["collision_filter"] = [4, 7]
    block["collision"].append(
        {
            "shape": "sphere",
            "size": [0.001] * 3,
            "position": [0, 0, -0.01],
            "collision_filter": [1, 8],
        }
    )
    add_body(scene, "first", block, [0, 0, 0.02])
    add_body(scene, "second", block, [0.04, 0, 0.02])
    robot = primitive_asset("robot-proxy", [0.01] * 3, "#303030", mass=0.02)
    robot["collision"][0]["collision_filter"] = [2, 1]
    add_body(scene, "robot-proxy", robot, [0.08, 0, 0.02])
    model, _ = build_model(scene, "cpu", robots=False, solver="rigid")
    shapes = {label: i for i, label in enumerate(model.shape_label)}
    groups = {
        "table/collision_0": (8, 3),
        "first/collision_0": (4, 7),
        "first/collision_1": (1, 8),
        "second/collision_0": (4, 7),
        "second/collision_1": (1, 8),
        "robot-proxy/collision_0": (2, 1),
    }
    excluded = excluded_pairs(model)
    for first, second in combinations(groups, 2):
        if first.split("/")[0] == second.split("/")[0]:
            continue
        first_type, first_affinity = groups[first]
        second_type, second_affinity = groups[second]
        allowed = bool(first_type & second_affinity or second_type & first_affinity)
        pair = tuple(sorted((shapes[first], shapes[second])))
        assert (pair not in excluded) is allowed, (first, second)


def test_collision_part_material_overrides_are_preserved_per_shape():
    scene = contact_scene()
    asset = primitive_asset(
        "compound",
        [0.02] * 3,
        "#a08040",
        mass=0.01,
        friction=0.7,
        torsional_friction=0.005,
        rolling_friction=0.0001,
        contact_dimension=3,
        contact_solref=[0.02, 1],
    )
    asset["collision"].append(
        {
            "shape": "sphere",
            "size": [0.001] * 3,
            "position": [0, 0, -0.01],
            "friction": 0.5,
            "torsional_friction": 0.01,
            "rolling_friction": 0.001,
            "contact_dimension": 4,
            "contact_solref": [0.004, 1],
            "contact_solimp": [0.95, 0.99, 0.001, 0.5, 2],
            "contact_priority": 2,
        }
    )
    add_body(scene, "compound", asset, [0, 0, 0.02])
    model, _ = build_model(scene, "cpu", robots=False, solver="rigid")
    indices = [model.shape_label.index(f"compound/collision_{i}") for i in range(2)]
    np.testing.assert_allclose(model.shape_material_mu.numpy()[indices], [0.7, 0.5])
    np.testing.assert_allclose(
        model.shape_material_mu_torsional.numpy()[indices], [0.005, 0.01]
    )
    np.testing.assert_allclose(
        model.shape_material_mu_rolling.numpy()[indices], [0.0001, 0.001]
    )
    np.testing.assert_array_equal(model.rigid.condim.numpy()[indices], [3, 4])
    np.testing.assert_allclose(
        model.rigid.solref.numpy()[indices], [[0.02, 1], [0.004, 1]]
    )
    np.testing.assert_array_equal(model.rigid.solref_mode.numpy()[indices], [1, 1])
    np.testing.assert_allclose(
        model.rigid.geom_solimp.numpy()[indices[1]], [0.95, 0.99, 0.001, 0.5, 2]
    )
    assert model.rigid.geom_priority.numpy()[indices[1]] == 2


def test_r_arm_masks_collide_the_arms_but_not_their_own_links():
    import newton

    from sim_exam.tasks.common.real_replay import ARM_COLLISION_FILTERS

    scene = contact_scene()
    scene.robots = generate_scene("example").robots
    for robot in scene.robots:
        robot["collision_filter"] = ARM_COLLISION_FILTERS[robot["id"]]
    asset = primitive_asset("block", [0.02] * 3, "#a08040", mass=0.01)
    asset["collision"][0]["collision_filter"] = [1, 3]  # the source objects' mask
    add_body(scene, "block", asset, [0.3, 0, 0.02])
    model, _ = build_model(scene, "cpu", solver="rigid")
    bodies = model.shape_body.numpy()
    shape_flags = model.shape_flags.numpy()
    collide = int(newton.ShapeFlags.COLLIDE_SHAPES)

    def shapes(link):
        return [
            i
            for i, body in enumerate(bodies)
            if body >= 0
            and station_label(model.body_label[body]) == link
            and shape_flags[i] & collide
        ]

    left, right, shoulder = (
        shapes("left/link7"),
        shapes("right/link7"),
        shapes("left/link3"),
    )
    hardware = shapes("left/link6")
    assert left and right and shoulder and hardware
    excluded = excluded_pairs(model)
    block = model.shape_label.index("block/collision_0")
    # Wrist cameras included: either arm meets the other, not itself.
    assert all(
        tuple(sorted((a, b))) not in excluded for a in left + hardware for b in right
    )
    assert all(
        tuple(sorted((a, b))) in excluded for a in left + hardware for b in shoulder
    )
    assert all(
        tuple(sorted((a, block))) not in excluded for a in left + right + hardware
    )


def test_compound_masks_reach_native_geoms_and_warp_candidate_tables():
    from sim_exam.core.contact_filters import apply_native_collision_filters
    from simphysica.solvers.rigid_solver import RigidSolver

    scene = contact_scene()
    table = primitive_asset("table", [1, 1, 0.02], "#805030")
    table["collision"][0]["collision_filter"] = [8, 3]
    add_body(scene, "table", table, [0, 0, -0.01], static=True)
    groups = {"table/collision_0": [8, 3]}
    for i in (1, 2):
        asset = primitive_asset(f"part{i}", [0.02] * 3, "#a08040", mass=0.01)
        asset["collision"][0]["collision_filter"] = [4, 7]
        asset["collision"].append(
            {"shape": "sphere", "size": [0.001] * 3, "collision_filter": [1, 8]}
        )
        add_body(scene, f"part{i}", asset, [i * 0.03, 0, 0.02])
        groups[f"part{i}/collision_0"] = [4, 7]
        groups[f"part{i}/collision_1"] = [1, 8]
    add_body(
        scene,
        "undeclared",
        primitive_asset("undeclared", [0.02] * 3, "#808080", mass=0.01),
        [0.1, 0, 0.02],
    )
    groups["undeclared/collision_0"] = None
    model, _ = build_model(scene, "cpu", robots=False, solver="rigid")
    backend = RigidSolver(model, use_native_contacts=True)
    original_model = backend.rigid_model
    original_data = backend.rigid_data
    qpos = backend.rigid_data.qpos.numpy().copy()
    shape_masks = {
        model.shape_label.index(label): masks
        for label, masks in groups.items()
        if masks is not None
    }
    apply_native_collision_filters(
        SimpleNamespace(backend_solver=backend, cuda_graph_enabled=False), shape_masks
    )
    assert backend.rigid_model is original_model and backend.rigid_data is original_data
    np.testing.assert_array_equal(backend.rigid_data.qpos.numpy(), qpos)
    forward = backend.rigid_geom_to_shape.numpy()[0]
    geoms = {model.shape_label[int(s)]: g for g, s in enumerate(forward) if s >= 0}
    candidates = {
        tuple(sorted(map(int, pair)))
        for pair in backend.rigid_model.nxn_geom_pair_filtered.numpy()
    }
    contype = backend.rigid_model.geom_contype.numpy()
    conaffinity = backend.rigid_model.geom_conaffinity.numpy()
    for first, second in combinations(groups, 2):
        if first.split("/")[0] == second.split("/")[0]:
            continue
        a, b = groups[first], groups[second]
        allowed = a is None or b is None or bool(a[0] & b[1] or b[0] & a[1])
        ga, gb = geoms[first], geoms[second]
        actual = bool(contype[ga] & conaffinity[gb] or contype[gb] & conaffinity[ga])
        assert actual is allowed, (first, second)
        assert (tuple(sorted((ga, gb))) in candidates) is allowed, (first, second)


@pytest.mark.gpu
def test_native_compound_supports_contact_the_table_without_its_main_mesh():
    from sim_exam.core.physics import PhysicsEnvironment

    scene = contact_scene()
    scene.config["params"] = {
        "physics_solver": "rigid",
        "rigid_native_contacts": True,
        "cuda_graph_per_substep": True,
        "nconmax": 128,
        "njmax": 256,
    }
    scene.config["limits"] = {"substep_ms": 1, "timeout_s": 2}
    scene.config["tolerance"] = {"position_m": 0.01}
    table = primitive_asset("table", [1, 1, 0.05], "#805030")
    table["collision"][0]["collision_filter"] = [8, 3]
    add_body(scene, "table", table, [0, 0, -0.025], static=True)
    asset = primitive_asset("compound", [0.04, 0.04, 0.06], "#a08040", mass=0.01)
    asset["collision"][0]["collision_filter"] = [4, 7]
    asset["collision"].append(
        {
            "shape": "sphere",
            "size": [0.01] * 3,
            "position": [0, 0, -0.01],
            "collision_filter": [1, 8],
        }
    )
    add_body(scene, "compound", asset, [0, 0, 0.08])
    with PhysicsEnvironment(scene, device="cuda:0", robots=False, mechanisms=[]) as env:
        state = env.step(1.0)
    # The spherical support rests at 15 mm body height. The main mesh would
    # instead stop at 30 mm if Newton's native export reopened its table pair.
    assert state["bodies"]["compound"]["position"][2] == pytest.approx(0.015, abs=0.002)


@pytest.mark.parametrize("solver_kind", ["rigid", "xpbd"])
def test_source_hull_surfaces_survive_fixed_carriers_and_native_export(
    tmp_path, solver_kind
):
    import trimesh

    from sim_exam.core.station import robot_link_poses
    from simphysica.solvers.rigid_solver import RigidSolver
    from simphysica.solvers.rigid_types import GeomType

    carrier = trimesh.creation.icosphere(subdivisions=3, radius=0.04)
    carrier.vertices *= [1, 0.6, 0.4]
    finger = trimesh.creation.icosphere(subdivisions=3, radius=0.03)
    finger.vertices *= [0.3, 0.6, 1]
    carrier.export(tmp_path / "carrier.obj")
    finger.export(tmp_path / "finger.obj")
    urdf = tmp_path / "source.urdf"
    urdf.write_text(
        """<robot name="source_hulls">
  <link name="base_link"><inertial><mass value="0.1"/><inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="link6">
    <inertial><mass value="0.1"/><inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="0.02 0.02 0.02"/></geometry></collision>
  </link>
  <joint name="joint6" type="revolute">
    <parent link="base_link"/><child link="link6"/><origin xyz="0 0 0.1"/>
    <axis xyz="0 0 1"/><limit lower="-2" upper="2" effort="10" velocity="1"/>
  </joint>
  <link name="gripper_base">
    <inertial><mass value="0.1"/><inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><origin xyz="0.01 0.02 0"/><geometry><mesh filename="carrier.obj"/></geometry></collision>
  </link>
  <joint name="carrier_fixed" type="fixed">
    <parent link="link6"/><child link="gripper_base"/><origin xyz="0.02 0 0.02"/>
  </joint>
  <link name="link7">
    <inertial><mass value="0.02"/><inertia ixx="0.0001" iyy="0.0001" izz="0.0001" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><origin xyz="-0.03 0 0.001"/><geometry><mesh filename="finger.obj"/></geometry></collision>
  </link>
  <joint name="joint7" type="prismatic">
    <parent link="gripper_base"/><child link="link7"/><origin xyz="0 0.04 0.03"/>
    <axis xyz="0 0 1"/><limit lower="0" upper="0.05" effort="15" velocity="1"/>
  </joint>
</robot>"""
    )
    material = {
        "friction": [0.7, 0.005, 0.0001],
        "condim": 3,
        "solref": [0.004, 1],
        "solimp": [0.95, 0.99, 0.001, 0.5, 2],
        "priority": 0,
        "gap": 0,
        "margin": 0,
    }
    robot = {
        "id": "left",
        "urdf": str(urdf),
        "position": [0, 0, 0],
        "quaternion": [0, 0, 0, 1],
        "joints": {"joint6": 0.0},
        "gripper_opening": 0.0,
        "collision_hull_vertices": {
            "link6": 8,
            "gripper_base": len(carrier.vertices),
            "link7": len(finger.vertices),
        },
        "source_contact": {
            name: [material] for name in ("link6", "gripper_base", "link7")
        },
    }
    scene = contact_scene()
    scene.robots = [robot]
    model, _ = build_model(scene, "cpu", solver=solver_kind)
    backend = RigidSolver(model)
    m = backend.rigid_model
    measured = backend.rigid_data
    geom_type = m.geom_type.numpy()
    geom_dataid = m.geom_dataid.numpy()[0]
    mesh_vertadr = m.mesh_vertadr.numpy()
    mesh_vertnum = m.mesh_vertnum.numpy()
    mesh_vert = m.mesh_vert.numpy()
    geom_xpos = measured.geom_xpos.numpy()[0]
    geom_xmat = measured.geom_xmat.numpy()[0]
    poses = robot_link_poses(robot)
    expected = {
        "left/link6": (carrier.vertices, poses["gripper_base"], [0.01, 0.02, 0]),
        "left/link7": (finger.vertices, poses["link7"], [-0.03, 0, 0.001]),
    }
    directions = np.random.default_rng(0).normal(size=(256, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    checked = set()
    bodies = model.shape_body.numpy()
    for geom, shape in enumerate(backend.rigid_geom_to_shape.numpy()[0]):
        if shape < 0 or int(geom_type[geom]) != int(GeomType.MESH):
            continue
        name = station_label(model.body_label[bodies[shape]])
        vertices, pose, offset = expected[name]
        original = (np.asarray(vertices) + offset) @ pose[:3, :3].T + pose[:3, 3]
        mesh = int(geom_dataid[geom])
        start, count = int(mesh_vertadr[mesh]), int(mesh_vertnum[mesh])
        exported = mesh_vert[start : start + count]
        exported = exported @ geom_xmat[geom].reshape(3, 3).T + geom_xpos[geom]
        np.testing.assert_allclose(
            (exported @ directions.T).max(axis=0),
            (original @ directions.T).max(axis=0),
            atol=2e-6,
            rtol=0,
            err_msg=name,
        )
        checked.add(name)
    assert checked == set(expected)


def test_plane_body_and_part_transforms_preserve_world_surface_and_native_masks():
    import newton

    from sim_exam.core.contact_filters import apply_native_collision_filters
    from simphysica.solvers.rigid_solver import RigidSolver
    from simphysica.solvers.rigid_types import GeomType

    scene = contact_scene()
    body_rotation = Rotation.from_euler("xyz", [0.3, -0.2, 0.1])
    part_rotation = Rotation.from_euler("xyz", [0.13, -0.21, 0.09])
    body_position = np.array([0.11, 0.07, 0.08])
    part_position = np.array([0.03, -0.01, 0.04])
    surface = primitive_asset("surface", [0.8, 0.6, 0.02], "#805030")
    surface["collision"] = [
        {
            "shape": "plane",
            "size": [0.8, 0.6, 0],
            "position": part_position.tolist(),
            "quaternion": part_rotation.as_quat().tolist(),
            "collision_filter": [8, 3],
        }
    ]
    add_body(
        scene,
        "surface",
        surface,
        body_position.tolist(),
        quaternion=body_rotation.as_quat().tolist(),
        static=True,
    )
    compound = primitive_asset("compound", [0.02] * 3, "#a08040", mass=0.01)
    compound["collision"][0]["collision_filter"] = [4, 7]
    compound["collision"].append(
        {"shape": "sphere", "size": [0.001] * 3, "collision_filter": [1, 8]}
    )
    add_body(scene, "compound", compound, [0.3, 0, 0.2])
    model, _ = build_model(scene, "cpu", robots=False, solver="rigid")
    shape = model.shape_label.index("surface/collision_0")
    assert model.shape_body.numpy()[shape] == -1
    assert model.shape_type.numpy()[shape] == int(newton.GeoType.PLANE)
    backend = RigidSolver(model)
    apply_native_collision_filters(
        SimpleNamespace(backend_solver=backend, cuda_graph_enabled=False),
        model.authored_collision_masks,
    )
    forward = backend.rigid_geom_to_shape.numpy()[0]
    geoms = {model.shape_label[int(s)]: g for g, s in enumerate(forward) if s >= 0}
    geom = geoms["surface/collision_0"]
    m = backend.rigid_model
    measured = backend.rigid_data
    assert int(m.geom_type.numpy()[geom]) == int(GeomType.PLANE)
    expected_origin = body_position + body_rotation.apply(part_position)
    expected_normal = (body_rotation * part_rotation).apply([0, 0, 1])
    actual_normal = measured.geom_xmat.numpy()[0, geom].reshape(3, 3)[:, 2]
    np.testing.assert_allclose(actual_normal, expected_normal, atol=2e-7)
    # A plane's tangential origin is arbitrary; its normal and signed offset
    # fully specify the surface after both transforms have been composed.
    assert np.dot(
        actual_normal, measured.geom_xpos.numpy()[0, geom] - expected_origin
    ) == pytest.approx(0, abs=2e-7)
    candidates = {
        tuple(sorted(map(int, pair)))
        for pair in backend.rigid_model.nxn_geom_pair_filtered.numpy()
    }
    assert tuple(sorted((geom, geoms["compound/collision_0"]))) not in candidates
    assert tuple(sorted((geom, geoms["compound/collision_1"]))) in candidates


def test_planes_require_static_bodies():
    scene = contact_scene()
    asset = primitive_asset("moving-plane", [0.2, 0.2, 0.01], "#808080", mass=0.1)
    asset["collision"][0]["shape"] = "plane"
    add_body(scene, "moving-plane", asset, [0, 0, 0])
    with pytest.raises(ValueError, match="static body"):
        build_model(scene, "cpu", robots=False)


@pytest.mark.gpu
def test_native_cylinder_rests_on_plane_without_millimetre_sink_or_creep():
    from sim_exam.core.physics import PhysicsEnvironment

    scene = contact_scene()
    scene.config.update(
        params={
            "physics_solver": "rigid",
            "rigid_native_contacts": True,
            "cuda_graph_per_substep": True,
            "nconmax": 128,
            "njmax": 256,
            "solver_iterations": 100,
            "impratio": 10,
        },
        limits={"substep_ms": 1, "timeout_s": 3},
        tolerance={"position_m": 0.01},
    )
    surface_z = 0.04
    table = primitive_asset("table", [0.8, 0.6, 0.04], "#805030")
    table["collision"] = [
        {
            "shape": "plane",
            "size": [0.8, 0.6, 0],
            "position": [0, 0, 0.02],
            "friction": 0.4,
            "torsional_friction": 0.01,
            "rolling_friction": 0.001,
            "contact_dimension": 3,
            "contact_solref": [0.02, 1],
            "contact_solimp": [0.9, 0.95, 0.001, 0.5, 2],
            "collision_filter": [1, 3],
            "gap": 0,
            "margin": 0,
        }
    ]
    add_body(scene, "table", table, [0.4, 0, surface_z - 0.02], static=True)
    plate = primitive_asset("plate", [0.064, 0.064, 0.004], "#80a0c0", mass=0.02)
    plate["collision"][0].update(
        shape="cylinder",
        friction=0.5,
        torsional_friction=0.01,
        rolling_friction=0.001,
        contact_dimension=4,
        contact_solref=[0.004, 1],
        contact_solimp=[0.95, 0.99, 0.001, 0.5, 2],
        collision_filter=[1, 3],
        gap=0,
        margin=0,
    )
    add_body(scene, "plate", plate, [0.25, 0.04, surface_z + 0.0021])
    positions = []
    with PhysicsEnvironment(scene, device="cuda:0", robots=False, mechanisms=[]) as env:
        for duration in [0.1, 0.4, 1.5]:
            state = env.step(duration)
            positions.append(state["bodies"]["plate"]["position"])
    positions = np.asarray(positions)
    # The source's soft contact permits submillimetre penetration. A finite
    # box's single-point support produced a 2–3 mm sink and sustained creep.
    np.testing.assert_allclose(positions[:, 2], surface_z + 0.002, atol=0.0002)
    np.testing.assert_allclose(positions[:, :2], [[0.25, 0.04]] * 3, atol=0.0002)
