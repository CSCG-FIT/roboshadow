"""Simulate a ``Scene`` with the Solver runtime (Newton XPBD or MuJoCo).

``PhysicsEnvironment`` is the only object that owns simulator state. It builds
the model from scene data, advances it in fixed 10 Hz policy steps, reports
measured state through ``snapshot()`` and renders policy observations.

Task-specific physics (driven platforms, switches, liquids, ...) plugs in as
``Mechanism`` objects supplied by the task definition. The environment itself
never checks task identities.

The MuJoCo backends run MuJoCo-Warp and need a CUDA device; only the XPBD
backend (the ``example`` task) also runs on the CPU.
"""

from __future__ import annotations

import copy
import importlib.metadata
import json
from dataclasses import replace
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import geometry_mesh
from sim_exam.core.contacts import ContactCapture, origin_velocities
from sim_exam.core.drops import DropCapture
from sim_exam.core.graph_capture import capture_runtime_graph
from sim_exam.core.scene import Scene, canonical_hash
from sim_exam.core.timing import remaining_substeps
from sim_exam.paths import asset_root, cache_root

POLICY_STEP_S = 0.1
MUJOCO_SOLVERS = {"mujoco", "mujoco_xpbd", "mujoco_sph", "mujoco_xpbd_sph"}
CONTACT_ATTRIBUTES = {
    "contact_dimension",
    "mujoco_solref",
    "mujoco_solref_mode",
    "mujoco_solimp",
    "mujoco_priority",
}


def _collision_filter(values):
    if (
        not isinstance(values, (list, tuple))
        or len(values) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in values)
    ):
        raise ValueError("collision_filter must contain two nonnegative integer masks")
    return tuple(values)


def _contact_attributes(material):
    """Native contact data, inherited by individual collision parts."""
    import warp as wp

    attributes = {}
    if "contact_dimension" in material:
        value = material["contact_dimension"]
        if value not in (1, 3, 4, 6):
            raise ValueError("contact_dimension must be 1, 3, 4 or 6")
        attributes["mujoco:condim"] = value
    if {"mujoco_solref", "mujoco_solref_mode"} & material.keys():
        mode = material.get("mujoco_solref_mode", "raw")
        values = np.asarray(material.get("mujoco_solref"), dtype=float)
        if (
            isinstance(mode, bool)
            or mode not in ("raw", 1)
            or values.shape != (2,)
            or not np.isfinite(values).all()
            or not (np.all(values > 0) or np.all(values < 0))
        ):
            raise ValueError(
                "mujoco_solref must contain two finite values of the same nonzero sign in raw mode"
            )
        attributes.update({"mujoco:solref": wp.vec2(*values), "mujoco:solref_mode": 1})
    if "mujoco_solimp" in material:
        values = np.asarray(material["mujoco_solimp"], dtype=float)
        if (
            values.shape != (5,)
            or not np.isfinite(values).all()
            or not 0 < values[0] <= values[1] < 1
            or values[2] <= 0
            or not 0 < values[3] < 1
            or values[4] < 1
        ):
            raise ValueError(
                "mujoco_solimp must contain a valid five-value impedance curve"
            )
        attributes["mujoco:geom_solimp"] = wp.types.vector(5, wp.float32)(*values)
    if "mujoco_priority" in material:
        value = material["mujoco_priority"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("mujoco_priority must be a nonnegative integer")
        attributes["mujoco:geom_priority"] = value
    return attributes


class Mechanism:
    """Task-specific physics attached to one environment.

    Override only the hooks you need. ``name`` keys the mechanism's entry in
    ``snapshot()["mechanisms"]``. ``solver`` pins a backend ("xpbd" or
    "mujoco") when the mechanism depends on one.

    A snapshot may include ``retry_counts``: cumulative integers keyed by
    checkpoint ID. RewardEvaluator consumes each measured retry exactly once.
    """

    name = "mechanism"
    solver: str | None = None
    joint_reactions = False

    def build(self, builder, scene: Scene, body_ids: dict[str, int]):
        """Add constraints while the Newton model is being built."""

    def attach(self, env: PhysicsEnvironment):
        """Called once after the runtime exists, before the first step."""

    def before_substep(self, env: PhysicsEnvironment, time: float):
        """Drive or measure bodies before every physics substep."""

    def after_step(self, env: PhysicsEnvironment, time: float):
        """Measure after each policy step completes."""

    def before_capture(self, env: PhysicsEnvironment, renderer):
        """Refresh measured visual state only; never move bodies or advance time."""

    def visual_meshes(self, env: PhysicsEnvironment) -> list[dict]:
        """Fixed-topology measured meshes for camera construction.

        Entries contain unique name, measured parent body, local vertices[N,3]
        in metres, triangles[M,3], and optional RGB/RGBA color in [0,255].
        Later before_capture hooks call renderer.set_mesh_vertices with updates.
        """
        return []

    def snapshot(self) -> dict:
        return {}


def _contact_parameters(scene):
    p = scene.config.get("params", {})
    return p.get("contact_stiffness", 2e5), p.get("contact_damping", 100.0)


def _select_solver(scene, mechanisms, requested):
    required = {m.solver for m in mechanisms if m.solver}
    if len(required) > 1:
        raise ValueError(f"Mechanisms require conflicting solvers: {sorted(required)}")
    solver = (
        requested
        or scene.config.get("params", {}).get("physics_solver")
        or next(iter(required), "xpbd")
    )
    if required and solver not in required:
        raise ValueError(f"Mechanisms require the {required.pop()} solver")
    return solver


@lru_cache(maxsize=16)
def _robot_builder(serialized, preserve_base=False, native_mimic=True):
    import newton

    robot = json.loads(serialized)
    source_contact = robot.get("source_contact")
    native_limits = any(
        {"limit_solref", "limit_solimp"} & dynamics.keys()
        for dynamics in robot.get("joint_dynamics", {}).values()
    )

    def set_hull_limit(shape, limit):
        if limit is None:
            return
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 4 <= limit <= 1024
        ):
            raise ValueError(
                "Robot collision hull vertex limits must be integers in [4, 1024]"
            )
        mesh = builder.shape_source[shape]
        if mesh is not None:
            mesh = mesh.copy()
            mesh.maxhullvert = limit
            builder.shape_source[shape] = mesh

    builder = newton.ModelBuilder()
    if source_contact or native_limits:
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    builder.add_urdf(
        str(asset_root() / robot["urdf"]),
        floating=False,
        enable_self_collisions=True,
        mesh_maxhullvert=48,
        force_position_velocity_actuation=True,
        collapse_fixed_joints=not (preserve_base or source_contact),
    )
    # Fixed-joint collapse moves shapes onto surviving bodies without changing
    # shape indices. Keep authored link/part identities before that merge.
    builder.authored_collision_shapes = {}
    for body, label in enumerate(builder.body_label):
        original_link = label.rsplit("/", 1)[-1]
        shapes = [
            s
            for s in builder.body_shapes[body]
            if builder.shape_flags[s] & int(newton.ShapeFlags.COLLIDE_SHAPES)
        ]
        for ordinal, shape in enumerate(shapes):
            builder.authored_collision_shapes[(original_link, ordinal)] = shape
        if source_contact:
            # A fixed carrier can have a denser hull than its parent link.
            # Retain each original part's limit before its body is merged.
            limit = robot.get("collision_hull_vertices", {}).get(original_link)
            for shape in builder.body_shapes[body]:
                if builder.shape_flags[shape] & int(newton.ShapeFlags.COLLIDE_SHAPES):
                    set_hull_limit(shape, limit)
        compensation = robot.get("gravity_compensation", {}).get(original_link)
        if compensation is not None:
            builder.custom_attributes["mujoco:gravcomp"].values[body] = compensation
        materials = robot.get("source_contact", {}).get(label.rsplit("/", 1)[-1])
        if materials is None:
            continue
        if len(shapes) != len(materials):
            raise ValueError("Robot source_contact must match its URDF collision parts")
        for shape, material in zip(shapes, materials):
            friction = material["friction"]
            builder.shape_material_mu[shape] = friction[0]
            builder.shape_material_mu_torsional[shape] = friction[1]
            builder.shape_material_mu_rolling[shape] = friction[2]
            builder.shape_gap[shape] = material["gap"]
            builder.shape_margin[shape] = material["margin"]
            attributes = _contact_attributes(
                {
                    "contact_dimension": material["condim"],
                    "mujoco_solref": material["solref"],
                    "mujoco_solimp": material["solimp"],
                    "mujoco_priority": material["priority"],
                }
            )
            for name, value in attributes.items():
                builder.custom_attributes[name].values[shape] = value
    if preserve_base:
        # Keep the base as a distinct fixed body so MuJoCo can exclude its
        # contact with link1. Other fixed attachments keep their merged inertia.
        base_joints = [
            index
            for index, child in enumerate(builder.joint_child)
            if builder.body_label[child].rsplit("/", 1)[-1] == "base_link"
        ]
        builder.collapse_fixed_joints(joints_to_keep=base_joints)
    elif source_contact:
        builder.collapse_fixed_joints()
    for link, parts in robot.get("collision_additions", {}).items():
        index = next(
            index
            for index, label in enumerate(builder.body_label)
            if label.rsplit("/", 1)[-1] == link
        )
        first_shape = len(builder.shape_body)
        _add_shapes(
            builder,
            index,
            {"id": f"{robot['id']}/{link}/hardware"},
            {"color": "#555555", "collision": parts},
            replace(builder.default_shape_cfg, density=0),
            {},
        )
        for ordinal in range(len(parts)):
            builder.authored_collision_shapes[(f"{link}/hardware", ordinal)] = (
                first_shape + ordinal
            )
    # Collapsing a fixed carrier merges its shapes into the parent body. Apply
    # the surviving joint's parent filter to the complete merged shape set;
    # otherwise compound gripper guides collide with their own sliding fingers.
    for joint, enabled in enumerate(builder.joint_collision_filter_parent):
        parent, child = builder.joint_parent[joint], builder.joint_child[joint]
        if enabled and parent >= 0 and child >= 0:
            for a in builder.body_shapes[parent]:
                for b in builder.body_shapes[child]:
                    builder.add_shape_collision_filter_pair(a, b)
    for shape, body in enumerate(builder.shape_body):
        label = builder.body_label[body].rsplit("/", 1)[-1] if body >= 0 else ""
        hull_limit = (
            None
            if source_contact
            else robot.get("collision_hull_vertices", {}).get(label)
        )
        set_hull_limit(shape, hull_limit)
        if body >= 0 and builder.body_label[body].rsplit("/", 1)[-1] in {
            "link7",
            "link8",
        }:
            for key, attribute in (
                # Sliding friction of every finger shape, foam pads included.
                ("finger_friction", "shape_material_mu"),
                ("finger_rolling_friction", "shape_material_mu_rolling"),
                ("finger_torsional_friction", "shape_material_mu_torsional"),
            ):
                if key in robot.get("contact", {}):
                    coefficient = float(robot["contact"][key])
                    if not np.isfinite(coefficient) or coefficient < 0:
                        raise ValueError(f"{key} must be finite and nonnegative")
                    getattr(builder, attribute)[shape] = coefficient
            if "finger_priority" in robot.get("contact", {}):
                # A higher priority makes MuJoCo take the finger's friction
                # alone instead of the larger of the two geoms' values.
                for name, value in _contact_attributes(
                    {"mujoco_priority": robot["contact"]["finger_priority"]}
                ).items():
                    builder.custom_attributes[name].values[shape] = value
            mesh = builder.shape_source[shape]
            if mesh is not None and not source_contact:
                # Their 122-vertex hulls contain the gripping faces. Reducing
                # them to 48 vertices moves surfaces by up to 1.7 mm, which is
                # larger than the tightest task clearance.
                mesh = mesh.copy()
                mesh.maxhullvert = hull_limit or 128
                builder.shape_source[shape] = mesh
    builder.approximate_meshes(method="convex_hull", raise_on_failure=True)
    for key, attribute in [
        ("stiffness", "shape_material_ke"),
        ("damping", "shape_material_kd"),
        ("gap", "shape_gap"),
    ]:
        if key in robot.get("contact", {}):
            value = float(robot["contact"][key])
            if not np.isfinite(value) or value < 0 or (key != "gap" and value == 0):
                raise ValueError(
                    f"Robot contact {key} must be finite and {'nonnegative' if key == 'gap' else 'positive'}"
                )
            values = getattr(builder, attribute)
            values[:] = [value] * len(values)
    targets = {
        "joint7": robot["gripper_opening"] / 2,
        "joint8": -robot["gripper_opening"] / 2,
        **robot["joints"],
    }
    commands = dict(targets)
    if "gripper_command_opening" in robot:
        opening = robot["gripper_command_opening"]
        commands.update(joint7=opening / 2, joint8=-opening / 2)
    for index, label in enumerate(builder.joint_label):
        name = label.rsplit("/", 1)[-1]
        if name not in targets:
            continue
        q = builder.joint_q_start[index]
        dof = builder.joint_qd_start[index]
        builder.joint_q[q] = targets[name]
        initial_velocity = float(robot.get("joint_velocities", {}).get(name, 0.0))
        if not np.isfinite(initial_velocity):
            raise ValueError("Initial joint velocities must be finite")
        builder.joint_qd[dof] = initial_velocity
        builder.joint_target_q[q] = commands[name]
        # Without a joint_actuation drive (the real rig gives every joint
        # one), a joint keeps a generic position PD and the URDF's effort.
        builder.joint_target_ke[dof] = 3000
        builder.joint_target_kd[dof] = 150
        if name in robot.get("joint_limits", {}):
            builder.joint_limit_lower[dof], builder.joint_limit_upper[dof] = robot[
                "joint_limits"
            ][name]
        dynamics = robot.get("joint_dynamics", {}).get(name)
        if dynamics is not None:
            builder.joint_armature[dof] = dynamics["armature"]
            builder.joint_damping[dof] = dynamics["damping"]
            native = _contact_attributes(
                {
                    f"mujoco_{field}": dynamics[f"limit_{field}"]
                    for field in ("solref", "solimp")
                    if f"limit_{field}" in dynamics
                }
            )
            for source, target in (
                ("mujoco:solref", "mujoco:solreflimit"),
                ("mujoco:solref_mode", "mujoco:solreflimit_mode"),
                ("mujoco:geom_solimp", "mujoco:solimplimit"),
            ):
                if source in native:
                    builder.custom_attributes[target].values[dof] = native[source]
        drive = robot.get("joint_actuation", {}).get(name)
        if (
            name in {"joint7", "joint8"}
            and robot.get("joint_mimic")
            and not native_mimic
        ):
            # Without MuJoCo's native joint equality (XPBD) the V100's
            # follower finger has no drive, and its undamped joint7 drive
            # (kd 0) oscillates by 15 mm there: both fingers keep the
            # generic PD instead.
            drive = None
        if drive is not None:
            values = [drive[key] for key in ("kp", "kd", "effort_limit")]
            if not all(np.isfinite(v) and v >= 0 for v in values) or values[2] == 0:
                raise ValueError(
                    "Joint actuation needs finite nonnegative gains and a positive effort limit"
                )
            builder.joint_target_ke[dof], builder.joint_target_kd[dof] = values[:2]
            builder.joint_effort_limit[dof] = values[2]
    return builder


def _add_body(builder, body, asset, *, fixed_static):
    import newton
    import warp as wp

    mass = 0.0 if body["static"] else body["mass"]
    size = np.asarray(asset["size"])
    inertia = np.diag(mass / 12 * (np.sum(size**2) - size**2))
    if "inertia" in asset and mass > 0:
        inertia = np.asarray(asset["inertia"], dtype=float) * (mass / asset["mass"])
    if "particle_radius" in asset:
        inertia = np.eye(3) * 0.4 * mass * asset["particle_radius"] ** 2
    constructor = (
        builder.add_link
        if "joint" in body or (body["static"] and fixed_static)
        else builder.add_body
    )
    index = constructor(
        label=body["id"],
        xform=wp.transform(body["position"], body["quaternion"]),
        mass=mass,
        inertia=inertia,
        com=wp.vec3(*body.get("center_of_mass", [0, 0, 0])),
        lock_inertia=True,
        is_kinematic=(not fixed_static) if body["static"] else body["kinematic"],
    )
    if "linear_velocity" in body or "angular_velocity" in body:
        # Newton's world-root FREE joint stores linear COM velocity followed
        # by world angular velocity, independently of the body's origin/COM
        # offset. These authored initial conditions are not runtime controls.
        if body["static"] or body["kinematic"] or "joint" in body:
            raise ValueError("Initial body velocity requires a dynamic free body")
        linear = np.asarray(body.get("linear_velocity", [0, 0, 0]), dtype=float)
        angular = np.asarray(body.get("angular_velocity", [0, 0, 0]), dtype=float)
        if (
            linear.shape != (3,)
            or angular.shape != (3,)
            or not np.isfinite(linear).all()
            or not np.isfinite(angular).all()
        ):
            raise ValueError("Initial body velocities must be finite 3-D vectors")
        start = builder.joint_qd_start[-1]
        builder.joint_qd[start : start + 6] = [*linear, *angular]
    pose = wp.transform(body["position"], body["quaternion"])
    if fixed_static and body["static"] and "joint" not in body:
        # MuJoCo: weld static fixtures to the world. Independent prescribed
        # bodies that overlap would otherwise generate huge contact forces.
        fixed = builder.add_joint_fixed(
            parent=-1, child=index, parent_xform=pose, label="fixed_" + body["id"]
        )
        builder.add_articulation([fixed])
    if "joint" in body:
        joint = body["joint"]
        if joint["type"] == "d6":
            joint_id = builder.add_joint_d6(
                parent=-1,
                child=index,
                parent_xform=pose,
                linear_axes=[
                    newton.ModelBuilder.JointDofConfig(axis=wp.vec3(axis))
                    for axis in joint.get("linear_axes", [])
                ],
                angular_axes=[
                    newton.ModelBuilder.JointDofConfig(axis=wp.vec3(axis))
                    for axis in joint.get("angular_axes", [])
                ],
                label=body["id"] + "_joint",
            )
            builder.add_articulation([joint_id], label=body["id"] + "_articulation")
            return index
        add_joint = (
            builder.add_joint_prismatic
            if joint["type"] == "prismatic"
            else builder.add_joint_revolute
        )
        joint_id = add_joint(
            parent=-1,
            child=index,
            parent_xform=pose,
            child_xform=wp.transform_identity(),
            axis=wp.vec3(*joint["axis"]),
            limit_lower=joint["lower"],
            limit_upper=joint["upper"],
            damping=joint.get("damping", 0.1),
            target_ke=joint.get("target_ke", 0.0),
            target_kd=joint.get("target_kd", 0.0),
            label=body["id"] + "_joint",
        )
        builder.add_articulation([joint_id], label=body["id"] + "_articulation")
    return index


def _add_shapes(builder, index, body, asset, cfg, mesh_cache, collision_masks=None):
    import newton
    import warp as wp

    _contact_attributes(asset)
    rgb = tuple(int(asset["color"][i : i + 2], 16) / 255 for i in (1, 3, 5))
    for part_index, part in enumerate(asset["collision"]):
        material = {**asset, **part}
        custom_attributes = _contact_attributes(material)
        if "collision_filter" in material:
            mask = _collision_filter(material["collision_filter"])
            if collision_masks is not None:
                collision_masks[len(builder.shape_body)] = mask
        density = part.get("density_kg_m3", cfg.density)
        if not np.isfinite(density) or density < 0:
            raise ValueError("Collision-part density must be finite and nonnegative")
        kwargs = {
            "body": index,
            "cfg": replace(
                cfg,
                density=density,
                mu=part.get("friction", cfg.mu),
                mu_torsional=part.get("torsional_friction", cfg.mu_torsional),
                mu_rolling=part.get("rolling_friction", cfg.mu_rolling),
                gap=part.get("gap", cfg.gap),
                margin=part.get("margin", cfg.margin),
            ),
            "color": rgb,
            "label": f"{body['id']}/collision_{part_index}",
            "xform": wp.transform(
                part.get("position", [0, 0, 0]), part.get("quaternion", [0, 0, 0, 1])
            ),
        }
        mode = part.get("collision_mode", "all")
        if mode not in {"all", "rigid", "fluid"}:
            raise ValueError("collision_mode must be all, rigid or fluid")
        if mode != "all":
            kwargs["cfg"] = replace(
                kwargs["cfg"],
                has_shape_collision=mode == "rigid",
                has_particle_collision=mode == "fluid",
            )
        if custom_attributes:
            kwargs["custom_attributes"] = custom_attributes
        size = part["size"] if "size" in part else None
        if part["shape"] == "plane":
            if not body["static"]:
                raise ValueError("Plane collision parts require a static body")
            pose = wp.transform_multiply(
                wp.transform(body["position"], body["quaternion"]), kwargs.pop("xform")
            )
            normal = wp.quat_rotate(pose.q, wp.vec3(0, 0, 1))
            kwargs["body"] = -1
            builder.add_shape_plane(
                **kwargs,
                plane=(*normal, -wp.dot(normal, pose.p)),
                width=size[0],
                length=size[1],
            )
        elif part["shape"] == "box":
            builder.add_shape_box(
                **kwargs, hx=size[0] / 2, hy=size[1] / 2, hz=size[2] / 2
            )
        elif part["shape"] == "sphere":
            builder.add_shape_sphere(**kwargs, radius=size[0] / 2)
        elif part["shape"] == "capsule":
            builder.add_shape_capsule(
                **kwargs, radius=size[0] / 2, half_height=(size[2] - size[0]) / 2
            )
        elif part["shape"] == "cylinder":
            builder.add_shape_cylinder(
                **kwargs, radius=size[0] / 2, half_height=size[2] / 2
            )
        else:
            key = canonical_hash(part)
            if key not in mesh_cache:
                mesh = geometry_mesh(part)
                if part.get("triangle_mesh", False):
                    # UV seams duplicate vertices in imported glassware. Weld
                    # the physical shell so signed mesh queries see its closed
                    # wall topology; the textured visual stays untouched.
                    mesh.merge_vertices(
                        merge_tex=True, merge_norm=True, digits_vertex=5
                    )
                hull_options = {}
                # Authored convex parts already are the collision model.
                # Raise the default cap only when it would discard vertices.
                if (
                    part["shape"] == "convex"
                    and len(mesh.vertices) > newton.Mesh.MAX_HULL_VERTICES
                ):
                    hull_options["maxhullvert"] = len(mesh.vertices)
                mesh_cache[key] = newton.Mesh(
                    mesh.vertices,
                    mesh.faces.reshape(-1),
                    compute_inertia=density > 0,
                    **hull_options,
                )
                if "sdf" in part:
                    # Concave contact geometry (screw threads): the exact
                    # surface is sampled as a signed distance field instead
                    # of being replaced by its convex hull.
                    sdf = part["sdf"]
                    band = sdf.get("narrow_band_m", 0.002)
                    mesh_cache[key].build_sdf(
                        max_resolution=sdf.get("max_resolution", 256),
                        narrow_band_range=(-band, band),
                        margin=band,
                        cache_dir=cache_root() / "sdf",
                    )
            # geometry_mesh already applied the part's local transform.
            kwargs["xform"] = wp.transform_identity()
            if "sdf" in part:
                if "contact_gap_m" in part["sdf"]:
                    kwargs["cfg"] = replace(
                        kwargs["cfg"], gap=part["sdf"]["contact_gap_m"]
                    )
                builder.add_shape_mesh(**kwargs, mesh=mesh_cache[key])
            elif part.get("triangle_mesh", False):
                builder.add_shape_mesh(**kwargs, mesh=mesh_cache[key])
            else:
                builder.add_shape_convex_hull(**kwargs, mesh=mesh_cache[key])


def build_model(
    scene: Scene, device="cuda:0", *, robots=True, solver="xpbd", mechanisms=()
):
    """Build a finalized Newton model and the body-name to index map."""
    import newton
    import warp as wp

    builder = newton.ModelBuilder()
    fixed_static = solver in MUJOCO_SOLVERS
    if scene.contact_pairs and (
        not fixed_static
        or not scene.config.get("params", {}).get("mujoco_native_contacts", False)
    ):
        raise ValueError("Explicit contact_pairs require native MuJoCo contacts")
    stiffness, damping = _contact_parameters(scene)
    if any(
        robot.get("source_contact")
        or any(
            {"limit_solref", "limit_solimp"} & dynamics.keys()
            for dynamics in robot.get("joint_dynamics", {}).values()
        )
        for robot in scene.robots
    ) or any(
        CONTACT_ATTRIBUTES & item.keys()
        for asset in scene.assets.values()
        for item in [asset, *asset["collision"]]
    ):
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    tolerance = scene.config.get("tolerance", {}).get("position_m", 0.01)
    gap = scene.config.get("params", {}).get("contact_gap", min(0.0001, tolerance / 10))
    body_ids, mesh_cache, collision_masks, collision_shapes = {}, {}, {}, {}

    def register_shape(body, ordinal, shape):
        key = (body, ordinal)
        if key in collision_shapes:
            raise ValueError(f"Ambiguous contact-pair endpoint: {body}[{ordinal}]")
        collision_shapes[key] = shape

    for body in scene.bodies:
        asset = scene.assets[body["asset_id"]]
        index = _add_body(builder, body, asset, fixed_static=fixed_static)
        body_ids[body["id"]] = index
        cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0,
            mu=asset.get("friction", 0.7),
            mu_rolling=asset.get("rolling_friction", 0.0001),
            mu_torsional=asset.get("torsional_friction", 0.005),
            ke=stiffness,
            kd=damping,
            margin=0.0,
            gap=gap,
            is_visible=body.get("visible", True),
        )
        first_shape = len(builder.shape_body)
        _add_shapes(builder, index, body, asset, cfg, mesh_cache, collision_masks)
        for ordinal in range(len(asset["collision"])):
            register_shape(body["id"], ordinal, first_shape + ordinal)
    # Immovable fixtures cannot exchange useful collision impulses with each
    # other. Filtering these pairs preserves all robot/object contacts and avoids
    # thousands of redundant tests between the pieces of a compound fixture.
    fixed_ids = {body_ids[b["id"]] for b in scene.bodies if b["static"]}
    fixed_shapes = [i for i, body in enumerate(builder.shape_body) if body in fixed_ids]
    for a, b in combinations(fixed_shapes, 2):
        if builder.shape_body[a] != builder.shape_body[b]:
            builder.add_shape_collision_filter_pair(a, b)
    for mechanism in mechanisms:
        mechanism.build(builder, scene, body_ids)
    if robots:
        for robot in scene.robots:
            keys = (
                "id",
                "urdf",
                "joints",
                "joint_velocities",
                "gripper_opening",
                "gripper_command_opening",
                "joint_limits",
                "contact",
                "collision_hull_vertices",
                "collision_additions",
                "source_contact",
                "joint_dynamics",
                "joint_actuation",
                "joint_mimic",
                "gravity_compensation",
            )
            local = _robot_builder(
                json.dumps({k: robot[k] for k in keys if k in robot}, sort_keys=True),
                # MuJoCo exclusions act on bodies; merging the base into the
                # world would lose its exclusion with link1.
                preserve_base=solver in MUJOCO_SOLVERS,
                native_mimic=solver in MUJOCO_SOLVERS,
            )
            first_shape = len(builder.shape_body)
            builder.add_builder(
                local,
                xform=wp.transform(robot["position"], robot["quaternion"]),
                label_prefix=robot["id"],
            )
            for (link, ordinal), shape in local.authored_collision_shapes.items():
                register_shape(f"{robot['id']}/{link}", ordinal, first_shape + shape)
            # The base is bolted to the rig: the recorded bases sit below the
            # fitted tabletop, inside the table and the mounting plate. Static
            # pairs are excluded here too, also for Newton's own collision
            # pipeline, which does not apply MuJoCo's parent-body filter.
            for shape in range(first_shape, len(builder.shape_body)):
                body = builder.shape_body[shape]
                if (
                    body >= 0
                    and builder.body_label[body].rsplit("/", 1)[-1] == "base_link"
                ):
                    for fixed in fixed_shapes:
                        builder.add_shape_collision_filter_pair(shape, fixed)
            if "collision_filter" in robot:
                mask = _collision_filter(robot["collision_filter"])
                collision_masks.update(
                    {
                        i: mask
                        for i in range(first_shape, len(builder.shape_body))
                        if builder.shape_flags[i]
                        & int(newton.ShapeFlags.COLLIDE_SHAPES)
                    }
                )
    # MuJoCo allows a pair when either geom's type intersects the other's
    # affinity. Undeclared shapes retain the shared station's default policy.
    groups = {}
    for shape, mask in collision_masks.items():
        groups.setdefault(mask, []).append(shape)
    for first_mask, second_mask in combinations(list(groups), 2):
        if first_mask[0] & second_mask[1] or second_mask[0] & first_mask[1]:
            continue
        for first in groups[first_mask]:
            for second in groups[second_mask]:
                builder.add_shape_collision_filter_pair(first, second)
    for mask, shapes in groups.items():
        if not mask[0] & mask[1]:
            for first, second in combinations(shapes, 2):
                builder.add_shape_collision_filter_pair(first, second)
    if scene.contact_pairs:
        from solver.runtime import add_mujoco_contact_pairs

        pairs = []
        omitted_robot_prefixes = (
            tuple(f"{robot['id']}/" for robot in scene.robots) if not robots else ()
        )
        for pair in scene.contact_pairs:
            if not isinstance(pair, dict):
                raise ValueError("Each contact pair must be a mapping")
            resolved = dict(pair)
            omitted = False
            for field in ("shape0", "shape1"):
                endpoint = pair.get(field)
                if (
                    not isinstance(endpoint, dict)
                    or set(endpoint) != {"body", "collision"}
                    or not isinstance(endpoint["body"], str)
                    or isinstance(endpoint["collision"], bool)
                    or not isinstance(endpoint["collision"], int)
                    or endpoint["collision"] < 0
                ):
                    raise ValueError(
                        "Contact-pair endpoints require body and nonnegative collision ordinal"
                    )
                key = (endpoint["body"], endpoint["collision"])
                shape = collision_shapes.get(key)
                if (
                    shape is None
                    and endpoint["body"] not in body_ids
                    and endpoint["body"].startswith(omitted_robot_prefixes)
                ):
                    # robots=False projects out the declared robots and their
                    # contacts. Still validate the other endpoint: an unknown
                    # object or malformed endpoint must not be hidden by this.
                    omitted = True
                    continue
                if shape is None or not builder.shape_flags[shape] & int(
                    newton.ShapeFlags.COLLIDE_SHAPES
                ):
                    raise ValueError(f"Unknown collision contact-pair endpoint: {key}")
                resolved[field] = shape
            if not omitted:
                pairs.append(resolved)
        add_mujoco_contact_pairs(builder, pairs)
    model = builder.finalize(device=device)
    model.authored_collision_masks = collision_masks
    return model, body_ids


def station_label(label):
    """Newton prefixes URDF bodies with the robot name; expose ``left/link7``."""
    if label.startswith(("left/", "right/")):
        return label.split("/", 1)[0] + "/" + label.rsplit("/", 1)[-1]
    return label


class PhysicsEnvironment:
    """One simulated episode of a scene.

    ``step`` never calls robot hardware and never plans a trajectory: arm motion
    comes only from a policy ``action`` or from joint targets set directly.
    """

    def __init__(
        self,
        scene: Scene,
        *,
        device="cuda:0",
        robots=True,
        solver=None,
        mechanisms=None,
    ):
        from solver.runtime import (
            NewtonPhysicsConfig,
            RigidSimulation,
            RigidSimulationConfig,
        )

        if mechanisms is None:
            from sim_exam.tasks import task_mechanisms

            mechanisms = task_mechanisms(scene)
        self.scene = scene
        self.mechanisms = list(mechanisms)
        self._closed = False
        self._camera_renderer = None
        self._camera_config_hash = None
        self._controller = None
        self._contact_monitor = None
        self._samplers = []
        self._sample_time = None

        solver = _select_solver(scene, self.mechanisms, solver)
        mujoco = solver in MUJOCO_SOLVERS
        if mujoco and not str(device).startswith("cuda"):
            raise ValueError(
                f"The {solver} backend needs a CUDA device, not {device!r}"
            )
        params = scene.config.get("params", {})
        self.solver = solver
        self.model, self.body_ids = build_model(
            scene, device, robots=robots, solver=solver, mechanisms=self.mechanisms
        )
        self.dt = scene.config["limits"]["substep_ms"] / 1000
        # A water mechanism exposes its contiguous SPH particle range after
        # build; other particles remain XPBD deformables (mujoco_xpbd_sph).
        fluid = [
            m.fluid_particle_range
            for m in self.mechanisms
            if getattr(m, "fluid_particle_range", None)
        ]
        if len(fluid) > 1:
            raise ValueError("Only one SPH water range is supported")
        fluid = fluid[0] if fluid else (None, None)
        coupled_robots = [
            robot for robot in scene.robots if robots and robot.get("joint_mimic")
        ]
        self.runtime = RigidSimulation(
            self.model,
            config=RigidSimulationConfig(
                physics=NewtonPhysicsConfig(
                    solver=solver,
                    use_cuda_graph=params.get("cuda_graph_per_substep", False),
                    cuda_graph_host_callbacks=params.get(
                        "cuda_graph_per_substep", False
                    ),
                    cuda_graph_capture_on_init=(
                        not params.get("cuda_graph_per_substep", False)
                        and not self.model.authored_collision_masks
                        and not coupled_robots
                    ),
                    dt=self.dt,
                    iterations=params.get("solver_iterations", 30),
                    sph_method=params.get("sph_method", "wcsph"),
                    sph_density_iterations=params.get("sph_density_iterations", 4),
                    sph_divergence_iterations=params.get(
                        "sph_divergence_iterations", 2
                    ),
                    sph_prune_contacts=params.get("sph_prune_contacts", True),
                    sph_neighbor_cache=params.get("sph_neighbor_cache", True),
                    sph_dt=params.get("sph_dt", 0.00005),
                    sph_density=params.get("sph_density", 998.0),
                    sph_viscosity=params.get("sph_viscosity", 0.001),
                    sph_stiffness=params.get("sph_stiffness", 50000.0),
                    sph_max_iterations=params.get("sph_max_iterations", 100),
                    sph_min_iterations=params.get("sph_min_iterations", 2),
                    sph_density_tolerance=params.get("sph_density_tolerance", 0.001),
                    sph_relaxation=params.get("sph_relaxation", 0.5),
                    sph_fixed_iterations=params.get("sph_fixed_iterations"),
                    sph_particle_start=fluid[0]
                    if solver == "mujoco_xpbd_sph"
                    else None,
                    sph_particle_count=fluid[1]
                    if solver == "mujoco_xpbd_sph"
                    else None,
                    xpbd_joint_linear_relaxation=params.get(
                        "joint_linear_relaxation", 0.7
                    ),
                    xpbd_joint_angular_relaxation=params.get(
                        "joint_angular_relaxation", 0.4
                    ),
                    xpbd_rigid_contact_relaxation=params.get(
                        "xpbd_rigid_contact_relaxation", 0.8
                    ),
                    xpbd_rigid_contact_con_weighting=params.get(
                        "xpbd_rigid_contact_con_weighting", True
                    ),
                    xpbd_angular_damping=params.get("xpbd_angular_damping", 0.0),
                    contact_forces=True,
                    mujoco_solver=params.get("mujoco_solver", "newton"),
                    mujoco_impratio=params.get("mujoco_impratio", 1000.0),
                    mujoco_ls_iterations=params.get("mujoco_ls_iterations", 100),
                    mujoco_noslip_iterations=params.get("mujoco_noslip_iterations", 0),
                    mujoco_noslip_tolerance=params.get("mujoco_noslip_tolerance", 1e-6),
                    mujoco_cone=params.get("mujoco_cone", "elliptic"),
                    mujoco_integrator=params.get("mujoco_integrator", "implicitfast"),
                    mujoco_block_solve=params.get("mujoco_block_solve", False),
                    # Newton's collision pipeline keeps the URDF shape filters;
                    # MuJoCo-Warp's native SAP produced spurious base contacts.
                    mujoco_native_contacts=params.get("mujoco_native_contacts", False),
                    mujoco_enable_multiccd=params.get("mujoco_enable_multiccd", False),
                    joint_reactions=any(m.joint_reactions for m in self.mechanisms),
                    narrow_phase_cooperative=params.get(
                        "narrow_phase_cooperative", True
                    ),
                    narrow_phase_block_dim=params.get("narrow_phase_block_dim", 64),
                    narrow_phase_num_threads=params.get("narrow_phase_num_threads"),
                    broad_phase="sap",
                    rigid_contact_max=16384,
                    max_triangle_pairs=params.get("max_triangle_pairs", 1_000_000),
                    mujoco_nconmax=params.get(
                        "mujoco_nconmax", 2048 if mujoco else 500
                    ),
                    mujoco_njmax=params.get("mujoco_njmax", 8192 if mujoco else 500),
                ),
                diagnostics_interval=1,
            ),
        )
        native_filters = None
        native_couplings = None
        if mujoco and params.get("mujoco_native_contacts", False):
            from sim_exam.core.contact_filters import apply_native_collision_filters

            native_filters = apply_native_collision_filters(
                self.runtime, self.model.authored_collision_masks
            )
        if mujoco and coupled_robots:
            from sim_exam.core.contact_filters import apply_native_joint_couplings

            native_couplings = apply_native_joint_couplings(
                self.runtime, coupled_robots
            )
        self.body_labels = [station_label(label) for label in self.model.body_label]
        self.body_com = self.model.body_com.numpy()
        self.nonzero_com = np.flatnonzero(np.linalg.norm(self.body_com, axis=1) > 0)
        self.shape_bodies = self.model.shape_body.numpy()
        self.inactive_bodies = {
            b["id"] for b in scene.bodies if not b.get("active", True)
        }
        if self.inactive_bodies:
            self.set_bodies_active(self.inactive_bodies, False)
        self.peak_force = 0.0
        self.contact_capture = ContactCapture(scene, self.model, self.body_labels)
        self.drop_capture = DropCapture(
            scene, self.model, self.body_ids, self.body_labels
        )
        contact = _contact_parameters(scene)
        self.metadata = {
            "scene_hash": scene.scene_hash,
            "adapter": "solver.runtime.RigidSimulation",
            "solver": solver,
            "mujoco_solver": params.get("mujoco_solver", "newton") if mujoco else None,
            "newton_version": importlib.metadata.version("newton"),
            "warp_version": importlib.metadata.version("warp-lang"),
            "device": str(self.model.device),
            "cuda_graph_per_substep": self.runtime.cuda_graph_enabled,
            "substep_ms": self.dt * 1000,
            "contact_stiffness": contact[0],
            "contact_damping": contact[1],
            "force_model": "XPBD contact-impulse estimate"
            if solver == "xpbd"
            else "native solver contact force",
            "contact_generation": "mujoco-native"
            if mujoco and params.get("mujoco_native_contacts", False)
            else "newton",
            "robot_collision": "URDF convex hulls; full fingertip hulls; visual meshes retained",
            "static_binding": "fixed joints to world" if mujoco else "kinematic bodies",
            "robot_count": len(scene.robots) if robots else 0,
            "mechanisms": [m.name for m in self.mechanisms],
        }
        if native_filters is not None:
            self.metadata["authored_collision_masks"] = native_filters
        if native_couplings is not None:
            self.metadata.update(native_couplings)
        try:
            for mechanism in self.mechanisms:
                mechanism.attach(self)
            if params.get("cuda_graph_per_substep", False):
                # Hooks may configure contact material scalars. Capture only
                # after they are final, so the graph uses the same parameters
                # as ordinary stepping.
                from sim_exam.core.contact_monitor import ContactMonitor

                self._contact_monitor = ContactMonitor(self)
                capture_runtime_graph(
                    self.runtime, after_substep=self._contact_monitor.capture
                )
                # Capture itself is not a sample. Initialize from restored state.
                self._contact_monitor.capture()
                self.metadata["contact_monitor"] = "cuda_graph_pinned_summary"
                self.metadata["cuda_graph_per_substep"] = (
                    self.runtime.cuda_graph_enabled
                )
        except BaseException:
            self.runtime.close()
            raise

    # -- helpers for mechanisms ---------------------------------------------

    def set_bodies_active(self, identities, active):
        """Enable or disable collision (and dynamics) of named scene bodies."""
        ids = [self.body_ids[name] for name in identities]
        self.runtime.set_shapes_active(
            np.flatnonzero(np.isin(self.shape_bodies, ids)), active
        )
        self.runtime.set_bodies_kinematic(ids, not active)
        (
            self.inactive_bodies.difference_update
            if active
            else self.inactive_bodies.update
        )(identities)

    # -- stepping -------------------------------------------------------------

    def add_sampler(self, period_s, callback):
        """Call ``callback(self, time)`` whenever simulation time is a multiple of ``period_s``.

        Samples are taken between physics substeps, also inside a 0.1 s policy
        step, so a recorder can store measured state faster than the policy
        rate. ``period_s`` must be a whole number of substeps. The callback
        reads measured state only; it must not change it. ``time`` is the
        sample's simulation time (``runtime.time`` advances only after a whole
        step). The current state is sampled at once when it is on the grid.
        """
        interval = round(period_s / self.dt)
        if interval < 1 or not np.isclose(interval * self.dt, period_s):
            raise ValueError("Sample period must be a whole number of physics substeps")
        sampler = {"interval": interval, "callback": callback, "last": None}
        self._samplers.append(sampler)
        self._sample(round(self.runtime.time / self.dt))

    def _sample(self, substep):
        for sampler in self._samplers:
            if substep % sampler["interval"] == 0 and sampler["last"] != substep:
                sampler["last"] = substep
                # Between substeps runtime.time still holds the step start;
                # snapshots taken by the callback report the sample time.
                self._sample_time = substep * self.dt
                try:
                    sampler["callback"](self, self._sample_time)
                finally:
                    self._sample_time = None

    def step(
        self,
        duration=POLICY_STEP_S,
        *,
        action=None,
        action_mode="delta_tcp",
        post_episode=False,
    ):
        """Advance ``duration`` seconds, under one 14-D ``action`` if given.

        ``action_mode="delta_tcp"`` is the delta end-effector command described
        in ``sim_exam/core/task-control.json`` and lasts exactly one 0.1 s
        step. The ``joint`` and ``tcp`` modes give absolute targets approached over
        ``duration``, which must be a whole number of controller periods:
        ``"joint"`` per arm six joint angles (rad) and the jaw opening (m)
        (``ArmController.prepare_joint``); ``"tcp"`` per arm the TCP position
        (m), the wrist's xyz Euler angles (rad) and the jaw opening
        (``ArmController.prepare_tcp``). Stepping past the episode timeout is
        clipped to the deadline. ``post_episode`` lets a diagnostic keep
        stepping a fixed action stream past the timeout; it does not change
        task scoring.

        ``joint_sample`` holds fourteen servo targets with zero target
        velocity for whole physics steps, without the controller's
        interpolation or slew limits. Physical joint constraints, effort
        limits and contact protection remain active. See
        ``ArmController.prepare_joint_sample`` for feedforward encoding.
        """
        if self._closed:
            raise RuntimeError("Physics environment is closed")
        if not isinstance(post_episode, bool):
            raise ValueError("post_episode must be a boolean")
        if action_mode not in {"delta_tcp", "joint", "tcp", "joint_sample"}:
            raise ValueError(
                "action_mode must be 'delta_tcp', 'joint', 'tcp' or 'joint_sample'"
            )
        if (
            action is not None
            and action_mode == "delta_tcp"
            and not np.isclose(duration, POLICY_STEP_S, rtol=0, atol=1e-9)
        ):
            raise ValueError(
                "A delta_tcp action must use one 0.1-second control interval"
            )
        steps = round(duration / self.dt)
        if steps <= 0 or not np.isclose(steps * self.dt, duration):
            raise ValueError("Step duration must be a positive multiple of physics dt")
        start = self.runtime.time
        if action is not None:
            from sim_exam.tasks import task_deadline

            callback = task_deadline(self.scene)
            deadline = (
                callback(self.scene, self.snapshot())
                if callback is not None
                else self.scene.config["limits"]["timeout_s"]
            )
            if deadline is not None and not post_episode:
                steps = min(steps, remaining_substeps(start, deadline, self.dt))
            if steps <= 0:
                return self.snapshot()
            self.controller_kinematics("left")
            if action_mode not in ("joint", "tcp"):
                self._controller.increments.clear()
            if action_mode == "joint":
                self._controller.prepare_joint(self, action, duration)
            elif action_mode == "joint_sample":
                self._controller.prepare_joint_sample(self, action, duration)
            elif action_mode == "tcp":
                self._controller.prepare_tcp(self, action, duration)
            else:
                self._controller.prepare(self, action)
        self.contact_capture.begin(start)
        self.drop_capture.begin(start)

        first_substep = round(start / self.dt)

        def before_substep(index):
            time = start + index * self.dt
            if self._samplers:
                self._sample(first_substep + index)
            if action is not None:
                self._controller.apply(self, index * self.dt)
            # Read the solved previous substep before prescribed-body updates
            # clear the contact buffers, so no impact peak is missed.
            self._measure_contacts(time)
            for mechanism in self.mechanisms:
                mechanism.before_substep(self, time)

        self.runtime.step(steps, before_substep=before_substep)
        if action is not None:
            self._controller.apply(self, self.runtime.time - start, finished=True)
        self._measure_contacts()
        for mechanism in self.mechanisms:
            mechanism.after_step(self, self.runtime.time)
        if self._samplers:
            self._sample(round(self.runtime.time / self.dt))
        return self.snapshot()

    def _measure_contacts(self, time=None):
        time = self.runtime.time if time is None else time
        if self._contact_monitor is not None:
            self._contact_monitor.observe(self, time)
            return
        contacts = self.runtime.get_contacts()
        magnitudes = np.zeros(contacts.count)
        if contacts.count and contacts.force is not None:
            if not np.isfinite(contacts.force).all():
                raise RuntimeError("Physics produced a nonfinite contact wrench")
            magnitudes = np.linalg.norm(contacts.force[:, :3], axis=1)
            self.peak_force = max(self.peak_force, float(magnitudes.max()))
        extra_contacts = []
        wrenches = self.runtime.get_coupling_wrenches()
        if wrenches is not None:
            if not np.isfinite(wrenches).all():
                raise RuntimeError("Physics produced a nonfinite soft-coupling wrench")
            self.metadata["soft_force_model"] = (
                "net per-body material coupling load, world N/Nm"
            )
            for index, wrench in enumerate(wrenches):
                force = float(np.linalg.norm(wrench[:3]))
                self.peak_force = max(self.peak_force, force)
                if force > 1e-6 and self.body_labels[index].startswith(
                    ("left/", "right/")
                ):
                    extra_contacts.append(
                        {
                            "a": self.body_labels[index],
                            "b": "deformable_material",
                            "force": wrench.tolist(),
                        }
                    )
        self.contact_capture.observe(
            time, contacts, magnitudes, extra_contacts=extra_contacts
        )
        self.drop_capture.observe(self, time, contacts, magnitudes)

    # -- measured state ---------------------------------------------------------

    def _contact_pairs(self):
        contacts = self.runtime.get_contacts()
        pairs = []
        for index, (s0, s1) in enumerate(zip(contacts.shape0, contacts.shape1)):
            b0 = int(self.shape_bodies[s0]) if s0 >= 0 else -1
            b1 = int(self.shape_bodies[s1]) if s1 >= 0 else -1
            if b0 == b1:
                continue
            pairs.append(
                {
                    "a": self.body_labels[b0] if b0 >= 0 else "world",
                    "b": self.body_labels[b1] if b1 >= 0 else "world",
                    "force": contacts.force[index].tolist()
                    if contacts.force is not None
                    else [0.0] * 6,
                    "shape_a": self.model.shape_label[s0] if s0 >= 0 else "world",
                    "shape_b": self.model.shape_label[s1] if s1 >= 0 else "world",
                    "point_a": contacts.point0[index].tolist(),
                    "point_b": contacts.point1[index].tolist(),
                    "normal": contacts.normal[index].tolist(),
                }
            )
        return pairs

    def _grippers(self, bodies, native):
        grippers = {}
        q_start = self.model.joint_q_start.numpy()
        coordinates = self.runtime.state.joint_q.numpy()
        targets = self.runtime.joint_position_target_buffer.numpy()
        target_start = (
            q_start
            if len(targets) == self.model.joint_coord_count
            else self.model.joint_qd_start.numpy()
        )
        dof_start = self.model.joint_qd_start.numpy()
        lower = self.model.joint_limit_lower.numpy()
        upper = self.model.joint_limit_upper.numpy()
        for robot in self.scene.robots:
            side = robot["id"]
            fingers = [f"{side}/link7", f"{side}/link8"]
            joints = [
                i
                for i, label in enumerate(self.model.joint_label)
                if station_label(label) in {f"{side}/joint7", f"{side}/joint8"}
            ]
            if not all(f in bodies for f in fingers) or len(joints) != 2:
                continue
            opening = sum(abs(float(coordinates[q_start[i]])) for i in joints)
            commanded = sum(abs(float(targets[target_start[i]])) for i in joints)
            maximum_opening = sum(
                max(abs(float(lower[dof_start[i]])), abs(float(upper[dof_start[i]])))
                for i in joints
            )
            grippers[side] = {
                "finger_bodies": fingers,
                "quaternion": bodies[fingers[0]]["quaternion"],
                "angular_velocity": bodies[fingers[0]]["angular_velocity"],
                "opening": opening,
                "closed": commanded < maximum_opening - 0.005,
                "position": np.mean(
                    [bodies[f]["position"] for f in fingers], axis=0
                ).tolist(),
                "linear_velocity": origin_velocities(
                    native, [self.body_labels.index(f) for f in fingers], self.body_com
                )
                .mean(axis=0)
                .tolist(),
            }
        return grippers

    def snapshot(self):
        """Measured state: bodies, contacts, grippers, incidents and mechanisms."""
        native = self.runtime.get_body_state()
        positions, quaternions = native.position[0], native.orientation[0]
        bodies = {}
        for i, label in enumerate(self.body_labels):
            bodies[label] = {
                "position": positions[i].tolist(),
                "quaternion": quaternions[i].tolist(),
                "linear_velocity": native.linear_velocity[0, i].tolist(),
                "angular_velocity": native.angular_velocity[0, i].tolist(),
            }
            if native.parent_wrench is not None:
                bodies[label]["parent_wrench"] = native.parent_wrench[0, i].tolist()
        for source in self.scene.bodies:
            bodies[source["id"]]["asset_id"] = source["asset_id"]
            bodies[source["id"]]["active"] = source["id"] not in self.inactive_bodies
        for index in self.nonzero_com:
            bodies[self.body_labels[index]]["center_of_mass_position"] = (
                positions[index]
                + Rotation.from_quat(quaternions[index]).apply(self.body_com[index])
            ).tolist()
        time = self.runtime.time if self._sample_time is None else self._sample_time
        return {
            "time": time,
            "physics_frame": self.runtime.frame,
            "control": self._controller.snapshot()
            if self._controller is not None
            else {},
            "bodies": bodies,
            "contacts": self._contact_pairs(),
            "grippers": self._grippers(bodies, native),
            "contact_incidents": self.contact_capture.snapshot(time),
            "drop_events": self.drop_capture.snapshot(time),
            "mechanisms": {m.name: m.snapshot() for m in self.mechanisms},
            "peak_contact_force": self.peak_force,
            "metadata": self.metadata,
        }

    # -- observations -------------------------------------------------------------

    def _prepare_cameras(self, device):
        from sim_exam.core.cameras import CameraRenderer

        if device is None:
            device = self.model.device if self.model.device.is_cuda else "cuda:0"

        if self._closed:
            raise RuntimeError("Physics environment is closed")
        fingerprint = canonical_hash(
            {"cameras": self.scene.cameras, "device": str(device)}
        )
        if (
            self._camera_renderer is not None
            and self._camera_config_hash == fingerprint
        ):
            return
        if self._camera_renderer is not None:
            self._camera_renderer.close()
        self._camera_renderer = CameraRenderer(
            self.scene,
            self.body_labels,
            device=device,
            physical_poses=lambda: self.runtime.state.body_q,
            deformables=[
                mesh
                for mechanism in self.mechanisms
                for mesh in mechanism.visual_meshes(self)
            ],
        )
        self._camera_config_hash = fingerprint
        self.metadata["observations"] = {
            "backend": "Renderer_offline Vulkan RGB + CUDA geometric depth",
            "visual_device": str(self._camera_renderer.device),
            "camera_config_hash": canonical_hash(self.scene.cameras),
            "depth": "optical-axis metres; zero means no hit",
            "wrench": "net finger contact wrench about the TCP in world axes",
        }

    def capture_cameras(self, *, device=None, gbuffer=(), state=None):
        """Administrative RGB, depth and shape-ID frames at the current state.

        ``gbuffer`` names cameras that also return the renderer capture buffers
        (see ``PolicyRenderer.capture``). ``state`` reuses a snapshot just
        taken at the current state.
        """
        self._prepare_cameras(device)
        for mechanism in self.mechanisms:
            mechanism.before_capture(self, self._camera_renderer)
        return self._camera_renderer.capture(
            self.snapshot() if state is None else state, gbuffer=gbuffer
        )

    def observe(self, *, include_wrench=False, device=None):
        """Policy observation at the current state; does not advance physics."""
        from sim_exam.core.observation import (
            contact_wrenches,
            policy_observation,
            proprioception,
        )

        self._prepare_cameras(device)
        state = self.snapshot()
        for mechanism in self.mechanisms:
            mechanism.before_capture(self, self._camera_renderer)
        camera = self._camera_renderer.capture(state)
        return policy_observation(
            self.scene,
            camera.frames,
            camera.time,
            proprioception(state),
            self.arm_joint_positions(),
            wrench=contact_wrenches(state) if include_wrench else None,
        )

    def arm_joint_positions(self):
        """Measured angles of joint1-joint6 of the left, then the right arm (rad)."""
        names = {
            station_label(label): i for i, label in enumerate(self.model.joint_label)
        }
        joints = [
            names[f"{side}/joint{number}"]
            for side in ["left", "right"]
            for number in range(1, 7)
        ]
        coordinates = self.runtime.state.joint_q.numpy()
        return coordinates[self.model.joint_q_start.numpy()[joints]].astype(np.float32)

    def controller_kinematics(self, side):
        """The controller's kinematic chain of one arm (``ArmIK``).

        Creates the controller on first use. Reading it does not advance
        physics or change joint commands.
        """
        if self._closed:
            raise RuntimeError("Physics environment is closed")
        if side not in {"left", "right"}:
            raise ValueError("Controller arm must be left or right")
        if self._controller is None:
            from sim_exam.core.control import ArmController

            self._controller = ArmController(self)
            self.metadata["control"] = copy.deepcopy(self._controller.config)
        return self._controller.arms[side]

    def enable_arm_gate(self, clearance_m=None, table_clearance_m=None):
        """Hold an arm whose next absolute joint or TCP target would bring the two
        arms within ``clearance_m`` of each other (``core.arm_gate``), as the real
        station does for policies driven through XPolicyLab, and, when
        ``table_clearance_m`` is given, one whose hand would go below the table or
        mount plate top plus ``table_clearance_m`` or whose surface would come within
        ``clearance_m`` of the top camera's column, housing or bracket.  Returns the two
        clearances (the second None without a table gate)."""
        from sim_exam.core.arm_gate import (
            CLEARANCE_M,
            ArmGate,
            station_obstacles,
            table_top,
        )

        self.controller_kinematics("left")
        controller = self._controller
        table = None if table_clearance_m is None else table_top(self.scene)
        if table_clearance_m is not None and table is None:
            raise ValueError("the table gate needs a scene with a table")
        controller.gate = ArmGate(
            controller.arms,
            self.scene.robots,
            clearance_m=CLEARANCE_M if clearance_m is None else clearance_m,
            table=table,
            **({} if table is None else {"table_clearance_m": table_clearance_m}),
            obstacles=None if table is None else station_obstacles(self.scene),
        )
        gate = controller.gate
        table_m = None if table is None else gate.table_clearance_m
        self.metadata["arm_gate"] = {
            "clearance_m": gate.clearance_m,
            **({} if table is None else {"table_clearance_m": table_m}),
        }
        return gate.clearance_m, table_m

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._camera_renderer is not None:
                self._camera_renderer.close()
                self._camera_renderer = None
        finally:
            try:
                if self._controller is not None:
                    self._controller.close()
            finally:
                self.runtime.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
