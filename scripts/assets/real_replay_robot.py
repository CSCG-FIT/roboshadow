"""Export a delivery MJCF arm without changing its calibrated link frames.

Each source collision geom remains one URDF collision, so the convex
decomposition of the V100 fingers and housing survives the import. The arm's
world placement is deliberately separate from its base-relative URDF.
"""

from __future__ import annotations

import hashlib
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from scripts.assets.real_replay_materials import HAND_LINKS, write_hand_visual
from sim_exam.paths import asset_root

ARM_EFFORT_LIMIT_NM = (32, 32, 32, 13, 13, 13)


def _numbers(values):
    return " ".join(f"{float(value):.16g}" for value in values)


def _rotation(quaternion):
    return Rotation.from_quat(np.asarray(quaternion)[[1, 2, 3, 0]])


def _origin(parent, position, quaternion):
    # URDF needs an RPY representative, not a unique Euler decomposition.
    # Several calibrated frames are exactly at pitch = pi/2.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Gimbal lock detected", category=UserWarning
        )
        rpy = _rotation(quaternion).as_euler("xyz")
    ET.SubElement(
        parent,
        "origin",
        xyz=_numbers(position),
        rpy=_numbers(rpy),
    )


def _geom_mesh(model, geom):
    """Vertices in the geom frame, including MuJoCo's compiled mesh scaling."""
    import mujoco

    kind = model.geom_type[geom]
    size = model.geom_size[geom]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        vertex = model.mesh_vertadr[mesh]
        face = model.mesh_faceadr[mesh]
        return trimesh.Trimesh(
            model.mesh_vert[vertex : vertex + model.mesh_vertnum[mesh]].copy(),
            model.mesh_face[face : face + model.mesh_facenum[mesh]].copy(),
            process=False,
        )
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return trimesh.creation.box(extents=2 * size)
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return trimesh.creation.icosphere(subdivisions=3, radius=size[0])
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return trimesh.creation.cylinder(
            radius=size[0], height=2 * size[1], sections=32
        )
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return trimesh.creation.capsule(
            radius=size[0], height=2 * size[1], count=[16, 16]
        )
    raise ValueError(f"Unsupported robot geom type: {kind}")


def _material(model, geom):
    return {
        "name": model.geom(geom).name,
        "condim": int(model.geom_condim[geom]),
        "friction": model.geom_friction[geom].tolist(),
        "solref": model.geom_solref[geom].tolist(),
        "solimp": model.geom_solimp[geom].tolist(),
        "margin": float(model.geom_margin[geom]),
        "gap": float(model.geom_gap[geom]),
        "priority": int(model.geom_priority[geom]),
        "solmix": float(model.geom_solmix[geom]),
    }


def _joint_actuation(model, joint, name):
    """Combine source position/velocity servos with the official arm limits."""
    import mujoco

    kp, kd, force = 0.0, 0.0, 0.0
    for actuator in range(model.nu):
        if (
            model.actuator_trntype[actuator] != mujoco.mjtTrn.mjTRN_JOINT
            or model.actuator_trnid[actuator, 0] != joint
        ):
            continue
        if not np.array_equal(model.actuator_gear[actuator], [1, 0, 0, 0, 0, 0]):
            raise ValueError(f"Unsupported actuator gearing for {name}")
        gain = float(model.actuator_gainprm[actuator, 0])
        bias = model.actuator_biasprm[actuator, :3]
        if np.allclose(bias, [0, -gain, 0], atol=1e-12, rtol=0):
            kp += gain
        elif np.allclose(bias, [0, 0, -gain], atol=1e-12, rtol=0):
            kd += gain
        else:
            raise ValueError(f"Unsupported actuator bias for {name}")
        if model.actuator_forcelimited[actuator]:
            force = max(
                force, float(np.max(np.abs(model.actuator_forcerange[actuator])))
            )
    number = int(name.removeprefix("joint"))
    return {
        "kp": kp,
        "kd": kd,
        # The source's 200 Nm arm servos are reconstruction settings, not the
        # hardware's capability. Keep the benchmark's official torque limits.
        "effort_limit": ARM_EFFORT_LIMIT_NM[number - 1]
        if number <= 6
        else force or 15.0,
    }


def import_robot(model, side, destination):
    """Write one arm below ``destination/robot`` and return scene robot fields.

    The caller supplies its world position, initial measured joints and actuation
    settings. Returned collision materials follow the URDF collision order for
    each link, and preserve the original geom names for unambiguous matching.
    """
    import mujoco

    if side not in {"left", "right"}:
        raise ValueError(f"Unknown arm side: {side}")
    destination = Path(destination)
    relative = destination.resolve().relative_to(asset_root().resolve())
    output = destination / "robot"
    output.mkdir(parents=True, exist_ok=True)
    prefix = f"{side}_"
    base = model.body(f"{side}_base_link").id
    bodies = [base]
    for body in range(base + 1, model.nbody):
        if model.body_parentid[body] in bodies:
            bodies.append(body)
    names = {}
    for body in bodies:
        name = model.body(body).name
        if not name.startswith(prefix):
            raise ValueError(f"Unexpected body in {side} arm: {name}")
        names[body] = name[len(prefix) :]
    root = ET.Element("robot", name=f"real_replay_{side}")
    limits, dynamics, materials, visuals, hulls = {}, {}, {}, {}, {}
    actuation, joint_nodes, mimics = {}, {}, {}
    for body in bodies:
        name = names[body]
        link = ET.SubElement(root, "link", name=name)
        inertial = ET.SubElement(link, "inertial")
        _origin(inertial, model.body_ipos[body], model.body_iquat[body])
        ET.SubElement(inertial, "mass", value=f"{model.body_mass[body]:.16g}")
        inertia = model.body_inertia[body]
        ET.SubElement(
            inertial,
            "inertia",
            ixx=f"{inertia[0]:.16g}",
            iyy=f"{inertia[1]:.16g}",
            izz=f"{inertia[2]:.16g}",
            ixy="0",
            ixz="0",
            iyz="0",
        )
        start, count = model.body_geomadr[body], model.body_geomnum[body]
        geom_ids = range(start, start + count)
        collisions = [
            g for g in geom_ids if model.geom_contype[g] or model.geom_conaffinity[g]
        ]
        visible = [g for g in geom_ids if g not in collisions] or collisions
        materials[name] = []
        visual_meshes = []
        for geom in geom_ids:
            mesh = _geom_mesh(model, geom)
            is_collision = geom in collisions
            transform = np.eye(4)
            transform[:3, :3] = _rotation(model.geom_quat[geom]).as_matrix()
            transform[:3, 3] = model.geom_pos[geom]
            if is_collision:
                filename = f"{side}-{name}-{geom}.obj"
                element = ET.SubElement(link, "collision", name=model.geom(geom).name)
                _origin(element, model.geom_pos[geom], model.geom_quat[geom])
                mesh.export(output / filename)
                geometry = ET.SubElement(element, "geometry")
                ET.SubElement(geometry, "mesh", filename=filename)
                materials[name].append(_material(model, geom))
                if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                    hulls[name] = max(
                        hulls.get(name, 4), len(mesh.convex_hull.vertices)
                    )
            if geom in visible:
                mesh.apply_transform(transform)
                material = model.geom_matid[geom]
                rgba = (
                    model.mat_rgba[material] if material >= 0 else model.geom_rgba[geom]
                )
                mesh.visual = trimesh.visual.TextureVisuals(
                    material=trimesh.visual.material.PBRMaterial(
                        name=model.geom(geom).name,
                        baseColorFactor=np.rint(np.clip(rgba, 0, 1) * 255).astype(int),
                        metallicFactor=0.0,
                        roughnessFactor=0.65,
                    ),
                )
                visual_meshes.append(mesh)
        if visual_meshes:
            # The visual override is one complete link. A single URDF visual
            # avoids rendering that override once per original MJCF geom.
            filename = f"{side}-{name}-visual.obj"
            trimesh.util.concatenate(visual_meshes).export(
                output / filename, include_texture=False
            )
            visual = ET.SubElement(link, "visual", name=f"{side}_{name}_visual")
            _origin(visual, [0, 0, 0], [1, 0, 0, 0])
            geometry = ET.SubElement(visual, "geometry")
            ET.SubElement(geometry, "mesh", filename=filename)
            visual_path = output / f"{side}-{name}.glb"
            payload = trimesh.Scene(visual_meshes).export(file_type="glb")
            if name in HAND_LINKS:
                visuals[name], _ = write_hand_visual(payload, name, visual_path)
            else:
                visual_path.write_bytes(payload)
                visuals[name] = {
                    "parts": [
                        {
                            "path": str(relative / "robot" / visual_path.name),
                            "sha256": hashlib.sha256(payload).hexdigest(),
                        }
                    ],
                }
        if body == base:
            if model.body_jntnum[body]:
                raise ValueError("Robot base must be fixed")
            continue
        joints = model.body_jntnum[body]
        if joints > 1:
            raise ValueError(f"Multiple joints on robot link {name}")
        joint_id = model.body_jntadr[body] if joints else None
        if joints:
            if np.max(np.abs(model.jnt_pos[joint_id])) > 1e-10:
                raise ValueError(f"Nonzero joint pivot on robot link {name}")
            joint_name = model.joint(joint_id).name.removeprefix(prefix)
            kind = model.jnt_type[joint_id]
            if kind == mujoco.mjtJoint.mjJNT_HINGE:
                joint_type = "revolute" if model.jnt_limited[joint_id] else "continuous"
            elif kind == mujoco.mjtJoint.mjJNT_SLIDE:
                joint_type = "prismatic"
            else:
                raise ValueError(f"Unsupported robot joint type: {kind}")
        else:
            joint_name, joint_type = f"{name}_fixed", "fixed"
        joint = ET.SubElement(root, "joint", name=joint_name, type=joint_type)
        if joints:
            joint_nodes[joint_id] = joint
        ET.SubElement(joint, "parent", link=names[model.body_parentid[body]])
        ET.SubElement(joint, "child", link=name)
        _origin(joint, model.body_pos[body], model.body_quat[body])
        if joints:
            coordinate, dof = model.jnt_qposadr[joint_id], model.jnt_dofadr[joint_id]
            if abs(model.qpos0[coordinate]) > 1e-10:
                raise ValueError(f"Nonzero joint reference for {joint_name}")
            ET.SubElement(joint, "axis", xyz=_numbers(model.jnt_axis[joint_id]))
            low, high = model.jnt_range[joint_id]
            ET.SubElement(
                joint,
                "limit",
                lower=f"{low:.16g}",
                upper=f"{high:.16g}",
                effort="15" if joint_type == "prismatic" else "100",
                velocity="1" if joint_type == "prismatic" else "3",
            )
            ET.SubElement(
                joint,
                "dynamics",
                damping=f"{model.dof_damping[dof]:.16g}",
                friction=f"{model.dof_frictionloss[dof]:.16g}",
            )
            limits[joint_name] = [float(low), float(high)]
            dynamics[joint_name] = {
                "armature": float(model.dof_armature[dof]),
                "damping": float(model.dof_damping[dof]),
                "frictionloss": float(model.dof_frictionloss[dof]),
                "limit_solref": model.jnt_solref[joint_id].tolist(),
                "limit_solimp": model.jnt_solimp[joint_id].tolist(),
            }
            actuation[joint_name] = _joint_actuation(model, joint_id, joint_name)
    for equality in range(model.neq):
        if model.eq_type[equality] != mujoco.mjtEq.mjEQ_JOINT:
            continue
        follower, leader = model.eq_obj1id[equality], model.eq_obj2id[equality]
        if follower not in joint_nodes or not model.eq_active0[equality]:
            continue
        if leader not in joint_nodes or np.any(
            np.abs(model.eq_data[equality, 2:5]) > 1e-12
        ):
            raise ValueError("URDF mimic requires a linear equality within one arm")
        name = model.joint(follower).name.removeprefix(prefix)
        target = model.joint(leader).name.removeprefix(prefix)
        offset, multiplier = model.eq_data[equality, :2]
        ET.SubElement(
            joint_nodes[follower],
            "mimic",
            joint=target,
            multiplier=f"{multiplier:.16g}",
            offset=f"{offset:.16g}",
        )
        mimics[name] = {
            "joint": target,
            "multiplier": float(multiplier),
            "offset": float(offset),
            "solref": model.eq_solref[equality].tolist(),
            "solimp": model.eq_solimp[equality].tolist(),
        }
    path = output / f"{side}.urdf"
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="unicode", xml_declaration=True)
    return {
        "urdf": str(relative / "robot" / path.name),
        "joint_limits": limits,
        "joint_dynamics": dynamics,
        "joint_actuation": actuation,
        "joint_mimic": mimics,
        "gravity_compensation": {
            names[body]: float(model.body_gravcomp[body]) for body in bodies
        },
        "collision_materials": materials,
        "collision_hull_vertices": {k: max(48, min(v, 1024)) for k, v in hulls.items()},
        "visual_overrides": visuals,
    }
