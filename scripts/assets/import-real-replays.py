"""Import the real-robot MuJoCo replay package as the R1-R9 task assets.

  python scripts/assets/import-real-replays.py PACKAGE --captures CAPTURES [--tasks R1 R2 ...]

PACKAGE is the unpacked delivery ``mujoco_replays_9tasks_<date>/`` (MJCF scenes,
accepted replay states and the raw CAN streams of nine teleoperated episodes on
the real dual-Piper rig). For every task this writes ``tasks/<id>/DIRECTORY``
under the asset root:

``scene.json``
    Objects as sim-exam assets (mass, inertia, centre of mass, collision parts,
    visual mesh), their initial poses, per-arm calibrated models and bases,
    recorded cameras, reconstructed tabletop height and source hashes.
``<object>.obj``
    Visual mesh of each object in its body frame.
``teleop.npz``
    The recorded episode as ``env.step(action_mode="joint_sample")`` commands
    on the source physics clock and, for comparison only, the package's accepted object
    trajectory (``reference_*``) in the sim-exam world.

Frames. The package's world is levelled to the tabletop with its origin near
the left arm base; sim-exam's world is levelled the same way and anchored at
the left base (docs/robot.md). The import is the translation that puts the
package's left base on sim-exam's: no rotation, so the tabletop stays level.
Both bases keep their reconstructed orientation.

Robot. Each MJCF arm is exported with its calibrated joint frames, limits
and convex decomposition. Commands use those joint coordinates directly. The
FK check compares the geometric source targets at selected 25 Hz samples, including
flange orientation. Source cameras, per-geom contact laws and collision masks
are imported into the same world frame. Objects are never repositioned during
execution; accepted object states remain reference data only.

Commands. The source capture is generated separately on Slurm;
a verified source capture executes the original controller on its specified
engine, retaining actual inputs and its measured dynamic initial state. Targets are
preserved at the source physics rate, including its node velocity convention.
Velocity feed-forward is explicitly encoded in the position target. Shared
sim-exam motor limits and protection still apply. Jaw commands follow
the source measured/squeeze rule. The source model itself is preserved, rather
than extending a different gripper's travel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from real_replay_commands import load_source_commands  # noqa: E402
from real_replay_robot import import_robot  # noqa: E402

from scripts.assets.real_replay_contacts import (  # noqa: E402
    contact_pairs,
    is_collision,
)
from sim_exam.core.station import robot_link_poses, station_layout  # noqa: E402
from sim_exam.paths import asset_release, asset_root  # noqa: E402

TASKS = {
    "R1": "simple",
    "R2": "build_rotate",
    "R3": "build_both",
    "R4": "stack_cups",
    "R5": "put_plate",
    "R6": "clean_table",
    "R7": "tooth_brush",
    "R8": "hannuo",
    "R9": "holes",
}
SIDES = ("left", "right")
FK_TOLERANCE_M = 1.0e-4
URDF = "robot/piper/piper.urdf"
DIRECTORY = "real-replay-v1"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quat_xyzw(wxyz):
    w, x, y, z = wxyz
    return [float(x), float(y), float(z), float(w)]


def color_hex(rgba):
    return "#" + "".join(
        f"{int(round(255 * float(np.clip(c, 0, 1)))):02x}" for c in rgba[:3]
    )


def urdf_joints():
    """Joint origin rotations and limits of the plain Piper URDF, joint1..joint6."""
    import xml.etree.ElementTree as ET

    root = ET.parse(asset_root() / URDF).getroot()
    rotations, limits = {}, np.zeros((6, 2))
    for joint in root.findall("joint"):
        name = joint.get("name")
        if re.fullmatch(r"joint[1-6]", name):
            rpy = np.fromstring(joint.find("origin").get("rpy", "0 0 0"), sep=" ")
            rotations[int(name[-1])] = Rotation.from_euler("xyz", rpy)
            limit = joint.find("limit")
            limits[int(name[-1]) - 1] = [
                float(limit.get("lower")),
                float(limit.get("upper")),
            ]
    return rotations, limits


def joint_offsets(m, side, origins):
    """Rotation about each joint's z axis folded into the package's link frames."""
    import mujoco

    offsets = []
    for number in range(1, 7):
        body = m.body(f"{side}_link{number}").id
        package = Rotation.from_quat(quat_xyzw(m.body_quat[body]))
        extra = origins[number].inv() * package
        rotvec = extra.as_rotvec()
        if np.linalg.norm(rotvec[:2]) > 1e-4:
            raise ValueError(
                f"{side} joint{number}: offset is not about the joint axis"
            )
        offsets.append(float(rotvec[2]))
        if m.jnt_type[m.body_jntadr[body]] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"{side}_link{number} is not a hinge")
    return np.asarray(offsets)


def body_pose(d, body):
    pose = np.eye(4)
    pose[:3, :3] = d.xmat[body].reshape(3, 3)
    pose[:3, 3] = d.xpos[body]
    return pose


def geom_mesh(m, g):
    import mujoco

    kind = m.geom_type[g]
    size = m.geom_size[g]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh_id = m.geom_dataid[g]
        start, count = m.mesh_vertadr[mesh_id], m.mesh_vertnum[mesh_id]
        face_start, face_count = m.mesh_faceadr[mesh_id], m.mesh_facenum[mesh_id]
        vertices = m.mesh_vert[start : start + count].astype(float)
        faces = m.mesh_face[face_start : face_start + face_count].astype(int)
        mesh = trimesh.Trimesh(vertices, faces, process=False)
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        mesh = trimesh.creation.capsule(
            height=2 * size[1], radius=size[0], count=[12, 12]
        )
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
        mesh = trimesh.creation.box(extents=2 * size[:3])
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        mesh = trimesh.creation.cylinder(
            radius=size[0], height=2 * size[1], sections=32
        )
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=size[0])
    else:
        raise ValueError(f"Unsupported geom type {kind}")
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(quat_xyzw(m.geom_quat[g])).as_matrix()
    transform[:3, 3] = m.geom_pos[g]
    mesh.apply_transform(transform)
    return mesh


def collision_part(m, g):
    """One sim-exam collision part in the body frame for MuJoCo geom ``g``."""
    import mujoco

    kind = m.geom_type[g]
    size = m.geom_size[g]
    common = {
        "position": [float(v) for v in m.geom_pos[g]],
        "quaternion": quat_xyzw(m.geom_quat[g]),
        **contact_material(m, g),
    }
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return {"shape": "box", "size": [float(2 * v) for v in size[:3]], **common}
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return {"shape": "sphere", "size": [float(2 * size[0])] * 3, **common}
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        diameter = float(2 * size[0])
        return {
            "shape": "cylinder",
            "size": [diameter, diameter, float(2 * size[1])],
            **common,
        }
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        diameter = float(2 * size[0])
        return {
            "shape": "capsule",
            "size": [diameter, diameter, float(2 * (size[1] + size[0]))],
            **common,
        }
    # MuJoCo collides meshes as their convex hulls. Keep its analytic
    # primitives analytic, including the thin rack wires and support rims.
    hull = geom_mesh(m, g).convex_hull
    return {
        "shape": "convex",
        "vertices": np.round(hull.vertices, 7).tolist(),
        "faces": hull.faces.tolist(),
        **contact_material(m, g),
    }


def contact_material(m, g):
    """Preserve per-geom contact laws and MuJoCo's bidirectional masks."""
    return {
        "friction": float(m.geom_friction[g, 0]),
        "torsional_friction": float(m.geom_friction[g, 1]),
        "rolling_friction": float(m.geom_friction[g, 2]),
        "contact_dimension": int(m.geom_condim[g]),
        "mujoco_solref": m.geom_solref[g].tolist(),
        "mujoco_solimp": m.geom_solimp[g].tolist(),
        "mujoco_priority": int(m.geom_priority[g]),
        "collision_filter": [int(m.geom_contype[g]), int(m.geom_conaffinity[g])],
        "gap": float(m.geom_gap[g]),
        "margin": float(m.geom_margin[g]),
    }


def import_cameras(m, d, folder, shift):
    """MJCF cameras use OpenGL axes; scene cameras use optical +Z forward."""
    meta = json.loads((folder / "raw/meta.json").read_text())
    measured = {c["role"]: c for c in meta["cameras"]}
    result = {}
    for identity in ("top", "left", "right"):
        source = measured[identity]
        intrinsics = source["intrinsics"]
        index = m.camera(identity if identity == "top" else f"{identity}_wrist").id
        pose = np.eye(4)
        pose[:3, :3] = d.cam_xmat[index].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        pose[:3, 3] = d.cam_xpos[index] + shift
        mount = None
        if identity != "top":
            flange = body_pose(d, m.body(f"{identity}_link6").id)
            flange[:3, 3] += shift
            mount = np.linalg.solve(flange, pose)
        result[identity] = {
            "id": identity,
            "model": source.get("model", "RealSense D435i"),
            "serial": source.get("serial", ""),
            "width": int(intrinsics["width"]),
            "height": int(intrinsics["height"]),
            "near_clip": 0.001,
            "far_clip": 100.0,
            "streams": ["rgb", "depth"] if identity == "top" else ["rgb"],
            "camera_to_world": pose.tolist(),
            "mount_body": None if mount is None else f"{identity}/link6",
            "mount_transform": None if mount is None else mount.tolist(),
            "intrinsics": {
                key: float(intrinsics[value])
                for key, value in [
                    ("fx", "fx"),
                    ("fy", "fy"),
                    ("cx", "ppx"),
                    ("cy", "ppy"),
                ]
            },
            "distortion": {
                "model": intrinsics["model"],
                "coeffs": intrinsics["coeffs"],
            },
        }
    return result


def geom_rgba(m, g):
    material = m.geom_matid[g]
    return m.mat_rgba[material] if material >= 0 else m.geom_rgba[g]


def import_object(m, body, destination, name):
    """Asset dict, visual OBJ path and inertial data of free body ``body``."""
    geoms = range(m.body_geomadr[body], m.body_geomadr[body] + m.body_geomnum[body])
    collision = [g for g in geoms if is_collision(m, g)]
    visual = [g for g in geoms if not is_collision(m, g)] or collision
    parts = [collision_part(m, g) for g in collision]
    meshes = [geom_mesh(m, g) for g in visual]
    combined = trimesh.util.concatenate(meshes)
    combined.export(destination / f"{name}.obj")
    hulls = trimesh.util.concatenate([geom_mesh(m, g) for g in collision])
    bounds = hulls.bounds
    principal = Rotation.from_quat(quat_xyzw(m.body_iquat[body])).as_matrix()
    inertia = principal @ np.diag(m.body_inertia[body]) @ principal.T
    return {
        "color": color_hex(geom_rgba(m, visual[0])),
        "mass": float(m.body_mass[body]),
        "center_of_mass": [float(v) for v in m.body_ipos[body]],
        "inertia": np.round(inertia, 12).tolist(),
        "size": [float(v) for v in bounds[1] - bounds[0]],
        "bounds": np.round(bounds, 7).tolist(),
        "collision": parts,
        "visual_mesh": f"{name}.obj",
        "visual_geoms": len(visual),
        "collision_geoms": len(collision),
    }


def import_task(package, identity, name, origins, layout, capture_root):
    import mujoco

    catalog = json.loads((package / "tasks.json").read_text())[name]
    folder = package / "tasks" / name
    scene_path = folder / catalog["scene"]
    states_path = folder / catalog["states"]
    if digest(states_path) != catalog["source_states_sha256"]:
        raise ValueError(f"{name}: accepted states do not match tasks.json")
    m = mujoco.MjModel.from_xml_path(str(scene_path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    states = np.load(states_path)
    destination = asset_root() / "tasks" / identity.lower() / DIRECTORY
    destination.mkdir(parents=True, exist_ok=True)

    left = body_pose(d, m.body("left_base_link").id)
    shift = np.asarray(layout["left_base_position_m"]) - left[:3, 3]

    robots, offsets, link6 = {}, {}, {}
    for side in SIDES:
        base = body_pose(d, m.body(f"{side}_base_link").id)
        offsets[side] = joint_offsets(m, side, origins)
        robots[side] = {
            **import_robot(m, side, destination),
            "position": (base[:3, 3] + shift).tolist(),
            "quaternion": Rotation.from_matrix(base[:3, :3]).as_quat().tolist(),
            "joint_offsets_rad": offsets[side].tolist(),
        }
        link6[side] = m.body(f"{side}_link6").id
    adr = {
        side: [m.jnt_qposadr[m.joint(f"{side}_joint{i}").id] for i in range(1, 9)]
        for side in SIDES
    }

    # The accepted first top frame is measured after a source physics step.
    # Continue at the following source tick. SDK timestamps remain provenance;
    # elapsed execution time is integer physics ticks, never UNIX-time deltas.
    top_valid = np.abs(states["top"]).sum(axis=1) > 0
    t_top = states["t_top"][top_valid]
    reconstructed = load_source_commands(folder, capture_root)
    source_grid = reconstructed["time"]
    physics_dt = float(reconstructed["physics_dt_s"])
    initial_index = int(reconstructed["initial_source_index"])
    initial = reconstructed["initial_qpos"]
    reference_indices = reconstructed["reference_source_indices_top"][top_valid]
    if np.any(reference_indices < 0) or reference_indices[0] != initial_index:
        raise ValueError("Accepted top frames do not match the captured physical clock")
    final_index = int(reference_indices[-1])
    indices = np.arange(int(reconstructed["source_start_index"]), final_index + 1)
    grid = source_grid[indices]
    start = float(t_top[0])
    command_time = np.arange(len(indices), dtype=float) * physics_dt
    source_positions = np.zeros((len(grid), 14))
    velocities = np.zeros((len(grid), 12))
    pd_ratio = np.zeros(12)
    command_source = "captured_actuator_inputs"
    gripper_sources, limitations = {}, []
    force_requests = np.zeros((len(grid), 2))
    close_limits = np.full((len(grid), 2), 15.0)
    for index, side in enumerate(SIDES):
        arm = slice(7 * index, 7 * index + 6)
        velocity_arm = slice(6 * index, 6 * index + 6)
        source_positions[:, arm] = reconstructed[f"{side}_arm_targets"][indices]
        source_positions[:, 7 * index + 6] = reconstructed[f"{side}_gripper_targets"][
            indices
        ]
        velocities[:, velocity_arm] = reconstructed[f"{side}_arm_velocity_targets"][
            indices
        ]
        pd_ratio[velocity_arm] = [
            robots[side]["joint_actuation"][f"joint{j}"]["kd"]
            / robots[side]["joint_actuation"][f"joint{j}"]["kp"]
            for j in range(1, 7)
        ]
        robot_positions = reconstructed["initial_robot_joint_positions"][index]
        if not np.array_equal(robot_positions, initial[adr[side]]):
            raise ValueError("Captured robot initialization differs from source qpos")
        robots[side]["initial_joint_positions"] = robot_positions.tolist()
        robots[side]["initial_joint_velocities"] = reconstructed[
            "initial_robot_joint_velocities"
        ][index].tolist()
        gripper_sources[side] = "captured_actuator_inputs"
        for suffix, default, output in (
            ("force_request", 0.0, force_requests),
            ("close_limit_N", 15.0, close_limits),
        ):
            key = f"{side}_gripper_{suffix}"
            if key not in states:
                continue
            values = states[key]
            capture_key = f"{side}_gripper_" + (
                "force_request" if suffix == "force_request" else "close_limit"
            )
            output[:, index] = reconstructed[capture_key][indices]
            changed = np.flatnonzero(np.abs(values - default) > 1e-8)
            if len(changed):
                limitations.append(
                    {
                        "control": key,
                        "source_range_N": [float(values.min()), float(values.max())],
                        "source_interval_s": [
                            float(states["control_time"][changed[0]] - start),
                            float(states["control_time"][changed[-1]] - start),
                        ],
                        "reason": (
                            "Source generalized gripper force is retained as reference data and is not applied by the public position action"
                            if suffix == "force_request"
                            else "Source feedback is captured in jaw targets; the public position action cannot enforce its dynamic force limit in current physics"
                        ),
                    }
                )
    # Encode velocity feed-forward in the position servo's public 14-D target.
    # The zero-velocity PD force is algebraically equal before saturation.
    # Physical joint limits and the shared motor force cap still apply; do not
    # clip this effective setpoint to a geometric joint range.
    commands = source_positions.copy()
    for index in range(2):
        commands[:, 7 * index : 7 * index + 6] += (
            velocities[:, 6 * index : 6 * index + 6]
            * pd_ratio[6 * index : 6 * index + 6]
        )
    calibrated = source_positions
    joints = np.broadcast_to(initial[adr["left"] + adr["right"]], (len(grid), 16))
    # Check geometric targets against source FK. The effective PD setpoint is
    # a servo reference, not the robot configuration used to project geometry.
    worst = 0.0
    check = d.__class__(m)
    worst_rotation = 0.0
    fk_rows = np.unique(
        np.r_[
            np.arange(0, len(grid), max(1, round(1 / (25 * physics_dt)))), len(grid) - 1
        ]
    )
    for row in fk_rows:
        for index, side in enumerate(SIDES):
            check.qpos[adr[side]] = joints[row, 8 * index : 8 * index + 8]
            check.qpos[adr[side][:6]] = calibrated[row, 7 * index : 7 * index + 6]
        mujoco.mj_kinematics(m, check)
        for index, side in enumerate(SIDES):
            robot = {
                "urdf": robots[side]["urdf"],
                "position": robots[side]["position"],
                "quaternion": robots[side]["quaternion"],
                "joints": {
                    f"joint{i}": float(source_positions[row, 7 * index + i - 1])
                    for i in range(1, 7)
                },
                "gripper_opening": 0.0,
            }
            ours = robot_link_poses(robot)["link6"]
            theirs = body_pose(check, link6[side])
            worst = max(
                worst, float(np.linalg.norm(ours[:3, 3] - theirs[:3, 3] - shift))
            )
            worst_rotation = max(
                worst_rotation,
                float(
                    (
                        Rotation.from_matrix(ours[:3, :3]).inv()
                        * Rotation.from_matrix(theirs[:3, :3])
                    ).magnitude()
                ),
            )
    if worst > FK_TOLERANCE_M:
        raise ValueError(f"{name}: link6 differs by {worst * 1000:.3f} mm")
    if worst_rotation > 1e-3:
        raise ValueError(
            f"{name}: executed link6 rotation differs by {worst_rotation:.6f} rad"
        )

    objects, reference_ids, reference_adr = [], [], []
    for joint in range(m.njnt):
        if m.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        body = m.jnt_bodyid[joint]
        object_name = m.body(body).name
        a = m.jnt_qposadr[joint]
        captured_body = list(reconstructed["initial_body_names"]).index(object_name)
        pose = reconstructed["initial_body_poses"][captured_body]
        velocity = reconstructed["initial_body_velocities"][captured_body]
        objects.append(
            {
                "id": object_name,
                "position": (pose[:3] + shift).tolist(),
                "quaternion": pose[3:].tolist(),
                "initial_linear_velocity": velocity[:3].tolist(),
                "initial_angular_velocity": velocity[3:].tolist(),
                "initial_velocity_frame": "world; linear at center of mass",
                **import_object(m, body, destination, object_name),
            }
        )
        reference_ids.append(object_name)
        reference_adr.append(a)

    reference = states["top"][top_valid]
    poses = np.zeros((len(reference), len(reference_ids), 7))
    for k, a in enumerate(reference_adr):
        poses[:, k, :3] = reference[:, a : a + 3] + shift
        poses[:, k, 3:6] = reference[:, a + 4 : a + 7]
        poses[:, k, 6] = reference[:, a + 3]

    table_z = float(m.geom_pos[m.geom("table").id][2] + shift[2])
    np.savez_compressed(
        destination / "teleop.npz",
        schema=np.array("sim_exam.real-teleop.v1"),
        command_hz=np.array(round(1 / physics_dt)),
        sample_hz=np.array(25),
        action_mode=np.array("joint_sample"),
        command_time_s=command_time,
        source_time_s=grid,
        source_control_indices=indices,
        source_position_commands=source_positions,
        source_arm_velocity_targets=velocities,
        velocity_to_position_scale_s=pd_ratio,
        position_encoding=np.array(
            "q_eff = q_ref + (kd / kp) * v_ref; velocity target zero"
        ),
        commands=commands,
        source_nominal_gripper_commands=np.stack(
            [
                reconstructed[f"{side}_nominal_gripper_targets"][indices]
                for side in SIDES
            ],
            axis=1,
        ),
        source_gripper_applied_force_N=np.stack(
            [reconstructed[f"{side}_gripper_applied_force"][indices] for side in SIDES],
            axis=1,
        ),
        source_gripper_force_request_N=force_requests,
        source_gripper_close_limit_N=close_limits,
        reference_time_s=(reference_indices - initial_index) * physics_dt,
        reference_sdk_time_s=t_top - start,
        reference_bodies=np.array(reference_ids),
        reference_poses=poses,
    )
    record = {
        "schema": "sim_exam.real-replay-scene.v1",
        "task": identity,
        "recording": name,
        "version": catalog["version"],
        "duration_s": float(len(grid) * physics_dt),
        "physics_dt_s": physics_dt,
        "initial_state_source_index": initial_index,
        "initial_state_sdk_time_s": float(t_top[0]),
        "control_start_source_index": int(indices[0]),
        "control_encoding": "q_eff = q_ref + (kd / kp) * v_ref; source-local velocity conventions; zero velocity target",
        "control_equivalence": "Unsaturated PD algebra only; source position and velocity actuators are independently limited to 200 Nm, while the combined servo uses official 32/13 Nm limits",
        "command_count": int(len(grid)),
        "arm_command_source": command_source,
        "gripper_command_sources": gripper_sources,
        "control_limitations": limitations,
        "world_shift_m": shift.tolist(),
        "cameras": import_cameras(m, d, folder, shift),
        "table_contact": contact_material(m, m.geom("table").id),
        "tabletop_z_m": table_z,
        "robots": robots,
        "initial_openings_m": [
            float(initial[adr[side][6]] - initial[adr[side][7]]) for side in SIDES
        ],
        "fk_max_error_m": worst,
        "fk_max_rotation_error_rad": worst_rotation,
        "objects": objects,
        "source": {
            "package": package.name,
            "scene": catalog["scene"],
            "scene_sha256": digest(scene_path),
            "states": catalog["states"],
            "states_sha256": catalog["source_states_sha256"],
            "gripper_can_sha256": digest(folder / "gripper_can.npz"),
            "state_samples_sha256": digest(folder / "raw/state_samples.npz"),
            "control_reconstruction": reconstructed["provenance"],
        },
    }
    pairs = contact_pairs(m, objects, robots)
    if pairs:
        record["contact_pairs"] = pairs
    (destination / "scene.json").write_text(json.dumps(record, indent=1) + "\n")
    print(
        f"{identity} {name}: {len(objects)} objects, {len(grid)} commands "
        f"({record['duration_s']:.1f} s), link6 FK error {worst * 1e6:.1f} um, "
        f"tabletop z {table_z:.4f} m, {len(pairs)} explicit contact pairs",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument(
        "--captures",
        type=Path,
        required=True,
        help="Verified source controller capture directory",
    )
    parser.add_argument(
        "--tasks", nargs="*", choices=sorted(TASKS), default=sorted(TASKS)
    )
    args = parser.parse_args()
    package = args.package.resolve()
    if not (package / "tasks.json").is_file():
        parser.error("PACKAGE must be the unpacked directory that holds tasks.json")
    if asset_release() is not None:
        parser.error("Import requires a writable development tree (assets dev)")
    origins, _ = urdf_joints()
    layout = station_layout()
    for identity in args.tasks:
        import_task(
            package, identity, TASKS[identity], origins, layout, args.captures.resolve()
        )


if __name__ == "__main__":
    main()
