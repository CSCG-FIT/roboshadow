"""Import the ``house3`` teleop recording on the real rig as the R1 task assets.

  python scripts/assets/import-r1-house3.py SOURCE

SOURCE is the recording extracted on the robot PC by ``extract-r1-house3.py``
(``sources/tasks/real-replay/house3``): ``recording.json`` (the RBX's path,
size and SHA-256, its camera serials and the instruction), ``episode.npz``
(30 Hz frame clock, follower state and teleop action, each left7 then right7:
six joints in rad, then the jaw opening in m) and the top-camera frames the
block poses were fitted on. The blocks, their fitted first and last poses and
their paint are in ``r1-house3.json`` (``fit-r1-house3-poses.py``).

R2-R9 come from a MuJoCo replay package (``import-real-replays.py``); house3
has none, so this writes the same records into ``tasks/r1/real-replay-v1`` of
an assets dev tree from the recording itself:

``scene.json``
    The R2-R9 delivered robot (``tasks/r2``'s import: URDFs, meshes and
    materials, joint dynamics, actuation and contact laws), the recorded
    initial joints and jaw openings, the rig cameras' serials, the tabletop
    contact, and the blocks at their fitted first-frame poses: analytic boxes
    and a convex prism with the painted-wood contact law every R block uses.
``robot/``
    The copied robot files, then its finite inner finger pads rebuilt with
    ``rebuild_finger_pads`` and its calibrated URDFs
    (``calibrate-real-replay-robots.calibrated``).
``scene-finite-pads.json``
    ``scene.json`` with the contacts remapped onto those pads
    (``apply_finger_pads``).
``teleop.npz``
    The teleop action as ``joint_sample`` servo targets on the 1 kHz physics
    clock: linear between the 30 Hz samples, with each segment's velocity as
    feed-forward (``q + kd / kp * v``, the R2-R9 encoding). The follower state
    and the fitted first and last block poses are reference data only.
``<block>.obj``, ``<block>-appearance.glb``, ``appearance-manifest.json``
    Visual meshes wearing the fitted paint of the same teal and orange blocks
    in R3 and the earlier R1 (``station/real-replay-appearance``).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.assets.apply_finger_pads import main as apply_finger_pads  # noqa: E402
from scripts.assets.rebuild_finger_pads import rebuild_finger_pads  # noqa: E402
from sim_exam.paths import asset_release, asset_root, sources_root  # noqa: E402

RECIPE = Path(__file__).with_name("r1-house3.json")
DIRECTORY = "tasks/r1/real-replay-v1"
SIDES = ("left", "right")
COMMAND_HZ = 1000
SAMPLE_HZ = 25


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _module(name):
    spec = importlib.util.spec_from_file_location(
        name.replace("-", "_"), Path(__file__).with_name(f"{name}.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rewrite(value, old, new):
    """``value`` with every string path under ``old`` moved under ``new``."""
    return json.loads(json.dumps(value).replace(old, new))


def load_source(source):
    """The extracted recording, checked for a complete monotonic clock."""
    meta = json.loads((source / "recording.json").read_text())
    with np.load(source / "episode.npz", allow_pickle=False) as data:
        episode = {key: data[key].copy() for key in data.files}
    time, state, action = episode["time_s"], episode["state"], episode["action"]
    if (
        time.ndim != 1
        or len(time) < 2
        or np.any(np.diff(time) <= 0)
        or state.shape != (len(time), 14)
        or action.shape != (len(time), 14)
        or not np.isfinite(state).all()
        or not np.isfinite(action).all()
    ):
        raise ValueError("house3: frame clock, state or action is malformed")
    if len(time) != meta["frame_count"]:
        raise ValueError("house3: episode.npz does not hold every recorded frame")
    return meta, episode


def block_shape(spec, root=None):
    """A block's collision parts, inertial data and visual mesh in its R1 frame.

    The block is a piece of the R2-R9 package (``spec["source"]``: task and body
    of its import), turned by ``rpy_deg`` so that z is up as it stands in the
    finished house, then moved so its collision is centred on the z axis with its
    lowest point at z = 0. Collision parts keep their contact laws.
    """
    root = asset_root() if root is None else root
    task, body = spec["source"]
    folder = root / "tasks" / task.lower() / "real-replay-v1"
    record = json.loads((folder / "scene.json").read_text())
    item = next(o for o in record["objects"] if o["id"] == body)
    rotation = Rotation.from_euler("xyz", spec.get("rpy_deg", [0, 0, 0]), degrees=True)
    if any(part["shape"] != "convex" for part in item["collision"]):
        raise ValueError(f"{task}/{body}: only convex collision parts are moved")
    turned = [rotation.apply(part["vertices"]) for part in item["collision"]]
    points = np.concatenate(turned)
    low, high = points.min(0), points.max(0)
    shift = -np.r_[(low[:2] + high[:2]) / 2, low[2]]
    collision = [
        {
            **part,
            "vertices": np.round(vertices + shift, 9).tolist(),
            "faces": part["faces"],
        }
        for part, vertices in zip(item["collision"], turned)
    ]
    inertia = (
        rotation.as_matrix() @ np.asarray(item["inertia"]) @ rotation.as_matrix().T
    )
    bounds = np.array([low + shift, high + shift])
    mesh = trimesh.load(folder / item["visual_mesh"], force="mesh", process=False)
    transform = np.eye(4)
    transform[:3, :3] = rotation.as_matrix()
    transform[:3, 3] = shift
    mesh.apply_transform(transform)
    shape = {
        "mass": float(item["mass"]),
        "center_of_mass": (rotation.apply(item["center_of_mass"]) + shift).tolist(),
        "inertia": np.round(inertia, 12).tolist(),
        "size": (bounds[1] - bounds[0]).tolist(),
        "bounds": np.round(bounds, 7).tolist(),
        "collision": collision,
        "source": {
            "task": task,
            "body": body,
            "scene_sha256": digest((folder / "scene.json").read_bytes()),
            "rpy_deg": list(spec.get("rpy_deg", [0, 0, 0])),
            "shift_m": shift.tolist(),
        },
    }
    return shape, mesh


def world_pose(recipe, fitted):
    """``[x, y, z, qx, qy, qz, qw]`` of a fitted station pose.

    Fits give x, y and the height above the tabletop of the body origin, the
    heading and, for a block resting on another face, its roll and pitch.
    """
    rotation = Rotation.from_euler(
        "zyx",
        [fitted["yaw_deg"], *fitted.get("pitch_roll_deg", [0.0, 0.0])],
        degrees=True,
    )
    x, y, z = fitted["position_m"]
    return np.r_[x, y, z + recipe["tabletop_z_m"], rotation.as_quat()]


def block_object(name, spec, recipe, pose, destination):
    shape, mesh = block_shape(spec)
    mesh.export(destination / f"{name}.obj")
    return {
        "id": name,
        "position": [float(v) for v in pose[:3]],
        "quaternion": [float(v) for v in pose[3:]],
        "initial_linear_velocity": [0.0, 0.0, 0.0],
        "initial_angular_velocity": [0.0, 0.0, 0.0],
        "initial_velocity_frame": "world; at rest in the first recorded frame",
        "color": recipe["paints"][spec["paint"]]["color"],
        **{key: value for key, value in shape.items() if key != "source"},
        "visual_mesh": f"{name}.obj",
        "visual_geoms": 1,
        "collision_geoms": len(shape["collision"]),
        "shape_source": shape["source"],
    }, mesh


def paint_maps(relative):
    """Base colour, normal and roughness maps embedded in a fitted block GLB."""
    data = (sources_root() / relative).read_bytes()
    size = int.from_bytes(data[12:16], "little")
    document = json.loads(data[20 : 20 + size])
    binary = 20 + size + 8
    material = document["materials"][0]
    pbr = material["pbrMetallicRoughness"]
    indices = {
        "basecolor": pbr["baseColorTexture"]["index"],
        "normal": material["normalTexture"]["index"],
        "roughness": pbr["metallicRoughnessTexture"]["index"],
    }
    maps = {}
    for channel, index in indices.items():
        image = document["images"][document["textures"][index]["source"]]
        view = document["bufferViews"][image["bufferView"]]
        start = binary + view.get("byteOffset", 0)
        maps[channel] = Image.open(
            io.BytesIO(data[start : start + view["byteLength"]])
        ).convert("RGB")
    return maps, digest(data)


def appearance(objects, meshes, recipe, destination):
    helper = _module("prepare-real-replay-appearance")
    paints = {name: paint_maps(p["source"]) for name, p in recipe["paints"].items()}
    entries = {}
    for item in objects:
        name = item["id"]
        paint = recipe["blocks"][name]["paint"]
        maps, source_sha = paints[paint]
        material_name = f"{name}-0-surface"
        paths = {}
        for channel, image in maps.items():
            filename = f"{material_name}-{channel}.png"
            image.save(destination / filename)
            paths[channel] = filename
        textured = helper.texture_mesh(
            meshes[name], maps, recipe["paint_tile_m"], material_name
        )
        scene = trimesh.Scene()
        scene.add_geometry(textured, node_name=material_name)
        blob = trimesh.exchange.gltf.export_glb(scene)
        output = destination / f"{name}-appearance.glb"
        output.write_bytes(blob)
        bounds = trimesh.load(output, force="scene", process=False).bounds
        error = float(np.max(abs(bounds - meshes[name].bounds)))
        if error > 1e-7:
            raise ValueError(f"{name}: export changed visual bounds by {error} m")
        entries[name] = {
            "visual_mesh": output.name,
            "sha256": digest(blob),
            "paint": paint,
            "paint_source": recipe["paints"][paint]["source"],
            "paint_source_sha256": source_sha,
            "materials": [
                {
                    "name": material_name,
                    "color": recipe["paints"][paint]["color"],
                    "maps": paths,
                }
            ],
            "material_extensions_by_name": {},
            "visual_bounds_m": meshes[name].bounds.tolist(),
            "export_bounds_error_m": error,
        }
    return entries


def teleop_commands(episode, robots):
    """1 kHz servo targets linear between the 30 Hz teleop actions."""
    time = episode["time_s"] - episode["time_s"][0]
    action = episode["action"]
    steps = int(np.floor(time[-1] * COMMAND_HZ + 1e-9)) + 1
    grid = np.arange(steps) / COMMAND_HZ
    segment = np.clip(np.searchsorted(time, grid, side="right") - 1, 0, len(time) - 2)
    fraction = (grid - time[segment]) / (time[segment + 1] - time[segment])
    positions = (
        action[segment] * (1 - fraction)[:, None]
        + action[segment + 1] * fraction[:, None]
    )
    slope = (action[segment + 1] - action[segment]) / (
        time[segment + 1] - time[segment]
    )[:, None]
    ratio = np.array(
        [
            robots[side]["joint_actuation"][f"joint{j}"]["kd"]
            / robots[side]["joint_actuation"][f"joint{j}"]["kp"]
            for side in SIDES
            for j in range(1, 7)
        ]
    )
    arms = [7 * i + j for i in range(2) for j in range(6)]
    velocities = slope[:, arms]
    commands = positions.copy()
    commands[:, arms] += velocities * ratio
    return grid, segment, positions, velocities, ratio, commands


def import_house3(source, recipe):
    root = asset_root()
    meta, episode = load_source(source)
    destination = root / DIRECTORY
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    template_directory = f"tasks/{recipe['robot_template'].lower()}/real-replay-v1"
    template = json.loads((root / template_directory / "scene.json").read_text())

    # The robot: the R2-R9 delivered files, without their finite pads.
    robot_source = root / template_directory / "robot"
    for path in sorted(robot_source.rglob("*")):
        relative = path.relative_to(robot_source)
        if path.is_dir() or relative.parts[0] == "finite-pads":
            continue
        target = destination / "robot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            target.write_text(path.read_text().replace(template_directory, DIRECTORY))
        else:
            shutil.copyfile(path, target)
    robots = _rewrite(template["robots"], template_directory, DIRECTORY)
    rig = json.loads(
        (ROOT / "sim_exam/tasks/common/real-rig-calibration.json").read_text()
    )
    state = episode["state"][0]
    for index, side in enumerate(SIDES):
        joints = state[7 * index : 7 * index + 7]
        robots[side].update(
            position=[*rig["bases"][side]["position_m"][:2], recipe["tabletop_z_m"]],
            quaternion=Rotation.from_euler("z", rig["bases"][side]["yaw_rad"])
            .as_quat()
            .tolist(),
            joint_offsets_rad=[0.0] * 6,
            initial_joint_positions=[
                *map(float, joints[:6]),
                float(joints[6] / 2),
                float(-joints[6] / 2),
            ],
            initial_joint_velocities=[0.0] * 8,
        )
        for key in ("finger_pad_contact_faces", "pad_contact_model"):
            robots[side].pop(key, None)

    cameras = copy.deepcopy(template["cameras"])
    for identity, camera in cameras.items():
        recorded = meta["cameras"][identity]
        if recorded["serial"] != rig["cameras"][identity]["serial"]:
            raise ValueError(f"house3: {identity} is not the calibrated camera")
        camera.update(
            serial=recorded["serial"],
            width=recorded["width"],
            height=recorded["height"],
            intrinsics=rig["cameras"][identity]["intrinsics"],
            distortion=rig["cameras"][identity]["distortion"],
            camera_to_world=None,
            mount_transform=None,
        )

    names = list(recipe["blocks"])
    poses = {
        key: {name: world_pose(recipe, recipe["poses"][key][name]) for name in names}
        for key in ("first", "last")
    }
    objects, meshes = [], {}
    for name in names:
        item, mesh = block_object(
            name, recipe["blocks"][name], recipe, poses["first"][name], destination
        )
        objects.append(item)
        meshes[name] = mesh

    grid, segment, positions, velocities, ratio, commands = teleop_commands(
        episode, robots
    )
    frames = [recipe["poses"]["first"]["frame"], recipe["poses"]["last"]["frame"]]
    reference = np.array(
        [[poses[key][name] for name in names] for key in ("first", "last")]
    )
    start = episode["time_s"][0]
    np.savez_compressed(
        destination / "teleop.npz",
        schema=np.array("sim_exam.real-teleop.v1"),
        command_hz=np.array(COMMAND_HZ),
        sample_hz=np.array(SAMPLE_HZ),
        action_mode=np.array("joint_sample"),
        command_time_s=grid,
        source_time_s=grid + start,
        source_control_indices=segment,
        source_position_commands=positions,
        source_arm_velocity_targets=velocities,
        velocity_to_position_scale_s=ratio,
        position_encoding=np.array(
            "q_eff = q_ref + (kd / kp) * v_ref; velocity target zero"
        ),
        commands=commands,
        source_nominal_gripper_commands=positions[:, [6, 13]],
        source_gripper_applied_force_N=np.full((len(grid), 2), np.nan),
        source_gripper_force_request_N=np.zeros((len(grid), 2)),
        source_gripper_close_limit_N=np.array(
            [
                [robots[side]["joint_actuation"]["joint7"]["effort_limit"]]
                for side in SIDES
            ]
        ).T.repeat(len(grid), axis=0),
        source_frame_time_s=episode["time_s"] - start,
        source_state=episode["state"],
        source_action=episode["action"],
        reference_time_s=np.array([episode["time_s"][i] - start for i in frames]),
        reference_sdk_time_s=np.array([episode["time_s"][i] - start for i in frames]),
        reference_frames=np.array(frames),
        reference_bodies=np.array(names),
        reference_poses=reference,
    )

    record = {
        "schema": "sim_exam.real-replay-scene.v1",
        "task": "R1",
        "recording": meta["recording"],
        "version": f"{meta['rbx']['name']} (robobench RBX, direct import)",
        "duration_s": float(len(grid) / COMMAND_HZ),
        "physics_dt_s": 1 / COMMAND_HZ,
        "initial_state_source_index": 0,
        "initial_state_sdk_time_s": float(start),
        "control_start_source_index": 0,
        "control_encoding": "q_eff = q_ref + (kd / kp) * v_ref; q_ref and v_ref linear between the 30 Hz teleop actions; zero velocity target",
        "control_equivalence": "The recorded teleop action (leader arm) at 30 Hz, interpolated to the 1 kHz physics clock; the follower's own firmware filter is not modelled. The servo uses official 32/13 Nm limits",
        "command_count": int(len(grid)),
        "arm_command_source": "recorded_teleop_action",
        "gripper_command_sources": dict.fromkeys(SIDES, "recorded_teleop_action"),
        "control_limitations": [],
        "world_shift_m": [0.0, 0.0, 0.0],
        "cameras": cameras,
        "table_contact": copy.deepcopy(template["table_contact"]),
        "tabletop_z_m": recipe["tabletop_z_m"],
        "robots": robots,
        "initial_openings_m": [float(state[6]), float(state[13])],
        "fk_max_error_m": 0.0,
        "fk_max_rotation_error_rad": 0.0,
        "objects": objects,
        "source": {
            "package": None,
            # Where the RBX lives on the robot PC: provenance, not an asset.
            "recording": {
                ("location" if key == "path" else key): value
                for key, value in meta["rbx"].items()
            },
            "extraction": {
                "directory": str(source.relative_to(sources_root()))
                if source.is_relative_to(sources_root())
                else str(source),
                "recording_json_sha256": digest(
                    (source / "recording.json").read_bytes()
                ),
                "episode_npz_sha256": digest((source / "episode.npz").read_bytes()),
            },
            "recipe": RECIPE.name,
            "recipe_sha256": digest(RECIPE.read_bytes()),
            "robot_template": f"{template_directory}/scene.json",
            "robot_template_sha256": digest(
                (root / template_directory / "scene.json").read_bytes()
            ),
        },
    }
    (destination / "scene.json").write_text(json.dumps(record, indent=1) + "\n")

    manifest = {
        "schema": "sim_exam.real-replay-appearance.v1",
        "generator": "scripts/assets/import-r1-house3.py",
        "generator_sha256": digest(Path(__file__).read_bytes()),
        "recipe_sha256": digest(RECIPE.read_bytes()),
        "reference": meta["reference_frames"],
        "scope": "Box-projected fitted paint of the same blocks in R3 and the earlier R1 recording; not a measured BRDF",
        "physics": "Unchanged collision, mass, inertia, poses, scales and commands",
        "license": "User supplied internal-only recording; no public license",
        "objects": appearance(objects, meshes, recipe, destination),
    }
    (destination / "appearance-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )

    # Finite inner pads and the calibrated chain, as for R2-R9.
    calibrate = _module("calibrate-real-replay-robots")
    calibration = json.loads(calibrate.CALIBRATION.read_text())
    pads = destination / "robot/finite-pads"
    for side in SIDES:
        rebuild_finger_pads(
            root / robots[side]["urdf"],
            pads / side,
            source_scene=record,
            robot_id=side,
        )
    apply_finger_pads(
        [
            "--source-scene",
            str(destination / "scene.json"),
            "--asset-root",
            str(root),
            *(
                argument
                for side in SIDES
                for argument in ("--rebuild", f"{side}={pads / side}")
            ),
            "--output-scene",
            str(destination / "scene-finite-pads.json"),
        ]
    )
    for side in SIDES:
        (pads / side / f"{side}-calibrated.urdf").write_text(
            calibrate.calibrated(pads / side / f"{side}.urdf", calibration)
        )
    print(
        f"R1 {meta['recording']}: {len(objects)} blocks, {len(grid)} commands "
        f"({record['duration_s']:.1f} s) into {destination}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    if asset_release() is not None:
        parser.error("Import requires a writable development tree (assets dev)")
    import_house3(args.source.resolve(), json.loads(RECIPE.read_text()))


if __name__ == "__main__":
    main()
