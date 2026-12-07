"""The dual-Piper workstation: table, arms and cameras, matching the real rig.

The arms, cameras and tabletop height come from ``real-rig.json``: the rig of
the real-machine recordings R2-R9 (V100 grippers with their joint calibration,
convex parts and drives, the recorded bases and top camera, the finger-fitted
wrist mounts). The benchmark tasks align the two bases (``aligned_bases``). The column, mounting plate and decoration keep the station CAD.
The benchmark tasks centre the table between the arm bases. Every task's
cameras, R1-R9 included, carry the fixed sensor response
(``sim_exam.core.camera_response``) of ``station-layout.json``.
"""

import copy
import json
import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.scene import Scene, add_body, camera_pose, primitive_asset
from sim_exam.core.station_appearance import add_station_appearance
from sim_exam.paths import asset_root, real_rig_path, station_layout_path

# Robot fields copied from the real rig. The drives, limits and contact
# materials belong to the V100 model and replace the shared Piper defaults.
RIG_ROBOT_FIELDS = (
    "joint_limits",
    "joint_dynamics",
    "joint_actuation",
    "joint_mimic",
    "gravity_compensation",
    "collision_hull_vertices",
)


def station_layout():
    return json.loads(station_layout_path().read_text())


@lru_cache(maxsize=1)
def real_rig():
    return json.loads(real_rig_path().read_text())


TABLE_TOP_Z = real_rig()["tabletop_z_m"]
"""Height of the tabletop surface in the station frame (metres)."""


def robot_link_poses(robot):
    """URDF FK for initialization and camera mounts, independent of hardware."""
    root = ET.parse(asset_root() / robot["urdf"]).getroot()
    base = np.eye(4)
    base[:3, :3] = Rotation.from_quat(robot["quaternion"]).as_matrix()
    base[:3, 3] = robot["position"]
    pending = list(root.findall("joint"))
    child_links = {j.find("child").get("link") for j in pending}
    roots = {link.get("name") for link in root.findall("link")} - child_links
    if len(roots) != 1:
        raise ValueError("URDF must contain exactly one root link")
    poses = {roots.pop(): base}
    values = {
        "joint7": robot["gripper_opening"] / 2,
        "joint8": -robot["gripper_opening"] / 2,
        **robot["joints"],
    }
    while pending:
        progressed = False
        for joint in list(pending):
            parent = joint.find("parent").get("link")
            if parent not in poses:
                continue
            origin = joint.find("origin")
            transform = np.eye(4)
            if origin is not None:
                transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                transform[:3, :3] = Rotation.from_euler(
                    "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                ).as_matrix()
            axis_element = joint.find("axis")
            axis = (
                np.fromstring(axis_element.get("xyz", "1 0 0"), sep=" ")
                if axis_element is not None
                else np.array([1.0, 0, 0])
            )
            q = values.get(joint.get("name"), 0.0)
            motion = np.eye(4)
            if joint.get("type") in {"revolute", "continuous"}:
                motion[:3, :3] = Rotation.from_rotvec(axis * q).as_matrix()
            elif joint.get("type") == "prismatic":
                motion[:3, 3] = axis * q
            poses[joint.find("child").get("link")] = poses[parent] @ transform @ motion
            pending.remove(joint)
            progressed = True
        if not progressed:
            raise ValueError("URDF contains disconnected joints")
    return poses


def level_top_view(camera_to_world, tilt_deg):
    """The top camera at the same optical centre, levelled and tilted forward.

    Image x runs along -Y, so the table's edges are level in the image, and
    the optical axis leans ``tilt_deg`` from straight down toward +X.
    """
    tilt = np.radians(tilt_deg)
    forward = np.array([np.sin(tilt), 0.0, -np.cos(tilt)])
    right = np.array([0.0, -1.0, 0.0])
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    matrix[:3, 3] = np.asarray(camera_to_world)[:3, 3]
    return matrix.tolist()


def add_station(
    scene: Scene, *, appearance=True, robots=None, cameras=None, table=None
):
    """Add the table, both arms, the mounting plate and the three work cameras.

    ``robots`` optionally replaces, per side, the arm's ``urdf``, base
    ``position`` and ``quaternion``, initial ``joints`` (joint1-joint6) and
    ``gripper_opening``,
    for scenes reconstructed from a recording of the real rig on a different
    day. ``cameras`` supplies complete per-camera records, and ``table`` can
    override the table dimensions/height without moving the mounting platform.
    Without ``cameras``, the rig's top camera keeps its recorded optical centre
    and housing but is aimed by ``level_top_view`` and given a shorter focal
    length (``station-layout.json``), so the benchmark tasks and the arms are
    framed level and whole.
    """
    rig = real_rig()
    layout = station_layout()
    table_layout = {**layout["table"], "top_z_m": TABLE_TOP_Z, **(table or {})}
    overrides = robots or {}
    if set(overrides) - {"left", "right"}:
        raise ValueError("Robot overrides are keyed by left and right")
    aligned = aligned_bases(rig)
    bases = {}
    for side, record in rig["robots"].items():
        source = {**record, **aligned[side], **overrides.get(side, {})}
        base = np.eye(4)
        base[:3, :3] = Rotation.from_quat(source["quaternion"]).as_matrix()
        base[:3, 3] = source["position"]
        bases[side] = base
    midpoint = (rig_base(rig, "left")[:3, 3] + rig_base(rig, "right")[:3, 3]) / 2
    table_size = table_layout["size_m"]
    plate_size = layout["mount_plate"]["size_m"]
    plate_top = TABLE_TOP_Z + plate_size[2]
    column_size = layout["column"]["size_m"]
    column_bottom = plate_top + layout["column"]["bottom_above_plate_m"]
    column_position = [
        *(midpoint[:2] + layout["column"]["xy_offset_from_base_midpoint_m"]),
        column_bottom + column_size[2] / 2,
    ]
    for identity, size, position, color in [
        (
            "table",
            table_size,
            [
                *table_layout.get("xy_m", [table_layout["x_m"], midpoint[1]]),
                table_layout["top_z_m"] - table_size[2] / 2,
            ],
            "#d9ba86",
        ),
        (
            "mount_plate",
            plate_size,
            [*midpoint[:2], TABLE_TOP_Z + plate_size[2] / 2],
            "#303536",
        ),
        ("column", column_size, column_position, "#aab5b9"),
    ]:
        add_body(
            scene,
            identity,
            primitive_asset(identity, size, color),
            position,
            static=True,
            tags=["station"],
        )
    # Bodies that leave the table must land somewhere: without a floor they
    # fall until the solver's divergence check ends the episode with an
    # error. The floor is far below every arm and fixture, so it only
    # catches dropped bodies, spilled water and soft bodies. Hidden from
    # cameras: it adds physics, not appearance.
    floor = layout["floor"]
    add_body(
        scene,
        "floor",
        primitive_asset("floor", floor["size_m"], "#b9b6ad"),
        [*floor["xy_m"], floor["top_z_m"] - floor["size_m"][2] / 2],
        static=True,
        tags=["station"],
    )["visible"] = False
    for side, base in bases.items():
        override = overrides.get(side, {})
        robot = {
            "id": side,
            "urdf": override.get("urdf", rig["robots"][side]["urdf"]),
            "position": base[:3, 3].tolist(),
            "quaternion": Rotation.from_matrix(base[:3, :3]).as_quat().tolist(),
            "joints": {
                f"joint{i}": value
                for i, value in enumerate(
                    override.get(
                        "joints",
                        scene.config["params"].get(
                            "initial_arm_joints", [0, 0.5, -0.7, 0, 0.4, 0]
                        ),
                    ),
                    1,
                )
            },
            "gripper_opening": override.get("gripper_opening", 0.07),
        }
        if "urdf" not in override:
            robot.update(
                copy.deepcopy({k: rig["robots"][side][k] for k in RIG_ROBOT_FIELDS})
            )
            robot["source_contact"] = copy.deepcopy(
                rig["robots"][side]["collision_materials"]
            )
        scene.robots.append(robot)
    if scene.config["params"].get("robot_contact"):
        for robot in scene.robots:
            robot["contact"] = dict(scene.config["params"]["robot_contact"])
    robots = {robot["id"]: robot for robot in scene.robots}
    top_housing = None
    for identity in ("top", "left", "right"):
        camera = copy.deepcopy((cameras or rig["cameras"])[identity])
        if identity == "top" and cameras is None:
            view = layout["top_camera"]
            top_housing = camera["camera_to_world"]
            camera["camera_to_world"] = level_top_view(
                top_housing, view["tilt_from_vertical_deg"]
            )
            for key in ("fx", "fy"):
                camera["intrinsics"][key] *= view["focal_scale"]
        camera["response"] = copy.deepcopy(layout["camera_response"][identity])
        if camera.get("mount_body"):
            camera["camera_to_world"] = (
                robot_link_poses(robots[identity])["link6"]
                @ np.asarray(camera["mount_transform"])
            ).tolist()
        scene.cameras.append(camera)
    scene.metadata.update(
        {
            "station_frame": "X forward, Y left, Z up; real rig of the real-machine recordings",
            "extrinsics_status": "recorded",
            "camera_profile": (
                "real rig: recorded top camera"
                + (
                    " centre, levelled, tilted and widened for task coverage"
                    if top_housing
                    else ""
                )
                + ", finger-fitted V100 wrist mounts"
            ),
            "station_layout_sources": layout["sources"],
            "camera_calibration": {
                "source": rig["source"],
                "wrist_reference_link": "link6",
            },
            "policy_hz": 10,
            "controller_hz": 200,
            "action_schema": {
                "type": "delta_xyz_delta_rpy_gripper",
                "shape": [14],
                "position_unit": "m",
                "rotation_unit": "rad",
                "gripper_unit": "m",
                "delta_reference": "commanded_tcp",
                "delta_frame": "world",
            },
        }
    )
    if appearance:
        add_station_appearance(scene, top_housing=top_housing)
        if table is not None:
            # The reusable table mesh is centred on its physical body frame.
            # Scale its local dimensions, including the thickness, with it.
            for part in scene.assets["table"]["visual"]:
                part["scale"] = (
                    np.asarray(table_size) / layout["table"]["size_m"]
                ).tolist()


def aligned_bases(rig):
    """Benchmark arm bases: the recorded ones made left-right consistent.

    The real rig's right base stands 2.2 cm further forward, 3.8 mm lower and
    turned 1.5 deg against the left. Both bases take the mean of the recorded
    x and height, keep their recorded y and stand level with no yaw, so the
    arms mirror each other. Recordings (R1-R9) override them with their own.
    """
    positions = np.array(
        [rig["robots"][side]["position"] for side in ("left", "right")]
    )
    x, z = positions[:, 0].mean(), positions[:, 2].mean()
    return {
        side: {"position": [x, position[1], z], "quaternion": [0.0, 0.0, 0.0, 1.0]}
        for side, position in zip(("left", "right"), positions.tolist())
    }


def rig_base(rig, side):
    base = np.eye(4)
    base[:3, :3] = Rotation.from_quat(rig["robots"][side]["quaternion"]).as_matrix()
    base[:3, 3] = rig["robots"][side]["position"]
    return base


def reference_view(
    target=(0.4, 0, 0.06), *, identity="oblique", eye=(0.9, -0.62, 0.65)
):
    return {
        "id": identity,
        "width": 512,
        "height": 512,
        "camera_to_world": camera_pose(eye, target),
        "orthographic_width": 0.48,
        "background": "#eef1f5",
    }
