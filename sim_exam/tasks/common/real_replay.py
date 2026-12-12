"""Tasks reconstructed from teleoperated episodes on the real rig (R1-R9).

Each task's asset directory (``tasks/<id>/real-replay-v1``) holds one recorded
episode: the objects as rigid bodies with their measured masses and convex collision
parts, both arm bases, the robot's recorded joint commands and the object
trajectory that the reconstruction accepted. Task geometry and relative
goals come from that record; the live initial layout is sampled independently.

Each task has one random setting. Objects or configured source assemblies
start independently on the table with a uniformly sampled heading, or in a
configured left-to-right row (R8's pegs). Assemblies retain their recorded
internal poses, including a tower already on a peg.
Source calibration and object physics are retained. Authored robot pad
geometry and contact laws come from the current asset release; the original
dynamic initial states and measured replays are archived separately for
real2sim alignment. Recorded commands are not a policy for random layouts.
Relative goals follow their references; absolute goals keep the authored frame.

The rig comes from the real calibration, ``real-rig-calibration.json``
(``scripts/assets/import-rig-calibration.py``): both bases level on the
tabletop, the nominal Piper chain with the fingertips 142.3 mm from
``link6`` (each task's ``<side>-calibrated.urdf``), the TCP at those
fingertips, the top camera, the wrist hand-eye mounts, the 1920 x 1080
intrinsics with their lens distortion, the mount plate and the table edges.
The station frame keeps the recordings' frame, so workspaces and absolute
goals stay where they were; heights are measured from each recording's
tabletop. The cameras take the station's fixed sensor response like every
task. Each finger also draws the real black sponge (``FOAM_PADS``), which has
no collision: the recorded openings already measure the gap between the
sponges.

``{side[BODY]}`` in an instruction names a body by where it starts: left,
middle or right in the top image (R4's identical cups).

Targets are read from task.yaml (``layout.targets``): a body, optionally a
``relative_to`` body whose frame the target is measured in, how its rotation
counts (``pose``, ``tilt`` or ``none``) and optionally ``within_m``, the half
extents of a box that replaces the level's position tolerance (a container's
interior), centred on ``center_m`` in the reference frame or else on the
recorded spot. ``recorded_relative_to`` takes the recorded relative pose from
another body of the same CAD instead: R8 scores on the right peg the tower
the operator left on the middle one.

More keys keep a goal to what the cameras can show. ``point_m`` scores
that point of the body (its own frame) instead of its origin, where the origin
is hidden in the shape: an upright cylinder's origin sits on its curved side
(R2). ``reference_turns: n`` accepts the recorded relative pose turned by any
multiple of 360/n degrees about the reference's own z axis, for a reference
that looks the same after that turn: which broad face of a block faced its
neighbour is invisible (R1, R3). ``region_center_m`` moves the centre of the
``within_m`` box (reference frame) for scoring only; unlike ``center_m`` it
leaves the recorded goal spot unchanged (R2's arch top). ``axial_m``
splits the position tolerance for a body seated on the reference's own z axis:
the level tolerance bounds only its distance from that axis and ``axial_m``
its depth along it (R4's nested cups). ``rim_m: [radius, height]`` scores
the lowest point of that circle about the body's own z axis instead, where a
disc standing on its rim touches its support, and ``rotation: upright`` only
bounds how far the disc's plane leans from the vertical (``upright_deg``, else
the level's rotation tolerance): a plate leaning in its rack slot (R5).
"""

from __future__ import annotations

import copy
import json
import xml.etree.ElementTree as ET
from dataclasses import asdict
from functools import lru_cache
from itertools import product
from pathlib import Path
from string import Formatter

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from sim_exam.core.asset_files import file_sha256
from sim_exam.core.assets import geometry_mesh
from sim_exam.core.contacts import robot_contact_bodies
from sim_exam.core.lens import project
from sim_exam.core.reward import tolerance_kernel
from sim_exam.core.scene import Checkpoint, Scene, add_body
from sim_exam.core.station import add_station, reference_view, robot_link_poses
from sim_exam.core.station_appearance import (
    appearance_profile,
    wrist_hardware,
    wrist_hardware_collision,
)
from sim_exam.paths import asset_path, asset_root, camera_calibration_path
from sim_exam.tasks import config
from sim_exam.tasks.common.randomization import record, stream

DIRECTORY = "real-replay-v1"
ROTATION_MODES = ("pose", "tilt", "upright", "none")
# ``{side[BODY]}`` in an instruction, left to right in the top image.
SIDE_WORDS = {2: ("left", "right"), 3: ("left", "middle", "right")}
FOAM_PADS = "robot/piper/foam-pads-v100/manifest.json"
# rigid (contype, conaffinity) of each arm's shapes; see build().
ARM_COLLISION_FILTERS = {"left": [2, 5], "right": [4, 3]}
RIG = Path(__file__).with_name("real-rig-calibration.json")


def directory(task):
    return f"tasks/{task.lower()}/{DIRECTORY}"


# The R tasks' robots carry finite inner finger pads and contact laws resolved
# into explicit pairs. The import's own ``scene.json`` keeps the delivered
# fingers: ``core/real-rig.json`` (the benchmark tasks' rig) is copied from it.
RECORDING = "scene-finite-pads.json"


_ASSET_CONTACT_KEY_PREFIX = "mujoco_"
_ASSET_CONTACT_KEY_MAP = {
    f"{_ASSET_CONTACT_KEY_PREFIX}solref": "contact_solref",
    f"{_ASSET_CONTACT_KEY_PREFIX}solref_mode": "contact_solref_mode",
    f"{_ASSET_CONTACT_KEY_PREFIX}solimp": "contact_solimp",
    f"{_ASSET_CONTACT_KEY_PREFIX}priority": "contact_priority",
}


def _normalize_asset_contact_keys(value):
    if isinstance(value, dict):
        return {
            _ASSET_CONTACT_KEY_MAP.get(k, k): _normalize_asset_contact_keys(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_normalize_asset_contact_keys(item) for item in value]
    return value


@lru_cache(maxsize=16)
def recording(task):
    """The imported scene record of ``task`` (see the module docstring)."""
    raw = json.loads(asset_path(f"{directory(task)}/{RECORDING}").read_text())
    return _normalize_asset_contact_keys(raw)


@lru_cache(maxsize=16)
def teleop(task):
    """Recorded commands and reference trajectory of ``task`` (teleop.npz)."""
    with np.load(asset_path(f"{directory(task)}/teleop.npz")) as data:
        return {key: data[key] for key in data.files}


@lru_cache(maxsize=1)
def _rig():
    return json.loads(RIG.read_text())


def rig_calibration():
    """The R tasks' rig from the real calibration (see the module docstring)."""
    return copy.deepcopy(_rig())


def calibrated_urdf(task, side):
    """``side``'s arm in ``task`` with the calibrated chain and fingers."""
    return f"{directory(task)}/robot/finite-pads/{side}/{side}-calibrated.urdf"


def _serialized(values):
    rounded = np.round(values, 12)
    return np.where(rounded == 0, 0.0, rounded).tolist()


def _asset(task, item):
    manifest = json.loads(
        asset_path(f"{directory(task)}/appearance-manifest.json").read_text()
    )
    appearance = manifest["objects"][item["id"]]
    visual = [
        {
            "shape": "mesh",
            "path": f"{directory(task)}/{appearance['visual_mesh']}",
            "preserve_material": True,
            "preserve_material_groups": True,
        }
    ]
    return {
        "id": item["id"],
        "size": item["size"],
        "bounds": item["bounds"],
        "color": item["color"],
        "mass": item["mass"],
        "inertia": item["inertia"],
        "center_of_mass": item["center_of_mass"],
        "visual": visual,
        "preserve_material": True,
        "material_extensions_by_name": appearance.get(
            "material_extensions_by_name", {}
        ),
        "collision": item["collision"],
        "pool": "fixture",
        "provenance": "real-replay",
    }


def _relative(reference, body):
    """Pose of ``body`` in the frame of ``reference`` (both ``[p, q]``)."""
    frame = Rotation.from_quat(reference[1])
    position = frame.inv().apply(np.subtract(body[0], reference[0]))
    rotation = frame.inv() * Rotation.from_quat(body[1])
    return position, rotation


def _footprint(bounds, pose):
    corners = np.asarray(list(product(*np.asarray(bounds).T)))
    points = Rotation.from_quat(pose[1]).apply(corners) + pose[0]
    xy = np.unique(points[:, :2], axis=0)
    return xy[ConvexHull(xy).vertices]


def _separated(first, second, gap):
    """Conservative separation of projected bounds, including a clear gap."""
    for polygon in (first, second):
        edges = np.roll(polygon, -1, axis=0) - polygon
        axes = np.column_stack((-edges[:, 1], edges[:, 0]))
        axes /= np.linalg.norm(axes, axis=1)[:, None]
        a, b = first @ axes.T, second @ axes.T
        if np.any((a.min(0) - b.max(0) >= gap) | (b.min(0) - a.max(0) >= gap)):
            return True
    return False


def _lowest_collision(item, rotation):
    """Exact downward support of the imported convex and analytic shapes.

    Analytic round shapes use their support functions, not tessellated render
    vertices; otherwise a sideways cylinder or sphere could start in the table.
    """
    lowest = np.inf
    down = rotation.inv().apply([0, 0, 1])
    for part in item["collision"]:
        shape = part["shape"]
        if shape in {"box", "sphere", "cylinder", "capsule"}:
            local = Rotation.from_quat(
                part.get("quaternion", [0, 0, 0, 1])
            ).inv().apply(down) * np.asarray(part.get("scale", [1, 1, 1]))
            size = np.asarray(part["size"])
            if shape == "box":
                support = np.abs(local) @ (size / 2)
            elif shape == "sphere":
                support = size[0] / 2 * np.linalg.norm(local)
            elif shape == "cylinder":
                support = size[0] / 2 * np.linalg.norm(local[:2])
                support += size[2] / 2 * abs(local[2])
            else:
                support = size[0] / 2 * np.linalg.norm(local)
                support += (size[2] - size[0]) / 2 * abs(local[2])
            height = down @ part.get("position", [0, 0, 0]) - support
        else:
            height = np.min(geometry_mesh(part).vertices @ down)
        lowest = min(lowest, height)
    return float(lowest)


@lru_cache(maxsize=32)
def _robot_bounds(urdf, asset_directory):
    """Conservative local bounds of the delivered robot collision meshes."""
    # Include the asset root in the cache key when switching asset releases.
    root = ET.parse(Path(asset_directory) / urdf).getroot()
    result = {}
    for link in root.findall("link"):
        vertices = []
        for item in link.findall("collision"):
            mesh = item.find("geometry/mesh")
            if mesh is None:
                raise ValueError("Real-replay robot collision must use imported meshes")
            origin = item.find("origin")
            part = {
                "shape": "mesh",
                "path": str(Path(urdf).parent / mesh.get("filename")),
                "scale": np.fromstring(mesh.get("scale", "1 1 1"), sep=" ").tolist(),
            }
            if origin is not None:
                part["position"] = np.fromstring(
                    origin.get("xyz", "0 0 0"), sep=" "
                ).tolist()
                part["quaternion"] = (
                    Rotation.from_euler(
                        "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                    )
                    .as_quat()
                    .tolist()
                )
            vertices.extend(geometry_mesh(part).vertices)
        if vertices:
            points = np.asarray(vertices)
            result[link.get("name")] = np.array(
                list(product(*np.array([points.min(0), points.max(0)]).T))
            )
    return result


def _initial_obstacles(scene):
    """Initial robot and mounting-plate bounds, with their vertical intervals."""
    result = []
    for body in scene.bodies:
        if body["id"] == "mount_plate":
            asset = scene.assets[body["asset_id"]]
            size = np.asarray(asset["size"])
            points = np.array(list(product(*np.array([-size / 2, size / 2]).T)))
            points = Rotation.from_quat(body["quaternion"]).apply(points)
            points += body["position"]
            result.append(points)
    for robot in scene.robots:
        poses = robot_link_poses(robot)
        for link, points in _robot_bounds(
            robot["urdf"], str(asset_root().resolve())
        ).items():
            pose = poses[link]
            result.append(points @ pose[:3, :3].T + pose[:3, 3])
    return [
        (p[ConvexHull(p[:, :2]).vertices, :2], p[:, 2].min(), p[:, 2].max())
        for p in result
    ]


def _initial_units(objects, settings, task):
    """Validate disjoint source assemblies without inventing task semantics."""
    groups = settings.get("groups", [])
    if not isinstance(groups, list):
        raise ValueError(f"{task}: initialization groups must be a list")
    grouped, occupied = {}, set()
    for group in groups:
        if not isinstance(group, dict) or set(group) != {"anchor", "members"}:
            raise ValueError(f"{task}: initialization groups need anchor and members")
        anchor, members = group["anchor"], group["members"]
        if (
            not isinstance(anchor, str)
            or anchor not in objects
            or not isinstance(members, list)
            or not members
            or any(not isinstance(name, str) or name not in objects for name in members)
            or len(set(members)) != len(members)
            or anchor in members
        ):
            raise ValueError(f"{task}: invalid initialization group members")
        names = (anchor, *members)
        if occupied.intersection(names):
            raise ValueError(f"{task}: initialization groups must be disjoint")
        if set(members).intersection(settings.get("resting_rpy_deg", {})):
            raise ValueError(f"{task}: group members preserve their source rotations")
        occupied.update(names)
        grouped[anchor] = names
    return [
        grouped.get(name, (name,))
        for name in objects
        if name in grouped or name not in occupied
    ]


def _row_settings(settings, units, task):
    """Validated ``row``: every sampling unit, named by anchor, left to right."""
    row = settings["row"]
    if not isinstance(row, dict) or set(row) != {
        "order",
        "centre_xy_m",
        "gap_m",
        "heading_deg",
        "image_gap_px",
    }:
        raise ValueError(f"{task}: invalid initialization row")
    order = row["order"]
    centre = np.asarray(row["centre_xy_m"], float)
    gap = np.asarray(row["gap_m"], float)
    heading = np.asarray(row["heading_deg"], float)
    image_gap = float(row["image_gap_px"])
    if (
        not isinstance(order, list)
        or len(order) < 2
        or sorted(order) != sorted(names[0] for names in units)
        or centre.shape != (2, 2)
        or gap.shape != (2,)
        or heading.shape != (2,)
        or not np.isfinite([*centre.ravel(), *gap, *heading, image_gap]).all()
        or np.any(centre[0] >= centre[1])
        or not 0 < gap[0] < gap[1]
        or not -90 < heading[0] < heading[1] < 90
        or image_gap < 0
    ):
        raise ValueError(f"{task}: invalid initialization row")
    return order, centre, gap, np.deg2rad(heading), image_gap


def _grouped_initial_layout(scene, objects, settings, units, task, level, seed):
    """Move whole source assemblies rigidly; check every member externally.

    With ``row``, the units stand in one row in its ``order``, left to right
    as the top camera sees them: heading 0 runs along the camera's image x
    axis on the table. Each draw takes the row's centre (midway between the
    end units), its heading, each neighbouring gap and every unit's own yaw;
    the full projected bounds of neighbouring units must also lie at least
    ``image_gap_px`` apart along the image x axis.
    """
    rng = stream(seed, task, level, "initialization")
    gap = float(settings["minimum_gap_m"])
    workspace = np.asarray(settings["workspace_xy_m"], float)
    angles = np.asarray(settings["yaw_deg"], float)
    camera_margin = float(settings["camera_margin_px"])
    radius = float(settings["arm_workspace_radius_m"])
    clearance = float(settings["table_clearance_m"])
    attempts = int(settings["attempts"])
    obstacles = _initial_obstacles(scene)
    camera = next(c for c in scene.cameras if c["id"] == "top")
    world_to_camera = np.linalg.inv(camera["camera_to_world"])
    bases = np.asarray([robot["position"][:2] for robot in scene.robots])
    tabletop = recording(task)["tabletop_z_m"]
    resting = settings.get("resting_rpy_deg", {})
    corners = {
        name: np.asarray(list(product(*np.asarray(item["bounds"]).T)))
        for name, item in objects.items()
    }
    templates = []
    for names in units:
        anchor = names[0]
        item = objects[anchor]
        reference = (item["position"], item["quaternion"])
        relatives = {
            name: _relative(
                reference, (objects[name]["position"], objects[name]["quaternion"])
            )
            for name in names
        }
        orientation = Rotation.from_euler(
            "xyz", resting.get(anchor, [0, 0, 0]), degrees=True
        )
        local = []
        lowest = np.inf
        for name, (offset, relative_rotation) in relatives.items():
            offset = orientation.apply(offset)
            rotation = orientation * relative_rotation
            local.append(rotation.apply(corners[name]) + offset)
            lowest = min(lowest, offset[2] + _lowest_collision(objects[name], rotation))
        points = np.concatenate(local)
        area = float(np.prod(np.ptp(points[:, :2], axis=0)))
        height = tabletop + clearance - lowest
        templates.append((area, names, relatives, orientation, height))
    # Stable ordering keeps each assembly a single independent random draw.
    templates.sort(key=lambda item: item[0], reverse=True)
    row = _row_settings(settings, units, task) if "row" in settings else None
    if row is not None:
        rank = {name: index for index, name in enumerate(row[0])}
        templates.sort(key=lambda item: rank[item[1][0]])
        image_x = np.asarray(camera["camera_to_world"], float)[:2, 0]
        image_x /= np.linalg.norm(image_x)
    for attempt in range(attempts):
        poses, choices, previous, columns = {}, [], [], []
        if row is not None:
            _, centre, gaps, headings, image_gap = row
            middle = rng.uniform(*centre)
            heading = float(rng.uniform(*headings))
            along = np.r_[0.0, np.cumsum(rng.uniform(*gaps, len(templates) - 1))]
            direction = Rotation.from_euler("z", heading).apply([*image_x, 0.0])[:2]
            anchors = middle + np.outer(along - along[-1] / 2, direction)
        for index, (_, names, relatives, orientation, height) in enumerate(templates):
            turn = float(np.deg2rad(rng.uniform(*angles)))
            frame = Rotation.from_euler("z", turn) * orientation
            local = {}
            for name, (offset, relative_rotation) in relatives.items():
                rotation = frame * relative_rotation
                offset = frame.apply(offset)
                local[name] = (rotation, offset)
            if row is None:
                all_points = np.concatenate(
                    [r.apply(corners[name]) + p for name, (r, p) in local.items()]
                )
                lower = workspace[0] - all_points[:, :2].min(0)
                upper = workspace[1] - all_points[:, :2].max(0)
                if np.any(lower >= upper):
                    break
                origin = np.r_[rng.uniform(lower, upper), height]
            else:
                origin = np.r_[anchors[index], height]
            proposed, polygons, image = {}, [], []
            for name, (rotation, offset) in local.items():
                pose = (_serialized(origin + offset), _serialized(rotation.as_quat()))
                position = np.asarray(pose[0])
                polygon = _footprint(objects[name]["bounds"], pose)
                vertices = Rotation.from_quat(pose[1]).apply(corners[name]) + position
                if (
                    np.min(np.linalg.norm(bases - position[:2], axis=1)) > radius
                    or np.any(polygon < workspace[0])
                    or np.any(polygon > workspace[1])
                ):
                    break
                optical = vertices @ world_to_camera[:3, :3].T
                optical += world_to_camera[:3, 3]
                if np.any(optical[:, 2] <= 0):
                    break
                pixels = project(camera, optical)
                if np.any(pixels < camera_margin) or np.any(
                    pixels
                    > np.array([camera["width"], camera["height"]]) - camera_margin
                ):
                    break
                z = vertices[:, 2]
                if any(
                    z.max() + gap > low
                    and z.min() - gap < high
                    and not _separated(polygon, obstacle, gap)
                    for obstacle, low, high in obstacles
                ) or any(not _separated(polygon, other, gap) for other in previous):
                    break
                proposed[name] = pose
                polygons.append(polygon)
                image.extend(pixels[:, 0])
            else:
                # Internal contacts are source assembly geometry. Only other
                # units receive the configured separation, never stack layers.
                poses.update(proposed)
                previous.extend(polygons)
                columns.append((min(image), max(image)))
                for name, pose in proposed.items():
                    choice = dict(body=name, position_m=pose[0], yaw_rad=turn)
                    if len(names) > 1:
                        choice["group_anchor"] = names[0]
                    choices.append(choice)
                continue
            break
        else:
            values = {}
            if row is not None:
                if any(
                    left[1] + image_gap > right[0]
                    for left, right in zip(columns, columns[1:])
                ):
                    continue
                values["initialization_row"] = dict(
                    order=list(row[0]),
                    centre_xy_m=_serialized(middle),
                    heading_rad=heading,
                    gaps_m=_serialized(np.diff(along)),
                )
            record(
                scene,
                initial_objects=choices,
                initialization_groups=copy.deepcopy(settings.get("groups", [])),
                **values,
                initialization_attempts=attempt + 1,
            )
            return poses
    raise ValueError(f"{task}: no valid initial layout after {attempts} attempts")


def _body_ranges(bodies, objects, angle, task):
    """Per-body origin box and yaw range, narrowing the shared ranges.

    ``bodies`` maps a body to ``centre_xy_m`` (box for its origin; the
    footprint must still lie in the workspace) and/or ``yaw_deg``. Bodies
    without an entry keep the workspace and the shared yaw range, and draw
    the same random numbers as without the option.
    """
    if not isinstance(bodies, dict) or set(bodies) - set(objects):
        raise ValueError(f"{task}: invalid initialization ranges")
    ranges = {}
    for name in objects:
        entry = bodies.get(name, {})
        if not isinstance(entry, dict) or set(entry) - {"centre_xy_m", "yaw_deg"}:
            raise ValueError(f"{task}: invalid initialization ranges")
        centre = entry.get("centre_xy_m")
        yaw = np.asarray(entry.get("yaw_deg", angle), float)
        if centre is not None:
            centre = np.asarray(centre, float)
            if (
                centre.shape != (2, 2)
                or not np.isfinite(centre).all()
                or np.any(centre[0] >= centre[1])
            ):
                raise ValueError(f"{task}: invalid initialization ranges")
        if yaw.shape != (2,) or not np.isfinite(yaw).all() or yaw[0] >= yaw[1]:
            raise ValueError(f"{task}: invalid initialization ranges")
        ranges[name] = (centre, yaw)
    return ranges


def _initial_layout(scene, objects, layout, task, level, seed):
    """Sample valid initial poses only; execution never changes body poses."""
    settings = layout["initialization"]
    angle = np.asarray(settings["yaw_deg"], float)
    gap = float(settings["minimum_gap_m"])
    clearance = float(settings["table_clearance_m"])
    radius = float(settings["arm_workspace_radius_m"])
    camera_margin = float(settings["camera_margin_px"])
    workspace = np.asarray(settings["workspace_xy_m"], float)
    attempts = int(settings["attempts"])
    resting = settings.get("resting_rpy_deg", {})
    ranges = _body_ranges(settings.get("bodies", {}), objects, angle, task)
    if (
        min(gap, clearance, camera_margin) < 0
        or not np.isfinite([gap, clearance, radius, camera_margin]).all()
        or radius <= 0
        or angle.shape != (2,)
        or not np.isfinite(angle).all()
        or angle[0] >= angle[1]
        or workspace.shape != (2, 2)
        or not np.isfinite(workspace).all()
        or np.any(workspace[0] >= workspace[1])
        or attempts < 1
        or set(resting) - set(objects)
        or any(
            np.shape(v) != (3,) or not np.isfinite(v).all() for v in resting.values()
        )
    ):
        raise ValueError(f"{task}: invalid initialization ranges")
    units = _initial_units(objects, settings, task)
    if settings.get("groups") or "row" in settings:
        if settings.get("bodies"):
            raise ValueError(
                f"{task}: initialization groups and rows take no body ranges"
            )
        return _grouped_initial_layout(
            scene, objects, settings, units, task, level, seed
        )
    rng = stream(seed, task, level, "initialization")
    obstacles = _initial_obstacles(scene)
    camera = next(c for c in scene.cameras if c["id"] == "top")
    world_to_camera = np.linalg.inv(camera["camera_to_world"])
    bases = np.asarray([robot["position"][:2] for robot in scene.robots])
    tabletop = recording(task)["tabletop_z_m"]
    # Largest first prevents small pieces from needlessly blocking containers.
    order = sorted(objects, key=lambda n: np.prod(objects[n]["size"][:2]), reverse=True)
    orientations = {
        name: Rotation.from_euler("xyz", resting.get(name, [0, 0, 0]), degrees=True)
        for name in objects
    }
    heights = {
        name: tabletop
        + clearance
        - _lowest_collision(objects[name], orientations[name])
        for name in objects
    }
    for attempt in range(attempts):
        poses, choices, footprints = {}, [], []
        for name in order:
            centre, yaw = ranges[name]
            turn = np.deg2rad(rng.uniform(*yaw))
            rotation = Rotation.from_euler("z", turn) * orientations[name]
            quaternion = _serialized(rotation.as_quat())
            footprint = _footprint(objects[name]["bounds"], ([0, 0, 0], quaternion))
            lower = workspace[0] - footprint.min(0)
            upper = workspace[1] - footprint.max(0)
            if centre is not None:
                lower, upper = (
                    np.maximum(lower, centre[0]),
                    np.minimum(upper, centre[1]),
                )
            if np.any(lower >= upper):
                break
            position = np.r_[rng.uniform(lower, upper), heights[name]]
            pose = (_serialized(position), quaternion)
            polygon = _footprint(objects[name]["bounds"], pose)
            # The radial filter is a geometric workspace restriction; it does
            # not guarantee that every grasp or carry route is reachable.
            if np.min(np.linalg.norm(bases - position[:2], axis=1)) > radius:
                break
            if np.any(polygon < workspace[0]) or np.any(polygon > workspace[1]):
                break
            corners = np.array(list(product(*np.asarray(objects[name]["bounds"]).T)))
            vertices = rotation.apply(corners) + position
            optical = vertices @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
            if np.any(optical[:, 2] <= 0):
                break
            pixels = project(camera, optical)
            if np.any(pixels < camera_margin) or np.any(
                pixels > np.array([camera["width"], camera["height"]]) - camera_margin
            ):
                break
            z = vertices[:, 2]
            if any(
                z.max() + gap > low
                and z.min() - gap < high
                and not _separated(polygon, obstacle, gap)
                for obstacle, low, high in obstacles
            ) or any(not _separated(polygon, other, gap) for other in footprints):
                break
            poses[name] = pose
            choices.append(dict(body=name, position_m=pose[0], yaw_rad=float(turn)))
            footprints.append(polygon)
        else:
            record(scene, initial_objects=choices, initialization_attempts=attempt + 1)
            return poses
    raise ValueError(f"{task}: no valid initial layout after {attempts} attempts")


def _sides(scene, objects, poses, template, task):
    """``{side[BODY]}`` words: where each named body starts in the top image.

    R4's three cups are identical and scattered independently, so its
    instruction names them by their initial left-to-right order in the top
    camera, not by the names they had in the recording.
    """
    bodies = list(
        dict.fromkeys(
            field[len("side[") : -1]
            for _, field, _, _ in Formatter().parse(template)
            if field and field.startswith("side[") and field.endswith("]")
        )
    )
    if not bodies:
        return {}
    if len(bodies) not in SIDE_WORDS or not set(bodies) <= set(poses):
        raise ValueError(f"{task}: invalid side placeholders in the instruction")
    camera = next(c for c in scene.cameras if c["id"] == "top")
    world_to_camera = np.linalg.inv(camera["camera_to_world"])
    columns = {}
    for name in bodies:
        position, quaternion = poses[name]
        centre = Rotation.from_quat(quaternion).apply(
            np.mean(objects[name]["bounds"], axis=0)
        ) + np.asarray(position)
        optical = world_to_camera[:3, :3] @ centre + world_to_camera[:3, 3]
        columns[name] = float(project(camera, optical)[0, 0])
    return dict(zip(sorted(bodies, key=columns.get), SIDE_WORDS[len(bodies)]))


def _follow_initial_references(targets, poses):
    """Resolve a goal graph for display/planning without changing predicates."""
    pending = {target["body"]: target for target in targets}
    resolved = {name: pose for name, pose in poses.items() if name not in pending}
    while pending:
        ready = [t for t in pending.values() if t.get("relative_to") not in pending]
        if not ready:
            raise ValueError("Cyclic real-replay goal references")
        for target in ready:
            if target.get("relative_to"):
                position, quaternion = resolved[target["relative_to"]]
                frame = Rotation.from_quat(quaternion)
                target["position"] = _serialized(
                    position + frame.apply(target["relative_position"])
                )
                target["quaternion"] = _serialized(
                    (
                        frame * Rotation.from_quat(target["relative_quaternion"])
                    ).as_quat()
                )
            resolved[target["body"]] = (target["position"], target["quaternion"])
            del pending[target["body"]]


def _cameras(task, tabletop):
    """The calibrated top and wrist cameras; the recording names the sensors."""
    recorded = recording(task)["cameras"]
    cameras = {}
    for identity, spec in _rig()["cameras"].items():
        source = recorded[identity]
        if source["serial"] != spec["serial"]:
            raise ValueError(f"{task}: {identity} camera is not the calibrated one")
        camera = {
            key: copy.deepcopy(source[key])
            for key in ("id", "model", "serial", "near_clip", "far_clip", "streams")
        }
        camera.update(
            width=spec["width"],
            height=spec["height"],
            intrinsics=dict(spec["intrinsics"]),
            distortion=copy.deepcopy(spec["distortion"]),
        )
        if identity == "top":
            pose = np.asarray(spec["station_from_camera"])
            pose[2, 3] += tabletop
            camera.update(
                camera_to_world=_serialized(pose), mount_body=None, mount_transform=None
            )
        else:
            camera.update(
                mount_body=spec["mount_body"],
                mount_transform=copy.deepcopy(spec["flange_from_camera"]),
            )
        cameras[identity] = camera
    return cameras


def _appearance(scene, layout):
    """Swap in the fitted object visuals; the station wears the shared profile."""
    profile = appearance_profile()

    for name, replacement in layout.get("object_visuals", {}).items():
        digest = file_sha256(replacement)
        if digest is None:
            raise FileNotFoundError(asset_path(replacement))
        part = scene.assets[name]["visual"][0]
        part.update(path=replacement, mesh_sha256=digest)
        options = profile.get("object_visual_options", {}).get(replacement, {})
        if set(options) - {"preserve_vertex_normals"}:
            raise ValueError(f"Unknown calibrated visual options for {replacement}")
        if "preserve_vertex_normals" in options:
            preserve = options["preserve_vertex_normals"]
            if not isinstance(preserve, bool):
                raise ValueError("preserve_vertex_normals must be a boolean")
            part["preserve_vertex_normals"] = preserve
        # The renderer re-exports visuals and drops their glTF extensions; the
        # profile carries them for the shared fit, a later visual in its GLB.
        extensions = profile.get("object_material_extensions", {}).get(replacement)
        if extensions is None:
            extensions = _embedded_extensions(replacement)
        scene.assets[name]["material_extensions_by_name"] = copy.deepcopy(extensions)


def _embedded_extensions(relative):
    """Material extensions by material name, as embedded in a GLB visual."""
    data = asset_path(relative).read_bytes()
    size = int.from_bytes(data[12:16], "little")
    document = json.loads(data[20 : 20 + size])
    return {
        material["name"]: material["extensions"]
        for material in document.get("materials", [])
        if material.get("extensions")
    }


def _place_mount_plate(scene, tabletop):
    """The nominal plate behind its measured far edge, centred between the bases."""
    spec = _rig()["mount_plate"]
    size = np.asarray(spec["size_m"], float)
    point = np.asarray(spec["far_edge_point_m"], float)
    along = np.asarray(spec["far_edge_direction"], float)
    normal = np.array([along[1], -along[0]])
    if normal[0] < 0:
        normal = -normal
    middle = np.mean([robot["position"][:2] for robot in scene.robots], axis=0)
    centre = point + along * ((middle - point) @ along) - normal * size[0] / 2
    body = next(b for b in scene.bodies if b["id"] == "mount_plate")
    body["position"] = _serialized([*centre, tabletop + size[2] / 2])
    body["quaternion"] = _serialized(
        Rotation.from_euler("z", np.arctan2(normal[1], normal[0])).as_quat()
    )
    asset = scene.assets[body["asset_id"]]
    ratio = size / asset["size"]
    asset["size"] = size.tolist()
    for part in asset["visual"]:
        part["scale"] = (np.asarray(part.get("scale", [1, 1, 1])) * ratio).tolist()
    for part in asset["collision"]:
        part["size"] = size.tolist()


def _table(tabletop):
    """Table visual from the measured far and right edges."""
    spec = _rig()["table"]
    x, y = np.asarray(spec["x_m"]), np.asarray(spec["y_m"])
    return {
        "size_m": [float(np.ptp(x)), float(np.ptp(y)), spec["height_m"]],
        "xy_m": [float(x.mean()), float(y.mean())],
        "top_z_m": tabletop,
    }


def _finger_pair_friction(scene):
    """Give explicit finger contact pairs the task's finger friction.

    ``robot_contact`` sets the friction of every link7/link8 shape, and
    ``finger_priority`` makes it win rigid geom mixing. Explicit pairs (the
    R5 and R9 pads) bypass geom mixing, so they take the same values here.
    """
    contact = scene.config["params"].get("robot_contact", {})
    keys = ("finger_friction", "finger_torsional_friction", "finger_rolling_friction")
    if not set(keys) & contact.keys():
        return
    fingers = {
        f"{robot['id']}/{link}" for robot in scene.robots for link in ("link7", "link8")
    }
    for pair in scene.contact_pairs:
        if not {pair["shape0"]["body"], pair["shape1"]["body"]} & fingers:
            continue
        slide, slide2, torsion, roll, roll2 = pair["friction"]
        slide = slide2 = contact.get("finger_friction", slide)
        torsion = contact.get("finger_torsional_friction", torsion)
        roll = roll2 = contact.get("finger_rolling_friction", roll)
        pair["friction"] = [slide, slide2, torsion, roll, roll2]


def build(task, layout, level_config, seed, split):
    data = recording(task)
    rig = _rig()
    surface_top = data["tabletop_z_m"]
    level = level_config["level"]
    scene = Scene(task, level, seed, split, level_config["name"], level_config)
    scene.config["control"] = {
        **scene.config["control"],
        "tcp_offset_m": list(rig["tcp_offset_m"]),
    }
    scene.contact_pairs = copy.deepcopy(data.get("contact_pairs", []))
    add_station(
        scene,
        robots={
            side: {
                "urdf": calibrated_urdf(task, side),
                "position": [*rig["bases"][side]["position_m"][:2], surface_top],
                "quaternion": _serialized(
                    Rotation.from_euler("z", rig["bases"][side]["yaw_rad"]).as_quat()
                ),
                "joints": data["robots"][side]["initial_joint_positions"],
                "gripper_opening": float(data["initial_openings_m"][index]),
            }
            for index, side in enumerate(("left", "right"))
        },
        cameras=_cameras(task, surface_top),
        table=_table(surface_top),
    )
    _finger_pair_friction(scene)
    table_size = scene.assets["table"]["size"]
    _place_mount_plate(scene, surface_top)
    underframe = next(b for b in scene.bodies if b["id"] == "table_underframe")
    underframe["visible"] = False
    scene.metadata["station_appearance"]["mount_plate_registration"] = {
        "source": "far edge in the calibration's top reference frame",
        "dimensions": "nominal CAD; long-axis centre between the bases",
        "collision": "conservative solid box, including the CAD openings",
        "table_extent": rig["table"]["note"],
    }
    scene.assets["table"]["collision"] = [
        {
            "shape": "plane",
            "size": [*table_size[:2], 0],
            "position": [0, 0, table_size[2] / 2],
            **data["table_contact"],
        }
    ]
    default_cameras = json.loads(camera_calibration_path().read_text())["cameras"]
    pads = json.loads(asset_path(FOAM_PADS).read_text())
    for robot in scene.robots:
        imported = data["robots"][robot["id"]]
        # Random tasks begin at rest; exact recorded dynamic states live in
        # the baseline archive, together with their matching measured replay.
        robot["joint_velocities"] = {f"joint{number}": 0.0 for number in range(1, 9)}
        robot.update(
            {
                k: imported[k]
                for k in (
                    "joint_limits",
                    "joint_dynamics",
                    "collision_hull_vertices",
                    "joint_actuation",
                    "joint_mimic",
                    "gravity_compensation",
                )
            }
        )
        robot["joint_limits"] = {
            **robot["joint_limits"],
            **{
                name: list(joint["limit"])
                for name, joint in rig["kinematics"]["joints"].items()
            },
        }
        # Source masks: robots type 2, affinity 1; objects and table type 1,
        # affinity 3. Each arm gets its own type bit, which the other arm
        # accepts: the arms (wrist cameras included) collide with each other,
        # never with their own links, and as before with every object.
        robot["collision_filter"] = ARM_COLLISION_FILTERS[robot["id"]]
        robot["source_contact"] = imported["collision_materials"]
        for field in ("finger_pad_contact_faces", "pad_contact_model"):
            robot.pop(field, None)
            if field in imported:
                robot[field] = copy.deepcopy(imported[field])
        # The finite pads lie inside the visible finger exterior, so the
        # contact faces stand out of the measured opening only by their
        # authored outward thickness (zero for every delivered finger).
        robot["finger_pad_total_thickness_m"] = float(
            sum(
                face["additional_outward_thickness_m"]
                for face in robot["finger_pad_contact_faces"].values()
            )
        )
        hardware = [
            copy.deepcopy(part)
            for part in robot["visual_overrides"]["link6"]["parts"]
            if part["path"] in wrist_hardware(robot["id"])
        ]
        for link in ("link6", "gripper_base", "link7", "link8"):
            if link in imported["visual_overrides"]:
                robot["visual_overrides"][link] = copy.deepcopy(
                    imported["visual_overrides"][link]
                )
        # The real sponges are drawn, not simulated: see FOAM_PADS's manifest.
        for link, pad in pads["links"].items():
            parts = robot["visual_overrides"][link]["parts"]
            if not {part["sha256"] for part in parts} <= set(pads["fits_part_sha256"]):
                raise ValueError(f"{task}: the V100 sponge does not fit {link}")
            parts.append(copy.deepcopy(pad["visual"]))
        source_mount = np.asarray(rig["cameras"][robot["id"]]["flange_from_camera"])
        default_mount = np.asarray(
            default_cameras[f"{robot['id']}_wrist"]["flange_from_camera"]
        )
        mount = source_mount @ np.linalg.inv(default_mount)
        for part in hardware:
            part["transform"] = mount.tolist()
        robot["visual_overrides"]["link6"]["parts"].extend(hardware)
        # The wrist camera, its mount and cable collide where they are drawn.
        robot["collision_additions"] = {
            "link6": wrist_hardware_collision(robot["id"], mount)
        }
    scene.metadata["camera_profile"] = "real calibration, lens distortion included"
    scene.metadata["camera_calibration"] = {
        "source": rig["source"],
        "file": "sim_exam/tasks/common/real-rig-calibration.json",
        "wrist_reference_link": "link6",
    }
    scene.metadata["station_appearance"]["robot_collision_qualification"] = (
        "Current imported V100 collision parts and authored finite contact faces; "
        "wrist camera, mount and cable colliders on link6; the two arms collide"
    )
    scene.metadata["station_appearance"]["finger_pads"] = {
        "manifest": FOAM_PADS,
        "physical_model": pads["physical_model"],
        "appearance_model": pads["appearance_model"],
    }

    objects = {item["id"]: item for item in data["objects"]}
    initial = _initial_layout(scene, objects, layout, task, level, seed)
    for item in data["objects"]:
        position, quaternion = initial[item["id"]]
        body = add_body(
            scene, item["id"], _asset(task, item), position, quaternion=quaternion
        )
        body["linear_velocity"] = [0.0, 0.0, 0.0]
        body["angular_velocity"] = [0.0, 0.0, 0.0]

    reference = teleop(task)
    names = [str(n) for n in reference["reference_bodies"]]
    final = {
        name: (pose[:3], pose[3:])
        for name, pose in zip(names, reference["reference_poses"][-1])
    }
    targets, checkpoints = [], []
    for index, spec in enumerate(layout["targets"]):
        body = spec["body"]
        mode = spec.get("rotation", "pose")
        if mode not in ROTATION_MODES:
            raise ValueError(f"{task}: rotation must be one of {ROTATION_MODES}")
        world_position, world_quaternion = map(_serialized, final[body])
        target = {
            "body": body,
            "asset_id": body,
            "position": world_position,
            "quaternion": world_quaternion,
            "rotation": mode,
        }
        recorded = spec.get("recorded_relative_to", spec.get("relative_to"))
        if recorded != spec.get("relative_to") and (
            not spec.get("relative_to")
            or {key: objects[recorded][key] for key in ("bounds", "collision", "mass")}
            != {
                key: objects[spec["relative_to"]][key]
                for key in ("bounds", "collision", "mass")
            }
        ):
            raise ValueError(
                f"{task}: recorded_relative_to needs a relative_to body of the same CAD"
            )
        if spec.get("relative_to"):
            position, rotation = _relative(final[recorded], final[body])
            target.update(
                relative_to=spec["relative_to"],
                relative_position=_serialized(position),
                relative_quaternion=_serialized(rotation.as_quat()),
            )
        if "point_m" in spec:
            target["point_m"] = [float(v) for v in spec["point_m"]]
        if "rim_m" in spec:
            if "point_m" in spec or len(spec["rim_m"]) != 2:
                raise ValueError(
                    f"{task}: rim_m is [radius, height] and replaces point_m"
                )
            target["rim_m"] = [float(v) for v in spec["rim_m"]]
        if "upright_deg" in spec:
            if mode != "upright":
                raise ValueError(f"{task}: upright_deg needs rotation: upright")
            target["upright_rad"] = float(np.radians(spec["upright_deg"]))
        turns = spec.get("reference_turns", 1)
        if not isinstance(turns, int) or turns < 1:
            raise ValueError(f"{task}: reference_turns must be a positive integer")
        if turns > 1:
            if not spec.get("relative_to"):
                raise ValueError(f"{task}: reference_turns needs a relative_to body")
            target["reference_turns"] = turns
        if spec.get("within_m"):
            target["within_m"] = [float(v) for v in spec["within_m"]]
            if "center_m" in spec:
                if not spec.get("relative_to"):
                    raise ValueError(f"{task}: center_m needs a relative_to body")
                target["relative_position"] = [float(v) for v in spec["center_m"]]
            if "region_center_m" in spec:
                if not spec.get("relative_to"):
                    raise ValueError(
                        f"{task}: region_center_m needs a relative_to body"
                    )
                target["region_center_m"] = [float(v) for v in spec["region_center_m"]]
        elif "center_m" in spec or "region_center_m" in spec:
            raise ValueError(f"{task}: a box centre needs within_m")
        if "axial_m" in spec:
            if not spec.get("relative_to") or spec.get("within_m"):
                raise ValueError(f"{task}: axial_m needs relative_to and no within_m")
            target["axial_m"] = float(spec["axial_m"])
        targets.append(target)
        checkpoints.append(
            Checkpoint(
                f"place_{body}",
                1 / len(layout["targets"]),
                "real_placed",
                {"target": index},
            )
        )
    _follow_initial_references(targets, initial)
    tolerance = level_config["tolerance"]
    centre = np.mean([t["position"] for t in targets], axis=0)
    view = reference_view(
        target=(float(centre[0]), float(centre[1]), surface_top + 0.04)
    )
    view["camera_to_world"] = _serialized(view["camera_to_world"])
    scene.goals.append(
        {
            "id": "recorded",
            "instruction": layout["instruction"].format(
                tolerance_mm=1000 * tolerance["position_m"],
                side=_sides(scene, objects, initial, layout["instruction"], task),
            ),
            "targets": targets,
            "reference_objects": [
                {
                    "body": t["body"],
                    "asset_id": t["asset_id"],
                    "position": t["position"],
                    "quaternion": t["quaternion"],
                }
                for t in targets
            ],
            "checkpoints": [asdict(c) for c in checkpoints],
            "success_conditions": [
                {"id": "all_placed", "predicate": "real_all_placed", "args": {}}
            ],
            "quality": {"metric": "real_targets"},
            "settle_s": layout["settle_s"],
            "views": [view],
        }
    )
    scene.metadata["real_replay"] = {
        "control_encoding": data["control_encoding"],
        "control_equivalence": data["control_equivalence"],
        "control_limitations": data["control_limitations"],
        "recording": data["recording"],
        "version": data["version"],
        "duration_s": data["duration_s"],
        "tabletop_z_m": surface_top,
        "source": data["source"],
    }
    # The recorded toothbrush cap is transmissive: retain enough path depth
    # to see the actual surfaces behind both walls.
    scene.metadata["offline_project"].setdefault("renderer", {})["rtxMaxBounces"] = 8
    _appearance(scene, layout)
    return scene


def recorded_scene(task, seed=0):
    """``task``'s scene in the layout its recording starts from.

    Every object starts at rest at its imported first pose instead of a
    sampled one, and the relative goals follow; robots, cameras, contacts and
    scoring are the task's own. The recorded commands only make sense from
    here (``python -m sim_exam teleop``); ``recorded_layout`` marks the scene.
    """
    from sim_exam.tasks import generate_scene

    scene = generate_scene(task, 1, seed)
    imported = {item["id"]: item for item in recording(task)["objects"]}
    poses = {}
    for body in scene.bodies:
        if body["id"] in imported:
            body["position"] = _serialized(imported[body["id"]]["position"])
            body["quaternion"] = _serialized(imported[body["id"]]["quaternion"])
            poses[body["id"]] = (body["position"], body["quaternion"])
    for goal in scene.goals:
        _follow_initial_references(goal["targets"], poses)
        for item, target in zip(goal["reference_objects"], goal["targets"]):
            item.update(position=target["position"], quaternion=target["quaternion"])
    scene.config.pop("randomization", None)
    scene.config["recorded_layout"] = True
    return scene


# -- scoring -------------------------------------------------------------------


def _rim_bottom(position, rotation, rim):
    """Lowest point (frame -z) of the circle ``rim = [radius, height]`` about the
    body's own z axis, for a body at ``position``/``rotation`` in that frame."""
    radius, height = rim
    axis = rotation.apply([0.0, 0.0, 1.0])
    down = np.array([0.0, 0.0, -1.0]) + axis * axis[2]  # -z off the axis
    if np.linalg.norm(down) < 1e-9:  # lying flat: every rim point is as low
        down = rotation.apply([1.0, 0.0, 0.0])
    return np.asarray(position) + height * axis + radius * down / np.linalg.norm(down)


def target_errors(ev, state, index):
    """``(position error / allowed, rotation error / allowed)`` of target ``index``.

    Both are 1 at the edge of what counts as placed. With ``reference_turns``
    the turn of the recorded pose that fits best is scored.
    """
    target = ev.goal["targets"][index]
    body = state["bodies"][target["body"]]
    pose = (body["position"], body["quaternion"])
    point = np.asarray(target.get("point_m", (0.0, 0.0, 0.0)))
    if target.get("relative_to"):
        reference = state["bodies"][target["relative_to"]]
        position, rotation = _relative(
            (reference["position"], reference["quaternion"]), pose
        )
        recorded_position = np.asarray(target["relative_position"])
        recorded = Rotation.from_quat(target["relative_quaternion"])
        frame = Rotation.from_quat(reference["quaternion"])
    else:
        position = np.asarray(pose[0])
        rotation = Rotation.from_quat(pose[1])
        recorded_position = np.asarray(target["position"])
        recorded = Rotation.from_quat(target["quaternion"])
        frame = Rotation.identity()
    if "rim_m" in target:
        measured = _rim_bottom(position, rotation, target["rim_m"])
    else:
        measured = position + rotation.apply(point)
    turns = target.get("reference_turns", 1)
    best = None
    for step in range(turns):
        turn = Rotation.from_euler("z", 2 * np.pi * step / turns)
        expected = turn * recorded
        if "region_center_m" in target:
            expected_point = turn.apply(target["region_center_m"])
        elif "rim_m" in target:
            expected_point = _rim_bottom(
                turn.apply(recorded_position), expected, target["rim_m"]
            )
        else:
            expected_point = turn.apply(recorded_position) + expected.apply(point)
        offset = measured - expected_point
        if "within_m" in target:
            position_error = float(np.max(np.abs(offset) / target["within_m"]))
        elif "axial_m" in target:
            position_error = max(
                float(np.linalg.norm(offset[:2]) / ev.tolerance["position_m"]),
                abs(float(offset[2])) / target["axial_m"],
            )
        else:
            position_error = float(np.linalg.norm(offset) / ev.tolerance["position_m"])
        mode = target.get("rotation", "pose")
        if mode == "pose":
            angle = (expected.inv() * rotation).magnitude()
        elif mode == "tilt":
            # The body's face that should point up does, whatever the yaw.
            up = (frame * rotation).inv().apply([0, 0, 1])
            wanted = (frame * expected).inv().apply([0, 0, 1])
            angle = np.arccos(np.clip(np.dot(up, wanted), -1, 1))
        elif mode == "upright":
            # How far the body's xy plane leans from the reference's vertical,
            # whatever way it faces: a disc standing on its rim.
            angle = np.arcsin(min(1.0, abs(float(rotation.apply([0, 0, 1])[2]))))
        else:
            angle = 0.0
        allowed = target.get("upright_rad", ev.tolerance["rotation_rad"])
        errors = (position_error, float(angle / allowed))
        if best is None or max(errors) < max(best):
            best = errors
    return best


def _placed(ev, state, target, released=True):
    body = ev.goal["targets"][target]["body"]
    position, rotation = target_errors(ev, state, target)
    return (
        position <= 1
        and rotation <= 1
        and (not released or body not in robot_contact_bodies(state))
    )


def _all_placed(ev, state):
    bodies = {target["body"] for target in ev.goal["targets"]}
    bodies.update(
        target["relative_to"]
        for target in ev.goal["targets"]
        if target.get("relative_to")
    )
    return all(
        _placed(ev, state, i) for i in range(len(ev.goal["targets"]))
    ) and ev.stable(sorted(bodies), ev.goal["settle_s"], state, released=True)


def _quality(ev, state):
    """Mean tolerance kernel of each target's worse normalized error."""
    scores = [
        tolerance_kernel(max(target_errors(ev, state, i)), 1.0)
        for i in range(len(ev.goal["targets"]))
    ]
    return float(np.mean(scores)), {}


def definition(config_data):
    """``TaskDefinition`` of an R task from its loaded task.yaml."""
    task = config_data["id"]

    def build_level(level_config, seed, split, rng):
        layout = config.level_layout(config_data, level_config["level"])
        return build(task, layout, level_config, seed, split)

    return config.definition(
        config_data,
        build=build_level,
        predicates={"real_placed": _placed, "real_all_placed": _all_placed},
        metrics={"real_targets": _quality},
    )
