"""Serializable scene description shared by preview, physics and reward.

All lengths are in metres and all frames are X forward, Y left, Z up. A scene
is plain data: tasks build it, ``PhysicsEnvironment`` simulates it, and the web
preview renders it. Nothing here imports the simulator.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

IDENTITY = [0.0, 0.0, 0.0, 1.0]


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    ).hexdigest()


def rotation_error(a, b) -> float:
    return float((Rotation.from_quat(a).inv() * Rotation.from_quat(b)).magnitude())


def closest_equivalent_rotation(quaternion, reference, symmetries, axis=None):
    """Choose a geometry-equivalent local orientation nearest a reference."""
    if isinstance(symmetries, str):
        if symmetries != "SO(3)":
            raise ValueError("Unknown continuous orientation symmetry")
        return Rotation.from_quat(reference)
    if axis is not None:
        desired = Rotation.from_quat(quaternion).apply(axis)
        actual = Rotation.from_quat(reference)
        correction, _ = Rotation.align_vectors([desired], [actual.apply(axis)])
        return correction * actual
    candidates = Rotation.from_quat(quaternion) * Rotation.from_quat(symmetries)
    errors = (Rotation.from_quat(reference).inv() * candidates).magnitude()
    tied = np.flatnonzero(errors <= errors.min() + 1e-7)
    symmetry_angles = Rotation.from_quat(symmetries).magnitude()
    return candidates[int(tied[np.argmin(symmetry_angles[tied])])]


def camera_pose(eye, target) -> list[list[float]]:
    """OpenCV camera-to-world transform: x right, y down, z forward."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(up, forward)) > 0.99:
        up = np.array([1.0, 0.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((right, down, forward))
    matrix[:3, 3] = eye
    return matrix.tolist()


@dataclass
class Checkpoint:
    id: str
    weight: float
    predicate: str
    args: dict[str, Any]
    stage: str = "task"
    requires: list[str] = field(default_factory=list)
    strict_order: bool = False
    terminal_only: bool = False


@dataclass
class Scene:
    task: str
    level: int
    seed: int
    split: str
    name: str
    config: dict[str, Any]
    assets: dict[str, dict[str, Any]] = field(default_factory=dict)
    bodies: list[dict[str, Any]] = field(default_factory=list)
    regions: dict[str, dict[str, Any]] = field(default_factory=dict)
    goals: list[dict[str, Any]] = field(default_factory=list)
    cameras: list[dict[str, Any]] = field(default_factory=list)
    robots: list[dict[str, Any]] = field(default_factory=list)
    mechanisms: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    asset_files: dict[str, str] = field(default_factory=dict)
    """sha256 of every referenced asset file (``core.asset_files``)."""
    selected_goal: int = 0
    schema: str = "sim_exam.scene.v1"
    units: str = "m"
    up_axis: str = "Z"
    contact_pairs: list[dict[str, Any]] = field(default_factory=list)
    """Explicit native contact laws, with body/collision-ordinal endpoints."""

    @property
    def goal(self) -> dict[str, Any]:
        return self.goals[self.selected_goal]

    @property
    def scene_hash(self) -> str:
        """The physical scene: objects, robots, mechanisms and asset contents."""
        physical = {
            "assets": self.assets,
            "bodies": self.bodies,
            "robots": self.robots,
            "regions": self.regions,
            "mechanisms": self.mechanisms,
            "asset_files": self.asset_files,
        }
        if self.contact_pairs:
            physical["contact_pairs"] = self.contact_pairs
        return canonical_hash(physical)

    @property
    def config_hash(self) -> str:
        """Level settings: tolerances, limits, physics parameters, control."""
        return canonical_hash(self.config)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        if not self.contact_pairs:
            result.pop("contact_pairs")
        result["scene_hash"] = self.scene_hash
        result["goal_hash"] = canonical_hash(self.goal)
        result["config_hash"] = self.config_hash
        return result

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        for key in ("scene_hash", "goal_hash", "config_hash"):
            value.pop(key, None)
        return cls(**value)


# The contact keys of scene assets under the names that published asset
# releases and older recorded scenes use, and their current names.
_FORMER_CONTACT_PREFIX = "mujoco_"
_FORMER_CONTACT_KEYS = {
    f"{_FORMER_CONTACT_PREFIX}{name}": f"contact_{name}"
    for name in ("solref", "solref_mode", "solimp", "priority")
}


def current_contact_keys(value):
    """``value`` with the former contact key names replaced by the current ones."""
    if isinstance(value, dict):
        return {
            _FORMER_CONTACT_KEYS.get(key, key): current_contact_keys(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [current_contact_keys(item) for item in value]
    return value


def recorded_scene_hash(record: dict[str, Any]) -> str:
    """``scene_hash`` of a recorded ``scene.json`` under the current definition.

    Older records differ from the current definition in two ways that change
    the stored hash although nothing they simulate differs: they also hashed
    the files named only in metadata ``source`` entries (where copied data came
    from, never simulated; see ``core.asset_files``), and their assets carry
    the contact keys under their former names. For a record whose stored hash
    is that of its own content, those ``asset_files`` entries are left out and
    the contact keys are renamed; any change to the objects, robots, mechanisms
    or a simulated file still changes the hash. Any other record keeps its
    stored hash.
    """
    from .asset_files import provenance_only_files

    scene = Scene.from_dict(record)
    if record.get("scene_hash") != scene.scene_hash:
        return record.get("scene_hash")
    scene.assets = current_contact_keys(scene.assets)
    provenance = provenance_only_files(scene)
    scene.asset_files = {
        path: digest
        for path, digest in scene.asset_files.items()
        if path not in provenance
    }
    return scene.scene_hash


def add_body(
    scene: Scene,
    identity: str,
    asset: dict,
    position,
    *,
    quaternion=None,
    static=False,
    kinematic=False,
    mass=None,
    tags=(),
):
    if any(b["id"] == identity for b in scene.bodies):
        raise ValueError(f"Duplicate body: {identity}")
    scene.assets[asset["id"]] = asset
    body = {
        "id": identity,
        "asset_id": asset["id"],
        "position": list(map(float, position)),
        "quaternion": list(quaternion or IDENTITY),
        "static": static,
        "kinematic": kinematic,
        "mass": float(mass if mass is not None else asset.get("mass", 0.05)),
        "tags": list(tags),
    }
    if "center_of_mass" in asset:
        body["center_of_mass"] = list(asset["center_of_mass"])
    scene.bodies.append(body)
    return body


def primitive_asset(identity, size, color, *, shape="box", mass=0.05, **extra):
    return {
        "id": identity,
        "size": list(size),
        "color": color,
        "mass": mass,
        "visual": [{"shape": shape, "size": list(size)}],
        "collision": [{"shape": shape, "size": list(size)}],
        "pool": "fixture",
        "provenance": "procedural",
        **extra,
    }


def scene_bounds(body, asset):
    half = np.array(asset["size"], float) / 2
    low, high = np.array(asset.get("bounds", [-half, half]))
    corners = np.array(
        [
            [x, y, z]
            for x in (low[0], high[0])
            for y in (low[1], high[1])
            for z in (low[2], high[2])
        ]
    )
    points = Rotation.from_quat(body["quaternion"]).apply(corners) + body["position"]
    return points.min(axis=0), points.max(axis=0)
