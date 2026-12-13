# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""sim-exam's dual Piper station: the tools behind ``pyrualean.sim_exam``.

sim-exam (the benchmark's own XPolicyLab environment client) sends an observation and takes
absolute end-effector actions: per arm a TCP pose ``[x, y, z, qw, qx, qy, qz]`` and a
normalised gripper target, executed for ``1 / frequency`` simulated seconds each.  sim-exam
solves the inverse kinematics itself and limits every joint's speed; a pose it cannot solve
is approached as far as it can be, or not at all.  The tools here turn what a program asks
for into such actions and report what the measured state shows came of them:

``move_pose``   one arm's TCP along a straight line to a pose, at a bounded speed, refused
                outright where the target leaves the station's workspace, takes the fingers
                into the table or is further than one call may travel;
``grip``        a gripper stroke, repeated until the fingers stop, with what they hold;
``home``        both arms, or one, back to where they started, up first;
``locate``      an object's 3D extent from its mask and the top camera's depth
                (:mod:`.sim_exam_sight`);
``back_project`` the world point at one pixel;
``segment``     SAM3's mask of an object, by words.

Everything is computed from the observation (the measured state, the colour images, the top
camera's depth and the cameras' calibration, which sim-exam sends with
``--depth-calibration``) and from public constants of the station (sim-exam's
``docs/robot.md``): the table, the arms' bases and reach, the jaw stroke.  No scene truth.

sim-exam ends an episode on a guarded stop: a contact pair with an arm link (``link1``-``link5``)
over 50 N for 5 ms, or a hand (wrist flange, gripper, fingers) pressing over 50 N for 1 s; a
shorter press of the hand is counted.  A motion that keeps pushing against something it cannot
pass gets there quickly, so a motion that stops following its line stops commanding: it holds
the arm where it is and says so.

The real station (RoboBench's agent safety gate, ``server/agent/safety.py``) does not command a
pose that would bring the two arms into each other: the arm holds its last admitted command,
which the tools read as ``blocked``.  sim-exam has no such gate, so two arms that meet end the
episode on a guarded stop.  :class:`ArmGate` is that check here, with the arms' real volume:
surface points of every link's collision geometry (the V100 housing and the wrist camera, its
mount and cable on ``link6``; ``data/sim_exam_arms.npz``, exported from sim-exam by
``scripts/export_sim_exam_arms.py``), placed by each arm's own joint chain from the measured
joint angles sim-exam sends (``<arm>_arm_joint_state``).  A waypoint whose joint solution would
bring the two arms' surfaces within :data:`ARM_CLEARANCE_M` of each other, and closer than they
are, is not commanded and the motion ends ``blocked``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from . import sim_exam_sight as sight
from .robodojo_native import Cancelled, Steps, segment

ARMS = ("left", "right")
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
STATEFUL = frozenset({"move_pose", "grip", "home"})

# -- the station (sim-exam docs/robot.md) ------------------------------------------------

#: The table top's height in the world frame (z = 0 is not the table).
TABLE_TOP_Z = sight.TABLE_TOP_Z
#: The table's extent in x and y, metres.
TABLE_X = (-0.165, 1.035)
TABLE_Y = (-0.8, 0.8)
#: The arms' base origins; each arm's shoulder joint is 0.123 m above its base.
BASES = {"left": (-0.1, 0.34, 0.036), "right": (-0.093736, -0.262359, 0.024637)}
SHOULDER_M = 0.123
#: The jaw opening (distance between the finger pads) at a normalised reading of 1.
JAW_STROKE_M = 0.07
#: How far the fingertips reach beyond the TCP along the pointing direction (the aligned
#: collision model; the older one ends at the TCP).
FINGERTIP_M = 0.0067

# -- what the tools allow -----------------------------------------------------------------

#: A TCP further than this from its arm's shoulder is refused (the links add up to 0.76 m;
#: the reach tables of docs/robot.md end well inside it).
REACH_M = 0.68
#: Highest TCP accepted, metres.
MAX_Z = 0.55
#: The lowest fingertip must stay this far above the table top.
FLOOR_CLEARANCE_M = 0.004
#: One move_to may take the TCP this far, and turn it this much.
MAX_TRAVEL_M = 0.35
MAX_TURN_DEG = 180.0
#: Default and largest TCP speed (m/s) and turn rate (deg/s).
SPEED_M_S = 0.08
MAX_SPEED_M_S = 0.20
TURN_DEG_S = 45.0
#: A motion has arrived within this distance and angle.
ARRIVE_M = 0.005
ARRIVE_DEG = 3.0
#: The arm is stiff (sim-exam's joint gains): a TCP commanded 1 mm into a rigid surface
#: pushed with 223 N, four times the 50 N a press is counted at.  So a motion that ends further than
#: this from its target, and comes no closer, has met something: it stops commanding the
#: target and holds the arm where it is measured.  In free space the arm settles within
#: 0.1 mm of its command (0.6 mm with E1's lower gains).
SHORT_M = 0.001
SHORT_DEG = 1.0
#: Extra actions at the end of a line while the arm settles on the target.
SETTLE_ACTIONS = 15
#: On the line, the arm has met something once it lags its waypoint by more than LAG_M (or
#: 1.5 waypoint spacings, for a fast line) and the lag has grown for GROWING_ACTIONS actions in
#: a row; it cannot get there once it lags
#: by more than STALL_M (or STALL_DEG) and has come no closer to the target over
#: STALL_ACTIONS actions (a pose sim-exam cannot solve).
LAG_M = 0.003
GROWING_ACTIONS = 2
STALL_M = 0.02
STALL_DEG = 10.0
STALL_ACTIONS = 8
#: Actions without progress after which a settling arm counts as stopped.
SETTLED_ACTIONS = 3
#: A gripper stroke stops when the opening changes less than this (metres) in one action, once
#: the command itself has had time to get there (sim-exam moves the commanded opening at
#: JAW_SPEED_M_S: 7 cm take 0.7 s), or after GRIP_MAX_ACTIONS.
GRIP_STILL_M = 0.0004
JAW_SPEED_M_S = 0.10
GRIP_MAX_ACTIONS = 40
#: After a close, an opening wider than this (metres) means something is between the pads
#: (the two pads alone leave about 1.2 mm).
HOLD_MIN_M = 0.004
#: ``home`` first lifts a TCP this much lower than its start straight up to the start height.
HOME_LIFT_BELOW_M = 0.03

DEFAULT_FREQUENCY = 25

# -- the arms' clearance (the real station's safety gate) --------------------------------

#: Closest the two arms' surfaces may be brought by a waypoint (m).
ARM_CLEARANCE_M = 0.02
#: The station's arm geometry: per layout (``r`` for R1-R9, ``bench`` for the benchmark),
#: arm and link, surface points in the link's frame, and each arm's joint chain.
ARM_GEOMETRY = Path(__file__).with_name("data") / "sim_exam_arms.npz"
ARM_LINKS = tuple(f"link{number}" for number in range(1, 9))
#: link6 to the TCP along its z axis: 0.1358 m, 0.1423 m in R1-R9 (whose jaws open 0.1 m).
TCP_OFFSET_M = 0.1358
R_TCP_OFFSET_M = 0.1423
#: The kinematics stand for the arm while they put the TCP this close to the measured one.
GATE_TRUST_M = 0.02
#: Damped least-squares iterations and damping for a waypoint's joint solution.
GATE_IK_ITERATIONS = 4
GATE_IK_DAMPING = 1e-4


# ---------------------------------------------------------------------------
# poses
# ---------------------------------------------------------------------------


def quat_to_matrix(quat: Sequence[float]) -> np.ndarray:
    """[w, x, y, z] to a 3x3 rotation."""

    w, x, y, z = (float(v) for v in quat)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat(r: np.ndarray) -> list[float]:
    """A 3x3 rotation to [w, x, y, z] with w >= 0."""

    m = np.asarray(r, dtype=float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q) / np.linalg.norm(q)
    return [float(v) for v in (q if q[0] >= 0 else -q)]


def _rz(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


#: The gripper at pitch, yaw and roll 0: pointing forward (+x) and level, the fingers closing
#: along y (side by side), the tool's x axis down.  The tool frame is Piper's link6: z from
#: the wrist towards the fingertips, the fingers closing along y.
R0 = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def orientation(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """The rotation of a gripper at ``pitch``, ``yaw`` and ``roll`` degrees.

    ``Rz(yaw) Ry(pitch) R0 Rz_tool(roll)``: ``pitch`` tilts the pointing direction down from
    level, ``yaw`` turns its heading from +x towards +y, ``roll`` turns the fingers about it.
    """

    return _rz(yaw) @ _ry(pitch) @ R0 @ _rz(roll)


def angles(r: np.ndarray) -> tuple[float, float, float]:
    """(pitch, yaw, roll) in degrees of a gripper rotation (the inverse of :func:`orientation`).

    Within a degree of pointing straight down (or up) yaw and roll turn about the same axis:
    roll then reads 0 and yaw carries both.
    """

    r = np.asarray(r, dtype=float)
    point = r[:, 2]
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -point[2]))))
    if math.hypot(point[0], point[1]) < math.sin(math.radians(1.0)):
        jaw = r[:, 1]
        # at roll 0 the closing axis lies at yaw + 90 degrees from +x
        return pitch, wrap(math.degrees(math.atan2(jaw[1], jaw[0])) - 90.0), 0.0
    yaw = math.degrees(math.atan2(point[1], point[0]))
    rest = (_rz(yaw) @ _ry(pitch) @ R0).T @ r
    return pitch, wrap(yaw), wrap(math.degrees(math.atan2(rest[1, 0], rest[0, 0])))


def rotation_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """The angle of the rotation that takes ``a`` to ``b``, degrees."""

    cos = (np.trace(np.asarray(a).T @ np.asarray(b)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """The rotation a fraction ``t`` of the way from ``a`` to ``b``."""

    rel = np.asarray(a).T @ np.asarray(b)
    cos = max(-1.0, min(1.0, (np.trace(rel) - 1.0) / 2.0))
    theta = math.acos(cos)
    if theta < 1e-9:
        return np.asarray(b, dtype=float)
    if math.pi - theta < 1e-6:
        # half a turn: the axis is the eigenvector of rel with eigenvalue 1
        values, vectors = np.linalg.eigh(rel + rel.T)
        axis = vectors[:, int(np.argmax(values))]
    else:
        axis = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]])
        axis = axis / (2.0 * math.sin(theta))
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    angle = t * theta
    turn = np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)
    return np.asarray(a) @ turn


class Pose:
    """A TCP position and a gripper rotation."""

    __slots__ = ("xyz", "r")

    def __init__(self, xyz: Sequence[float], r: np.ndarray) -> None:
        self.xyz = np.asarray(xyz, dtype=float)
        self.r = np.asarray(r, dtype=float)

    @classmethod
    def of(cls, values: Sequence[float]) -> Pose:
        """From ``[x, y, z, qw, qx, qy, qz]``."""

        values = [float(v) for v in values]
        return cls(values[:3], quat_to_matrix(values[3:7]))

    def values(self) -> list[float]:
        return [*(float(v) for v in self.xyz), *matrix_to_quat(self.r)]

    def summary(self) -> dict[str, Any]:
        pitch, yaw, roll = angles(self.r)
        return {
            "xyz": [round(float(v), 4) for v in self.xyz],
            "pitch": round(pitch, 1),
            "yaw": round(yaw, 1),
            "roll": round(roll, 1),
        }


def lowest_point_z(pose: Pose, opening_m: float = JAW_STROKE_M) -> float:
    """A lower bound for the height of the fingers at ``pose``: the tips and the jaws' width."""

    point, jaw = pose.r[:, 2], pose.r[:, 1]
    tips = pose.xyz[2] + min(0.0, point[2]) * FINGERTIP_M
    return float(tips - abs(jaw[2]) * opening_m / 2.0 - abs(pose.r[2, 0]) * 0.01)


def refusal(arm: str, target: Pose, start: Pose, opening_m: float) -> str | None:
    """Why ``target`` is refused for ``arm`` from ``start``, or None."""

    x, y, z = (float(v) for v in target.xyz)
    if not (TABLE_X[0] <= x <= TABLE_X[1] and TABLE_Y[0] <= y <= TABLE_Y[1]):
        return (
            f"[{x:.3f}, {y:.3f}] is off the table (x {TABLE_X[0]} .. {TABLE_X[1]}, "
            f"y {TABLE_Y[0]} .. {TABLE_Y[1]})"
        )
    if z > MAX_Z:
        return f"z = {z:.3f} is above the highest TCP accepted ({MAX_Z})"
    base = np.asarray(BASES[arm], dtype=float) + [0.0, 0.0, SHOULDER_M]
    reach = float(np.linalg.norm(target.xyz - base))
    if reach > REACH_M:
        return (
            f"the TCP would be {reach:.2f} m from the {arm} arm's shoulder at "
            f"{[round(float(v), 3) for v in base]}; it reaches {REACH_M} m at most"
        )
    low = lowest_point_z(target, opening_m)
    floor = TABLE_TOP_Z + FLOOR_CLEARANCE_M
    if low < floor:
        return (
            f"the fingers would reach z = {low:.3f}, below the table top ({TABLE_TOP_Z}) plus "
            f"{FLOOR_CLEARANCE_M} m: raise the target by {floor - low + 0.001:.3f} m"
        )
    travel = float(np.linalg.norm(target.xyz - start.xyz))
    if travel > MAX_TRAVEL_M:
        return (
            f"a move of {travel:.3f} m; one move_to goes at most {MAX_TRAVEL_M} m: "
            "split it into shorter moves (lift first, travel, then come down)"
        )
    return None


# ---------------------------------------------------------------------------
# the arms' clearance
# ---------------------------------------------------------------------------


def _rpy(rpy: Sequence[float]) -> np.ndarray:
    r, p, y = (float(v) for v in rpy)
    cr, sr, cp, sp = math.cos(r), math.sin(r), math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _rotvec(r: np.ndarray) -> np.ndarray:
    cos = max(-1.0, min(1.0, (np.trace(r) - 1.0) / 2.0))
    theta = math.acos(cos)
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if theta < 1e-9:
        return 0.5 * v
    if math.pi - theta < 1e-6:
        values, vectors = np.linalg.eigh(r + r.T)
        return vectors[:, int(np.argmax(values))] * theta
    return v * (theta / (2.0 * math.sin(theta)))


def _axis_turn(axis: np.ndarray, angle: float) -> np.ndarray:
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


_GEOMETRY: dict[str, Any] = {}


def arm_geometry() -> dict[str, Any]:
    """The station's arm geometry (loaded once)."""

    if not _GEOMETRY:
        with np.load(ARM_GEOMETRY) as data:
            _GEOMETRY.update({key: np.asarray(data[key]) for key in data.files if key != "meta"})
    return _GEOMETRY


class ArmGate:
    """The real station's arm-collision check over sim-exam's measured joint angles.

    Each arm's base is fitted once, from the first observation's joint angles and TCP pose;
    while the kinematics put the TCP within :data:`GATE_TRUST_M` of the measured one, a
    waypoint's joint solution (a few damped least-squares steps from the measured angles) is
    checked: its links' surface points against the other arm's at its measured angles.
    """

    def __init__(self, state: dict[str, Any], jaw_stroke_m: float = JAW_STROKE_M) -> None:
        self.layout = "r" if jaw_stroke_m > 0.085 else "bench"
        self.tcp_offset = R_TCP_OFFSET_M if self.layout == "r" else TCP_OFFSET_M
        self.jaw_stroke_m = float(jaw_stroke_m)
        geometry = arm_geometry()
        self.chain: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        self.points: dict[str, dict[str, np.ndarray]] = {}
        self.bounds: dict[str, dict[str, tuple[np.ndarray, float]]] = {}
        for arm in ARMS:
            rows = geometry[f"{self.layout}/{arm}/chain"]
            joints = []
            for row in rows:
                origin = np.eye(4)
                origin[:3, :3] = _rpy(row[3:6])
                origin[:3, 3] = row[:3]
                joints.append((origin, np.asarray(row[6:9], float)))
            self.chain[arm] = joints
            self.points[arm] = {
                link: geometry[f"{self.layout}/{arm}/{link}"].astype(float) for link in ARM_LINKS
            }
            self.bounds[arm] = {
                link: (pts.mean(0), float(np.linalg.norm(pts - pts.mean(0), axis=1).max()))
                for link, pts in self.points[arm].items()
            }
        self.base: dict[str, np.ndarray] = {}
        for arm in ARMS:
            q = self.joints(state, arm)
            if q is None:
                continue
            measured = np.eye(4)
            pose = pose_of(state, arm)
            measured[:3, :3], measured[:3, 3] = pose.r, pose.xyz
            self.base[arm] = measured @ np.linalg.inv(self._local(arm, q, 0.0)["tcp"])
        self.refusals = 0

    @staticmethod
    def joints(state: dict[str, Any], arm: str) -> np.ndarray | None:
        value = state.get(f"{arm}_arm_joint_state")
        if value is None:
            return None
        q = np.asarray(value, dtype=float).reshape(-1)
        return q if q.size == 6 and np.all(np.isfinite(q)) else None

    def _local(self, arm: str, q: np.ndarray, opening_m: float) -> dict[str, np.ndarray]:
        """link1 .. link8 and the TCP in the arm's base frame."""

        out: dict[str, np.ndarray] = {}
        t = np.eye(4)
        revolute = zip(self.chain[arm][:6], q, strict=True)
        for number, ((origin, axis), angle) in enumerate(revolute, start=1):
            turn = np.eye(4)
            turn[:3, :3] = _axis_turn(axis, float(angle))
            t = t @ origin @ turn
            out[f"link{number}"] = t
        for number, sign in ((7, 1.0), (8, -1.0)):
            origin, axis = self.chain[arm][number - 1]
            slide = np.eye(4)
            slide[:3, 3] = axis * sign * opening_m / 2.0
            out[f"link{number}"] = t @ origin @ slide
        tip = np.eye(4)
        tip[2, 3] = self.tcp_offset
        out["tcp"] = t @ tip
        return out

    def frames(self, arm: str, q: np.ndarray, opening_m: float = 0.0) -> dict[str, np.ndarray]:
        return {k: self.base[arm] @ v for k, v in self._local(arm, q, opening_m).items()}

    def clearance(
        self,
        q_left: np.ndarray,
        q_right: np.ndarray,
        openings: tuple[float, float] = (0.0, 0.0),
        cutoff: float = 0.1,
    ) -> float:
        """Closest distance (m) between the arms' surfaces, or ``cutoff`` when farther."""

        fa = self.frames("left", q_left, openings[0])
        fb = self.frames("right", q_right, openings[1])
        best = float(cutoff)
        for a, (ca, ra) in self.bounds["left"].items():
            ta = fa[a]
            wa = ta[:3, :3] @ ca + ta[:3, 3]
            for b, (cb, rb) in self.bounds["right"].items():
                tb = fb[b]
                wb = tb[:3, :3] @ cb + tb[:3, 3]
                if float(np.linalg.norm(wa - wb)) - ra - rb >= best:
                    continue
                relative = np.linalg.solve(tb, ta)
                pa = self.points["left"][a] @ relative[:3, :3].T + relative[:3, 3]
                pb = self.points["right"][b]
                low, high = pb.min(0) - best, pb.max(0) + best
                pa = pa[np.all((pa >= low) & (pa <= high), axis=1)]
                if not len(pa):
                    continue
                low, high = pa.min(0) - best, pa.max(0) + best
                pb = pb[np.all((pb >= low) & (pb <= high), axis=1)]
                if not len(pb):
                    continue
                for chunk in range(0, len(pa), 512):
                    d = ((pa[chunk : chunk + 512, None, :] - pb[None, :, :]) ** 2).sum(-1)
                    best = min(best, float(np.sqrt(d.min())))
        return best

    def trusted(self, state: dict[str, Any], arm: str) -> np.ndarray | None:
        """``arm``'s measured joint angles, when the kinematics agree with its measured TCP."""

        if arm not in self.base:
            return None
        q = self.joints(state, arm)
        if q is None:
            return None
        tcp = self.frames(arm, q)["tcp"][:3, 3]
        return q if float(np.linalg.norm(tcp - pose_of(state, arm).xyz)) <= GATE_TRUST_M else None

    def solve(self, arm: str, q: np.ndarray, target: Pose) -> np.ndarray:
        """Joint angles near ``q`` that put ``arm``'s TCP at ``target``."""

        q = np.array(q, dtype=float)
        for _ in range(GATE_IK_ITERATIONS):
            tip = self.frames(arm, q)["tcp"]
            error = np.r_[target.xyz - tip[:3, 3], _rotvec(target.r @ tip[:3, :3].T)]
            if np.linalg.norm(error[:3]) < 1e-4 and np.linalg.norm(error[3:]) < 1e-3:
                break
            jac = np.zeros((6, 6))
            for j in range(6):
                dq = q.copy()
                dq[j] += 1e-6
                moved = self.frames(arm, dq)["tcp"]
                jac[:3, j] = (moved[:3, 3] - tip[:3, 3]) / 1e-6
                jac[3:, j] = _rotvec(moved[:3, :3] @ tip[:3, :3].T) / 1e-6
            q = q + jac.T @ np.linalg.solve(jac @ jac.T + GATE_IK_DAMPING * np.eye(6), error)
        return q

    def refusal(self, state: dict[str, Any], arm: str, target: Pose) -> str | None:
        """Why ``target`` may not be commanded to ``arm`` (the other arm where it is measured)."""

        other = "right" if arm == "left" else "left"
        q_mine, q_theirs = self.trusted(state, arm), self.trusted(state, other)
        if q_mine is None or q_theirs is None:
            return None
        openings = {a: opening_of(state, a) * self.jaw_stroke_m for a in ARMS}

        def gap(q: np.ndarray) -> float:
            mine, theirs = (q, q_theirs)
            pair = (mine, theirs) if arm == "left" else (theirs, mine)
            return self.clearance(*pair, (openings["left"], openings["right"]), ARM_CLEARANCE_M)

        then = gap(self.solve(arm, q_mine, target))
        if then >= ARM_CLEARANCE_M:
            return None
        if then >= gap(q_mine) - 1e-4:
            return None
        self.refusals += 1
        return f"the arms would come within {then:.3f} m of each other"


# ---------------------------------------------------------------------------
# observation and action plumbing
# ---------------------------------------------------------------------------


def _obs(primitives: Any) -> dict[str, Any]:
    obs = primitives.env.get_obs()
    primitives._last_obs = obs
    return obs


def opening_of(state: dict[str, Any], arm: str) -> float:
    """The measured normalised opening of ``arm``'s gripper (0 closed, 1 open)."""

    value = state.get(f"{arm}_ee_joint_state")
    for _ in range(4):
        if value is None or isinstance(value, (int, float)):
            break
        try:
            value = next(iter(value))
        except (TypeError, StopIteration):
            break
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def pose_of(state: dict[str, Any], arm: str) -> Pose:
    """The measured TCP pose of ``arm``."""

    return Pose.of(state[f"{arm}_ee_pose"])


def stroke_of(obs: dict[str, Any]) -> float:
    """The opening (m) a normalised jaw of 1 is: sim-exam says it in every observation
    (``additional_info["jaw_stroke_m"]``: 0.07 in the benchmark tasks, 0.1 in R1-R9)."""

    try:
        value = float((obs.get("additional_info") or {}).get("jaw_stroke_m") or JAW_STROKE_M)
    except (TypeError, ValueError):
        return JAW_STROKE_M
    return value if 0.0 < value <= 0.2 else JAW_STROKE_M


def frequency_of(obs: dict[str, Any]) -> int:
    try:
        return int((obs.get("additional_info") or {}).get("frequency") or DEFAULT_FREQUENCY)
    except (TypeError, ValueError):
        return DEFAULT_FREQUENCY


def _spent(status: dict[str, Any]) -> bool:
    if status.get("over"):
        return True
    try:
        return int(status.get("step", 0)) >= int(status.get("step_limit", 1 << 30))
    except (TypeError, ValueError):
        return False


class _Primitives:
    """What the tools are bound to: the environment, SAM3 and the arms' last commands."""

    def __init__(self, env: Any, sam3_client: Any, obs: dict[str, Any]) -> None:
        import threading

        self.env = env
        self.sam3_client = sam3_client
        self.cancelled = threading.Event()
        self._last_obs = obs
        state = obs.get("state") or {}
        #: what each arm was last told: a TCP pose and a normalised gripper target.  The
        #: commands, not the measured state, are held: an arm told to stay where it is
        #: measured sags by its tracking error, every action.
        self.commands = {arm: pose_of(state, arm) for arm in ARMS}
        self.grips = {arm: opening_of(state, arm) for arm in ARMS}
        self.start = {arm: pose_of(state, arm) for arm in ARMS}
        self.frequency = frequency_of(obs)
        self.jaw_stroke_m = stroke_of(obs)
        self.over = False
        self.gate = ArmGate(state, self.jaw_stroke_m)

    def _check_cancelled(self) -> None:
        if self.cancelled.is_set():
            raise Cancelled()


def _act(primitives: Any) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """One native action: every arm to its command.  Returns (state, status, over)."""

    action: dict[str, list[float]] = {}
    for arm in ARMS:
        action[f"{arm}_ee_pose"] = primitives.commands[arm].values()
        action[f"{arm}_ee_joint_state"] = [float(primitives.grips[arm])]
    _obs_step, _reward, done, info = primitives.env.step(action)
    obs = _obs(primitives)
    status = (info.get("status") or {}) if isinstance(info, dict) else {}
    if done:
        primitives.over = True
    return obs.get("state") or {}, status, bool(done) or _spent(status)


def _command(gripper: Any) -> float | None:
    """1 (close) -> 0.0, -1 (open) -> 1.0, 0 / None (keep) -> None."""

    if gripper is None:
        return None
    g = float(gripper)
    if g > 0:
        return 0.0
    if g < 0:
        return 1.0
    return None


# ---------------------------------------------------------------------------
# motion
# ---------------------------------------------------------------------------


def _line(
    primitives: Any,
    arm: str,
    target: Pose,
    speed: float,
) -> dict[str, Any]:
    """Drive ``arm``'s TCP along the line from its command to ``target``; the other arm holds.

    Stops early, holding the arm where it is measured (``blocked``), when the arm falls behind
    its line and keeps falling behind, cannot get closer to an unsolvable pose, or settles
    short of the target: each is the arm meeting something, which only gets harder the longer
    the target is commanded.
    """

    dt = 1.0 / primitives.frequency
    start = primitives.commands[arm]
    distance = float(np.linalg.norm(target.xyz - start.xyz))
    turn = rotation_angle_deg(start.r, target.r)
    steps = max(1, math.ceil(max(distance / (speed * dt), turn / (TURN_DEG_S * dt))))
    used, blocked, over = 0, False, False
    best, since_best = math.inf, 0
    previous_lag, growing = 0.0, 0
    lag_limit = max(LAG_M, 1.5 * speed * dt)
    gap, gap_deg = math.inf, math.inf
    state: dict[str, Any] = {}
    status: dict[str, Any] = {}
    for k in range(1, steps + SETTLE_ACTIONS + 1):
        primitives._check_cancelled()
        t = min(1.0, k / steps)
        way = Pose(start.xyz + t * (target.xyz - start.xyz), slerp(start.r, target.r, t))
        gate = getattr(primitives, "gate", None)
        if gate is not None:
            current = state or ((primitives._last_obs or {}).get("state") or {})
            if gate.refusal(current, arm, way) is not None:
                # not commanded: the arm holds its last command, as on the real station
                blocked = True
                break
        primitives.commands[arm] = way
        state, status, over = _act(primitives)
        used += 1
        if over:
            break
        now = pose_of(state, arm)
        lag = float(np.linalg.norm(now.xyz - way.xyz))
        lag_deg = rotation_angle_deg(now.r, way.r)
        gap = float(np.linalg.norm(now.xyz - target.xyz))
        gap_deg = rotation_angle_deg(now.r, target.r)
        if k >= steps and gap <= SHORT_M and gap_deg <= SHORT_DEG:
            break
        score = gap + 0.002 * gap_deg  # 1 degree weighs as 2 mm
        if score < best - 2e-4:
            best, since_best = score, 0
        else:
            since_best += 1
        growing = growing + 1 if lag > lag_limit and lag > previous_lag + 1e-4 else 0
        previous_lag = lag
        if growing >= GROWING_ACTIONS:
            blocked = True  # pressed against something on the way
            break
        if (lag > STALL_M or lag_deg > STALL_DEG) and since_best >= STALL_ACTIONS:
            blocked = True  # a pose it cannot reach
            break
        if k >= steps and since_best >= SETTLED_ACTIONS:
            blocked = True  # settled short of the target: resting on something
            break
    never_settled = k >= steps + SETTLE_ACTIONS and (gap > SHORT_M or gap_deg > SHORT_DEG)
    if not over and state and never_settled:
        blocked = True
    if blocked and not over:
        # stop pushing: hold the arm where it is measured
        state = state or ((primitives._last_obs or {}).get("state") or {})
        primitives.commands[arm] = pose_of(state, arm)
        state, status, over = _act(primitives)
        used += 1
    return {"state": state, "status": status, "steps": used, "blocked": blocked, "over": over}


def move_pose(
    primitives: Any,
    xyz: Sequence[float],
    arm: str = "right",
    gripper: float = 0,
    pitch: float | None = None,
    yaw: float | None = None,
    roll: float | None = None,
    speed: float = SPEED_M_S,
) -> dict[str, Any]:
    """Move ``arm``'s TCP along a straight line to ``xyz`` with an orientation (degrees)."""

    if arm not in ARMS:
        return {"error": "arm must be 'left' or 'right'"}
    try:
        target_xyz = [float(v) for v in xyz]
        speed = float(speed)
    except (TypeError, ValueError):
        return {"error": "xyz must be three numbers and speed a number"}
    if len(target_xyz) != 3 or not all(map(math.isfinite, target_xyz)):
        return {"error": "xyz must be three finite numbers"}
    if not 0.0 < speed <= MAX_SPEED_M_S:
        return {"error": f"speed must be in (0, {MAX_SPEED_M_S}] m/s"}
    obs = _obs(primitives)
    state = obs.get("state") or {}
    start = primitives.commands[arm]
    current = angles(start.r)
    want = tuple(
        float(v) if v is not None else c for v, c in zip((pitch, yaw, roll), current, strict=True)
    )
    target = Pose(target_xyz, orientation(*want))
    command = _command(gripper)
    stroke = primitives.jaw_stroke_m
    opening_m = (primitives.grips[arm] if command is None else command) * stroke
    measured = pose_of(state, arm)
    out: dict[str, Any] = {
        "arm": arm,
        "target_xyz": [round(v, 4) for v in target_xyz],
        "start_xyz": [round(float(v), 4) for v in measured.xyz],
    }
    turn = rotation_angle_deg(start.r, target.r)
    why = refusal(arm, target, start, max(opening_m, opening_of(state, arm) * stroke))
    if why is None and turn > MAX_TURN_DEG + 1e-6:
        why = f"a turn of {turn:.0f} degrees; one move_to turns at most {MAX_TURN_DEG:.0f}"
    if why is not None:
        out.update(
            refused=why,
            final_xyz=out["start_xyz"],
            final_angles=measured.summary(),
            dist_to_target_m=round(float(np.linalg.norm(measured.xyz - target.xyz)), 4),
            orientation_error_deg=round(rotation_angle_deg(measured.r, target.r), 1),
            reached=False,
            blocked=False,
            steps_used=0,
        )
        return out
    if command is not None:
        primitives.grips[arm] = command
    run = _line(primitives, arm, target, speed)
    final = pose_of(run["state"], arm) if run["state"] else measured
    dist = float(np.linalg.norm(final.xyz - target.xyz))
    err = rotation_angle_deg(final.r, target.r)
    out.update(
        final_xyz=[round(float(v), 4) for v in final.xyz],
        final_angles=final.summary(),
        dist_to_target_m=round(dist, 4),
        orientation_error_deg=round(err, 1),
        reached=bool(dist <= ARRIVE_M and err <= ARRIVE_DEG),
        blocked=bool(run["blocked"]),
        steps_used=run["steps"],
    )
    if run["over"]:
        out["episode_over"] = True
    return out


def grip(
    primitives: Any, arm: str = "right", gripper: float = 1, opening: float | None = None
) -> dict[str, Any]:
    """Close (1) or open (-1) one gripper and repeat the command until the fingers stop."""

    if arm not in ARMS:
        return {"error": "arm must be 'left' or 'right'"}
    command = _command(gripper)
    if command is None:
        return {"error": "gripper must be 1 (close) or -1 (open)"}
    if opening is not None:
        try:
            opening = float(opening)
        except (TypeError, ValueError):
            return {"error": "opening must be a number between 0 and 1"}
        if command < 0.5 or not 0.0 < opening <= 1.0:
            return {"error": "opening is for an open command, between 0 (excluded) and 1"}
        command = opening
    state = _obs(primitives).get("state") or {}
    before = opening_of(state, arm)
    # the commanded opening moves at the jaws' speed from where it was last told to be: after
    # a close on an object it starts below the measured opening, and nothing moves until it
    # has come up to it
    travel = abs(command - primitives.grips[arm]) * primitives.jaw_stroke_m
    ramp = math.ceil(travel / (JAW_SPEED_M_S / primitives.frequency))
    primitives.grips[arm] = command
    last, steps, over = before, 0, False
    status: dict[str, Any] = {}
    still = 0
    for _ in range(GRIP_MAX_ACTIONS):
        primitives._check_cancelled()
        state, status, over = _act(primitives)
        steps += 1
        if over:
            break
        now = opening_of(state, arm)
        still = still + 1 if abs(now - last) * primitives.jaw_stroke_m < GRIP_STILL_M else 0
        last = now
        if steps >= max(4, ramp + 2) and still >= 2:
            break
    measured = opening_of(state, arm) if state else before
    width = measured * primitives.jaw_stroke_m
    closing = command == 0.0
    out = {
        "arm": arm,
        "gripper": "closed" if closing else "open",
        "opening": round(measured, 3),
        "opening_before": round(before, 3),
        "holding": bool(closing and width > HOLD_MIN_M),
        "width_m": round(width, 4) if closing else None,
        "steps_used": steps,
        "status": {k: status[k] for k in ("step", "step_limit") if k in status},
    }
    if over:
        out["episode_over"] = True
    return out


def home(primitives: Any, arm: str = "both", speed: float = SPEED_M_S) -> dict[str, Any]:
    """Return one arm or both to their starting pose: straight up first, then along a line."""

    if arm not in (*ARMS, "both"):
        return {"error": "arm must be 'left', 'right' or 'both'"}
    arms = ARMS if arm == "both" else (arm,)
    steps, blocked, over = 0, False, False
    for name in arms:
        goal = primitives.start[name]
        now = primitives.commands[name]
        legs = []
        if now.xyz[2] < goal.xyz[2] - HOME_LIFT_BELOW_M:
            legs.append(Pose([now.xyz[0], now.xyz[1], goal.xyz[2]], now.r))
        legs.append(goal)
        for leg in legs:
            run = _line(primitives, name, leg, speed)
            steps += run["steps"]
            blocked = blocked or run["blocked"]
            if run["over"] or run["blocked"]:
                over = run["over"]
                break
        if over or blocked:
            break
    state = (primitives._last_obs or {}).get("state") or {}
    error = max(
        float(np.linalg.norm(pose_of(state, name).xyz - primitives.start[name].xyz))
        for name in arms
    )
    out = {
        "arm": arm,
        "reached": bool(error <= 2 * ARRIVE_M and not blocked),
        "max_error_m": round(error, 4),
        "blocked": blocked,
        "steps_used": steps,
    }
    if over:
        out["episode_over"] = True
    return out


# ---------------------------------------------------------------------------
# the toolkit
# ---------------------------------------------------------------------------


class SimExamToolkit:
    """The robot's tools over an environment that has an observation and an ee action.

    ``env`` has ``get_obs()``, ``step(action) -> (obs, reward, done, info)`` with
    ``info["status"]`` holding ``step`` and ``step_limit``, ``get_status()`` and, optionally,
    ``conclude()`` and ``episode_over()`` (:class:`.xpolicylab_bridge.BridgeEnv`).  The same
    interface as :class:`.robodojo_native.NativeToolkit`, so
    :class:`.robodojo_native.NativeBackend` serves it.
    """

    def __init__(
        self,
        env: Any,
        sam3_client: Any,
        out_dir: Path,
        verdict: Callable[[], bool] | None = None,
    ) -> None:
        import threading

        obs = env.get_obs()
        self._primitives = _Primitives(env, sam3_client, obs)
        self.state = Steps(out_dir)
        self._verdict = verdict
        self._lock = threading.Lock()
        p = self._primitives
        self._tools: dict[str, Callable[..., dict[str, Any]]] = {
            "move_pose": partial(move_pose, p),
            "grip": partial(grip, p),
            "home": partial(home, p),
            "locate": partial(sight.locate, p),
            "back_project": partial(sight.back_project, p),
            "segment": partial(segment, p),
        }
        self.state.record(obs, self._status())

    @property
    def frequency(self) -> int:
        return self._primitives.frequency

    @property
    def jaw_stroke_m(self) -> float:
        """The opening (m) between the pads at a normalised reading of 1."""
        return self._primitives.jaw_stroke_m

    @property
    def start_poses(self) -> dict[str, Pose]:
        return dict(self._primitives.start)

    def _status(self) -> dict[str, Any]:
        try:
            status = self._primitives.env.get_status()
        except Exception:  # noqa: BLE001 - optional metadata
            return {}
        return status if isinstance(status, dict) else {}

    def _envelope(self, step: int, tool: str | None, payload: dict[str, Any]) -> dict[str, Any]:
        index = self.state.index(step)
        record = self.state.records[index]
        status = self._status()
        return {
            "step": index,
            "task_language": record["instruction"],
            "terminated": bool(self.solved()),
            "truncated": record["truncated"],
            "state": {
                "state": record["state"],
                "instruction": record["instruction"],
                "cameras": record["cameras"],
                "frequency": self.frequency,
                "jaw_stroke_m": self.jaw_stroke_m,
                "native_step": status.get("step"),
                "native_step_limit": status.get("step_limit"),
            },
            "log": {"tool": tool, "result": payload},
        }

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
        """Run one tool; a state-changing one answers with the step it recorded."""

        kwargs = dict(input_dict or {})
        if name == "view_env_state":
            try:
                return self._envelope(int(kwargs.get("step", -1)), name, {})
            except IndexError as exc:
                return {"error": str(exc)}
        handler = self._tools.get(name)
        if handler is None:
            return {"error": f"the sim-exam host has no tool {name!r}"}
        with self._lock:
            try:
                payload = handler(**kwargs)
            except Cancelled:
                payload = {"interrupted": True, "code": "tool_cancelled"}
            except TypeError as exc:
                return {"error": f"{name}: {exc}"}
            if name not in STATEFUL:
                return payload
            obs = self._primitives._last_obs or self._primitives.env.get_obs()
            status = self._status()
            if self._primitives.over:
                status = {**status, "over": True}
            step = self.state.record(obs, status)
            return self._envelope(step, name, payload)

    def conclude(self) -> None:
        """The policy has finished: sim-exam holds the arms until its scorer ends the episode."""

        conclude = getattr(self._primitives.env, "conclude", None)
        if callable(conclude):
            conclude()

    def solved(self) -> bool:
        return bool(self._verdict()) if self._verdict is not None else False

    def episode_over(self) -> bool:
        over = getattr(self._primitives.env, "episode_over", None)
        return bool(over()) if callable(over) else False

    def cancel_active_and_wait(self) -> None:
        self._primitives.cancelled.set()

    def close(self) -> None:
        self._primitives.cancelled.set()


__all__ = [
    "ARMS",
    "BASES",
    "CAMERAS",
    "JAW_STROKE_M",
    "stroke_of",
    "MAX_TRAVEL_M",
    "Pose",
    "SimExamToolkit",
    "TABLE_TOP_Z",
    "angles",
    "grip",
    "home",
    "move_pose",
    "orientation",
    "refusal",
]
