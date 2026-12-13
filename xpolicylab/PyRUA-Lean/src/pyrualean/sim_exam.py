# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""sim-exam's dual Piper station for code policies, through XPolicyLab.

sim-exam (RoboShadow, https://github.com/CSCG-FIT/roboshadow) evaluates manipulation on two AgileX Piper
arms at a table, simulated on the GPU with SimPhysica: 18 tasks at three levels each.  Its own
environment client (``python -m sim_exam xpolicylab``) runs the simulator, the scorer and
the episode record; PyRUA-Lean answers it as an XPolicyLab policy.  The client takes
absolute end-effector actions (``action_type`` ``ee``): sim-exam solves the inverse
kinematics and limits every joint's speed.  The tools behind this class
(:mod:`pyrualean.hosts.sim_exam_tools`, :mod:`pyrualean.hosts.sim_exam_sight`) turn
straight-line motions into such actions and read the measured state, the colour images, the
top camera's depth and the cameras' calibration (``--depth-calibration`` on sim-exam's
side): nothing privileged.

sim-exam's scorer ends the episode the moment the task succeeds, the time limit is reached,
a failure condition holds, or a guarded stop fires (an arm link over 50 N, or the hand pressing
over 50 N for 1 s).  ``done`` reports the success once the episode is over.  Whether the
simulation pauses while the model thinks is sim-exam's clock (``--latency``), which the task
card states.

The docstrings in this module are the model-facing documentation: the prompt is generated
from them (see :mod:`pyrualean.prompt`), so keep them accurate.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from ._robot import RobotBase
from .robots import RobotAdapter

#: The jaw opening at a normalised reading of 1.0, metres, when the observation does not say
#: (sim-exam sends ``jaw_stroke_m``: 0.07 in the benchmark tasks, 0.1 in R1-R9).
JAW_STROKE_M = 0.07


# ---------------------------------------------------------------------------
# Result types (returned to the policy; all fields are plain Python values)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmState:
    """One arm at a recorded step (measured).

    tcp_pos: the TCP [x, y, z] in the world frame, metres: the point between
        the two fingers' joints, 0.1358 m beyond the wrist flange along the
        pointing direction.  ``move_to`` drives this point.
    pitch / yaw / roll: the gripper's orientation, degrees (see the class
        docstring).  Pointing straight down, ``yaw`` alone says how the fingers
        lie and ``roll`` reads 0.
    quat: the gripper's orientation as a unit quaternion [w, x, y, z].
    gripper: measured opening, normalised: 1.0 = fully open (the task card's
        gripper full opening between the pads), 0.0 = closed on nothing.
    width_m: the measured opening in metres (``gripper`` x the full opening):
        closed on an object, about the object's width across the pads.
    joints: the six arm joint angles, radians.
    """

    tcp_pos: tuple[float, float, float]
    pitch: float
    yaw: float
    roll: float
    quat: tuple[float, float, float, float]
    gripper: float
    width_m: float
    joints: tuple[float, ...]


@dataclass(frozen=True)
class State:
    """Snapshot of both arms at one recorded step.

    step: index of the recorded step (0 = the start).  A new step is
        recorded after every motion call.
    task: the task instruction (authoritative).
    left / right: the two arms (``state.arm("left")`` picks one by name).
    time_s: simulated seconds elapsed (actions executed / frequency).
    time_limit_s: the task's time limit in simulated seconds (None if unknown).
    truncated: the episode is over (time limit, guarded stop, or the scorer
        ended it); no further motion is possible.
    """

    step: int
    task: str
    left: ArmState
    right: ArmState
    time_s: float | None
    time_limit_s: float | None
    truncated: bool

    def arm(self, name: str) -> ArmState:
        if name == "left":
            return self.left
        if name == "right":
            return self.right
        raise ValueError("arm must be 'left' or 'right'")


@dataclass(frozen=True)
class Move:
    """Outcome of ``move_to``.

    target_xyz: the requested TCP position.
    start_xyz / final_xyz: where the TCP was measured before and after.
    dist_to_target_m: distance from ``final_xyz`` to ``target_xyz``.
    orientation_error_deg: how far the final orientation is from the one
        asked (the angles passed, the others as they were commanded).
    pitch / yaw / roll: the orientation the gripper ended with, degrees.
    reached: within 5 mm and 3 degrees of the target.
    refused: why nothing moved (the target is off the table or out of the
        arm's reach, the fingers would go into the table, or the move is
        longer than one call may go), else None.  Nothing was executed.
    blocked: the arm met something: it fell behind its line, could not get
        closer to a pose it cannot reach, or came to rest more than 1 mm short
        of the target (resting on a surface, an object or the other arm).  The
        motion was stopped and the arm holds where it is; ``reached`` may
        still be True when the rest is within 5 mm.
    steps_used: native actions consumed (each 1/frequency simulated seconds).
    truncated: the episode is over.
    """

    arm: str
    target_xyz: tuple[float, float, float]
    start_xyz: tuple[float, float, float]
    final_xyz: tuple[float, float, float]
    dist_to_target_m: float
    orientation_error_deg: float
    pitch: float
    yaw: float
    roll: float
    reached: bool
    refused: str | None
    blocked: bool
    steps_used: int
    truncated: bool


@dataclass(frozen=True)
class Gripper:
    """Outcome of ``set_gripper``.

    commanded: ``"closed"`` or ``"open"``.
    opening: the opening once the fingers stopped (1.0 = open, 0.0 = closed
        on nothing).
    holding: after a close, the fingers stopped more than 4 mm apart:
        something is between them.  It does not say what: check that the
        intended object moves with the arm.
    width_m: after a close, the distance between the pads (about the held
        object's width; 0.001 when nothing is held), else None.
    steps_used: native actions consumed.
    truncated: the episode is over.
    """

    arm: str
    commanded: str
    opening: float
    holding: bool
    width_m: float | None
    steps_used: int
    truncated: bool


@dataclass(frozen=True)
class Home:
    """Outcome of ``home``.

    arm: ``"left"``, ``"right"`` or ``"both"``, as requested.
    reached: every arm named is back within 1 cm of where it started.
    max_error_m: the largest distance from a start position that remains.
    blocked: an arm stopped following its line on the way (see ``Move``).
    steps_used: native actions consumed.
    truncated: the episode is over.
    """

    arm: str
    reached: bool
    max_error_m: float
    blocked: bool
    steps_used: int
    truncated: bool


@dataclass(frozen=True)
class Segment:
    """Outcome of ``segment``.

    found: SAM3 produced a mask scoring at least ``min_score``.
    centroid: (row, col) of the mask centroid (mean of the mask pixels,
        floored), or None.  Pass exactly this pixel, with the same camera, to
        ``back_project``.
    area_px: number of mask pixels (0 when not found).
    score: SAM3 confidence in [0, 1], None when not found.
    box: the mask's bounding box as SAM3 reports it, or None.
    """

    found: bool
    centroid: tuple[int, int] | None
    area_px: int
    score: float | None
    box: Any
    camera: str


@dataclass(frozen=True)
class WorldPoint:
    """Outcome of ``back_project``: the world point seen at one pixel.

    xyz: world [x, y, z], metres: a visible SURFACE point (the top or the
        near side of an object as the camera sees it), not its centre.
    depth_m: distance of that point along the camera's optical axis.
    surface: ``"depth"`` (measured through the top camera's depth image) or
        ``"plane"`` (where the pixel's ray meets the plane ``z = plane_z``).
    """

    pixel: tuple[int, int]
    xyz: tuple[float, float, float]
    depth_m: float
    camera: str
    surface: str


@dataclass(frozen=True)
class ObjectPose:
    """Outcome of ``locate``: an object measured from its mask and the depth image.

    found: SAM3 produced a mask scoring at least ``min_score``.
    center_xyz: [x, y, z] of the middle of the smallest rectangle around the
        object's footprint, at half its height above the table, metres.  None
        when no 3D measurement was possible (see ``note``).
    top_z: height of the object's top surface (the highest points seen).
    height_m: ``top_z`` above the table top (z = -0.008).
    length_m / width_m: the long and the short side of the smallest rectangle
        around the footprint.
    long_axis_deg: direction of the long side on the table, degrees from +x
        (-90 .. 90); of a square, one of its sides.
    grasp_yaw: the ``yaw`` for ``move_to(..., pitch=90, yaw=grasp_yaw)``:
        pointing straight down, the fingers then close across the short side.
    score: SAM3 confidence.
    centroid: (row, col) of the mask in the image, as ``Segment.centroid``.
    area_px: mask pixels.
    camera: the camera measured from (``"cam_head"``).
    note: why there is no 3D measurement (flat, hidden, too few points), else
        None.

    The top camera sees the top and the side facing it (from behind and
    above the robot's base).  The far side, and what other things or the
    arms hide, is not measured: such a footprint can be shorter than the
    object and its centre nearer the camera.
    """

    found: bool
    center_xyz: tuple[float, float, float] | None
    top_z: float | None
    height_m: float | None
    length_m: float | None
    width_m: float | None
    long_axis_deg: float | None
    grasp_yaw: float | None
    score: float | None
    centroid: tuple[int, int] | None
    area_px: int
    camera: str
    note: str | None


STATEFUL_TOOLS = frozenset({"move_pose", "grip", "home"})


def _floats(value: Any, n: int, name: str) -> tuple[float, ...]:
    try:
        vals = tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be {n} numbers, got {value!r}") from exc
    if len(vals) != n or not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{name} must be {n} finite numbers, got {value!r}")
    return vals


def _tuple3(value: Any) -> tuple[float, float, float]:
    try:
        vals = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        vals = ()
    if len(vals) != 3:
        return (math.nan, math.nan, math.nan)
    return vals  # type: ignore[return-value]


def _arm(name: Any) -> str:
    if name not in ("left", "right"):
        raise ValueError(f"arm must be 'left' or 'right', got {name!r}")
    return str(name)


def _camera(name: Any, cameras: tuple[str, ...]) -> str:
    if name not in cameras:
        raise ValueError(f"camera must be one of {cameras}, got {name!r}")
    return str(name)


def _command(value: Any, *, allow_keep: bool) -> int:
    allowed = (-1, 0, 1) if allow_keep else (-1, 1)
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if number not in allowed:
        words = "1 (close), -1 (open) or 0 (keep)" if allow_keep else "1 (close) or -1 (open)"
        raise ValueError(f"gripper must be {words}, got {value!r}")
    return int(number)


def _angle(value: Any, name: str) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number of degrees or None, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _scalar(value: Any, default: float = 0.0) -> float:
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
        return default


def _sequence(value: Any) -> tuple[float, ...]:
    if value is None:
        return ()
    try:
        return tuple(float(v) for v in value)
    except (TypeError, ValueError):
        return ()


def _arm_state(raw: dict[str, Any], name: str, stroke: float = JAW_STROKE_M) -> ArmState:
    from .hosts.sim_exam_tools import angles, quat_to_matrix

    pose = _sequence(raw.get(f"{name}_ee_pose"))
    if len(pose) != 7:
        pose = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    pitch, yaw, roll = angles(quat_to_matrix(pose[3:]))
    opening = _scalar(raw.get(f"{name}_ee_joint_state"))
    return ArmState(
        tcp_pos=pose[:3],  # type: ignore[arg-type]
        pitch=round(pitch, 2),
        yaw=round(yaw, 2),
        roll=round(roll, 2),
        quat=pose[3:],  # type: ignore[arg-type]
        gripper=opening,
        width_m=round(opening * stroke, 4),
        joints=_sequence(raw.get(f"{name}_arm_joint_state")),
    )


# ---------------------------------------------------------------------------
# The robot
# ---------------------------------------------------------------------------


class SimExamRobot(RobotBase):
    """sim-exam's station: two 6-DoF AgileX Piper arms with parallel grippers at a table.

    World frame (the station's): x points FORWARD, from the robot across the
    table, y to the robot's LEFT, z up; metres.  The table top is at
    z = -0.008 (z = 0 is not the table) and spans x -0.165 .. 1.035,
    y -0.8 .. 0.8.  The left arm's base is at (-0.10, +0.34), the right
    arm's at (-0.09, -0.26), both at the near edge facing +x.  Orientations
    are unit quaternions [w, x, y, z].  The arms are ``"left"`` and
    ``"right"`` (``robo.LEFT`` / ``robo.RIGHT``); a motion call moves one arm
    and holds the other where it was last told to be.

    ``move_to`` drives an arm's TCP, the point between the fingers' joints
    (``state().left.tcp_pos``), along a straight line to a world position,
    with an orientation given in degrees: ``pitch`` is how far the gripper
    points below the horizontal (0 level, 90 straight down), ``yaw`` the
    heading of the pointing direction on the table (0 forward along +x, +90
    towards the robot's left, +y) and ``roll`` the turn of the fingers about
    the pointing direction (0: the fingers side by side, closing horizontally,
    as at the start).  Pointing straight down with ``roll`` 0, the fingers
    close along the line at ``yaw + 90`` degrees from +x, that is ACROSS the
    heading: ``locate``'s ``grasp_yaw`` is the yaw that closes them across an
    object's narrow side.  The arms start level-ish (pitch about 6 degrees),
    pointing forward, with their TCPs about 0.40 m above the table.

    Two gripper conventions, do not mix them up.  COMMANDS are signed:
    ``robo.CLOSE`` (1) closes, ``robo.OPEN`` (-1) opens, ``robo.KEEP`` (0)
    leaves the gripper as it was last told.  MEASUREMENTS
    (``state().left.gripper``, ``Gripper.opening``) are openings: 1.0 = open
    (the task card's gripper full opening), 0.0 = closed on nothing.

    Every native action lasts 1/frequency simulated seconds (the task card
    states the frequency); the task's time limit is a number of actions.  The
    task card says whether thinking spends simulated time too (the clock).
    Motion calls block until the primitive finishes and return a typed result;
    nothing is queued.

    sim-exam ends the episode itself: when the task is solved (``done`` is
    then True), at the time limit, when a failure condition holds, or on a
    GUARDED STOP: a contact of an arm link (``link1``-``link5``) above 50 N
    for 5 ms, or of the hand (wrist flange, gripper, fingers) above 50 N held
    for 1 s - pushing hard into the table, an object or the other arm.  A
    shorter press of the hand is only counted.  After that every motion call
    raises ``EpisodeFinished``.

    Perception: a fixed top camera (``cam_head``, behind and above the robot
    looking down the table, with a depth image) and one camera on each wrist
    (``cam_left_wrist``, ``cam_right_wrist``; colour only).  ``locate`` finds
    an object by a text prompt and measures it in 3D from ``cam_head``'s
    depth; ``segment`` / ``back_project`` give a mask centroid and the world
    point at one pixel.  Object poses are never given.
    """

    ARMS: tuple[str, str] = ("left", "right")
    LEFT: str = "left"
    RIGHT: str = "right"
    CLOSE: int = 1
    OPEN: int = -1
    KEEP: int = 0

    RESULT_TYPES: ClassVar[tuple[type, ...]] = (
        State,
        ArmState,
        Move,
        Gripper,
        Home,
        ObjectPose,
        Segment,
        WorldPoint,
    )
    NAME: ClassVar[str] = "sim_exam"
    #: No per-pixel world maps are recorded (back_project reads the depth per pixel).
    ABSENT_MEMBERS: ClassVar[frozenset[str]] = frozenset({"world_map"})
    CAMERAS: ClassVar[tuple[str, ...]] = ("cam_head", "cam_left_wrist", "cam_right_wrist")
    IMAGE_ARTIFACTS: ClassVar[dict[tuple[str, str], str]] = {
        ("cam_head", "high"): "cam_head.png",
        ("cam_left_wrist", "high"): "cam_left_wrist.png",
        ("cam_right_wrist", "high"): "cam_right_wrist.png",
    }
    WORLD_MAP_ARTIFACTS: ClassVar[dict[tuple[str, str], str]] = {}
    ON_MOTION_IMAGES: ClassVar[tuple[str, ...]] = (
        "cam_head.png",
        "cam_left_wrist.png",
        "cam_right_wrist.png",
    )
    STATEFUL_TOOLS: ClassVar[frozenset[str]] = STATEFUL_TOOLS
    SUMMARY_KEYS: ClassVar[tuple[str, ...]] = (
        "reached",
        "refused",
        "blocked",
        "dist_to_target_m",
        "orientation_error_deg",
        "final_xyz",
        "steps_used",
        "max_error_m",
        "holding",
        "opening",
        "width_m",
        "found",
        "score",
        "centroid_rc",
        "center_xyz",
        "top_z",
        "grasp_yaw",
        "world_xyz",
        "surface",
        "truncated",
        "step",
    )

    # -- observation --------------------------------------------------------

    @property
    def task(self) -> str:
        """The task instruction (authoritative).  Read it before planning.

        It names the goal, where the goal's information is (the instruction
        itself, or a card printed on the table that the cameras can see), the
        order and constraints, and what counts as done.
        """
        return super().task

    @property
    def done(self) -> bool:
        """True once sim-exam's scorer has ended the episode with success.

        sim-exam ends the episode the moment the task is solved, so a True
        here means every further motion raises ``EpisodeFinished``.  While
        the episode runs it reads False: judge progress from the images and
        the state.
        """
        return super().done

    def _reported_success(self) -> bool:
        return bool(self._backend.solved())

    def state(self, step: int = -1) -> State:
        """Read the recorded state of both arms.

        Args:
            step: recorded step to read; ``-1`` is the latest, ``0`` the start.
                A new step is recorded after every motion call.
        Returns:
            State with both arms' measured TCP poses, gripper openings and
            joint angles, the simulated time and its limit.
        """
        return super().state(step)

    def image(self, camera: str = "cam_head", *, resolution: str = "high", step: int = -1) -> Any:
        """Load a recorded camera image as a ``numpy`` uint8 array (H, W, 3), RGB.

        Args:
            camera: ``"cam_head"`` (fixed view of the whole table: objects,
                destinations, cards printed on the table, the overall
                layout), ``"cam_left_wrist"`` or ``"cam_right_wrist"`` (on
                the gripper: what that arm is about to grasp or is holding).
            resolution: there is one resolution per camera, ``"high"``.
                Pixel coordinates are (row, col), row 0 at the top.
            step: recorded step, ``-1`` = latest.  ``segment``, ``locate``
                and ``back_project`` always read the CURRENT observation,
                which is the latest recorded step.
        """
        return super().image(camera, resolution=resolution, step=step)

    def world_map(
        self, camera: str = "cam_head", *, resolution: str = "high", step: int = -1
    ) -> Any:
        """Absent (not in the API reference): no per-pixel world maps are recorded."""
        raise ValueError(
            "sim-exam records no world maps; use back_project(row, col, camera) per pixel"
        )

    def camera_meta(self, camera: str = "cam_head", *, step: int = -1) -> dict[str, Any]:
        """Return the calibration of one camera at a recorded step as a dict.

        Keys: ``shape`` (image shape), ``intrinsic_matrix`` (3x3; pixel
        centres at (col + 0.5, row + 0.5)), ``extrinsic_matrix`` (4x4
        camera-to-world in the OpenCV convention: the camera looks along its
        own +z, x to the right of the image, y down) and ``has_depth``.  The
        wrist cameras move with their arm: each step has their pose then.
        """
        camera = _camera(camera, self.CAMERAS)
        payload = self._readonly(self.STATE_TOOL, {"step": int(step)})
        cameras = (payload.get("state") or {}).get("cameras") or {}
        return dict(cameras.get(camera) or {})

    def show(self, camera: str = "cam_head") -> None:
        """Attach the current image of ``camera`` to the feedback of this turn.

        Images are not returned automatically; call ``show("cam_head")``,
        ``show("cam_left_wrist")`` or ``show("cam_right_wrist")`` when *you*
        (the author) need to look at the scene before writing the next turn.
        Costs tokens: look only when a decision depends on it.
        """
        super().show(camera)

    def artifact(self, name: str, *, step: int = -1) -> bytes:
        """Return the raw bytes of a recorded artifact (advanced).

        Names are ``cam_head.png``, ``cam_left_wrist.png`` and
        ``cam_right_wrist.png``.
        """
        return super().artifact(name, step=step)

    # -- perception ---------------------------------------------------------

    def segment(
        self, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
    ) -> Segment:
        """Segment an object in the current image of ``camera`` by a text prompt (SAM3).

        Args:
            text_prompt: what to find, e.g. ``"the yellow cube"``.  Name one
                object by its visible properties.
            camera: ``"cam_head"`` (default), ``"cam_left_wrist"`` or
                ``"cam_right_wrist"``.
            min_score: masks scoring below this are reported as not found.
        Returns:
            Segment; when ``found``, pass ``centroid`` (row, col) to
            ``back_project`` with the same camera to get a world point.  The
            mask is the best match for the text, not a guarantee of identity:
            check where it is against the image.
        Raises:
            ToolError: the camera image or the SAM3 service is unavailable.
        """
        camera = _camera(camera, self.CAMERAS)
        prompt = str(text_prompt)
        if not prompt.strip():
            raise ValueError("text_prompt must not be empty")
        kwargs: dict[str, Any] = {
            "text_prompt": prompt,
            "camera": camera,
            "min_score": float(min_score),
        }
        p = self._readonly("segment", kwargs)
        if not p.get("found"):
            return Segment(False, None, 0, None, None, str(p.get("camera", camera)))
        centroid = p.get("centroid_rc") or ()
        moments = p.get("mask_moments") or ()
        return Segment(
            found=True,
            centroid=(int(centroid[0]), int(centroid[1])) if len(centroid) == 2 else None,
            area_px=int(moments[0]) if moments else 0,
            score=float(p["score"]) if p.get("score") is not None else None,
            box=p.get("box_px"),
            camera=str(p.get("camera", camera)),
        )

    def back_project(
        self, row: int, col: int, camera: str = "cam_head", plane_z: float | None = None
    ) -> WorldPoint:
        """Return the world point seen at one pixel of the current image of ``camera``.

        ``cam_head`` has a depth image: the point is where its ray meets the
        first surface.  A wrist camera has none, so its pixel is only a ray:
        pass ``plane_z``, the height of the surface the pixel shows (the
        table top is -0.008; an object's top is ``locate(...).top_z``), and
        the point is where the ray meets that horizontal plane.  ``plane_z``
        also works for ``cam_head``.

        Args:
            row / col: pixel, row 0 at the top, col 0 at the left.
            camera: the camera the pixel was read from (default ``"cam_head"``).
            plane_z: None (default; ``cam_head`` only) or a height in metres.
        Returns:
            WorldPoint; ``xyz`` is a surface point.  A pixel on an object's
            edge or a thin part can land on the table behind it: prefer
            ``Segment.centroid``.
        Raises:
            ToolError: pixel out of range, no depth there, a wrist camera
            without ``plane_z``, or a ray that never meets the plane.
        """
        camera = _camera(camera, self.CAMERAS)
        kwargs: dict[str, Any] = {"row": int(row), "col": int(col), "camera": camera}
        if plane_z is not None:
            kwargs["plane_z"] = _floats([plane_z], 1, "plane_z")[0]
        p = self._readonly("back_project", kwargs)
        pixel = p.get("pixel") or (int(row), int(col))
        return WorldPoint(
            pixel=(int(pixel[0]), int(pixel[1])),
            xyz=_tuple3(p.get("world_xyz")),
            depth_m=float(p.get("depth_m", math.nan)),
            camera=str(p.get("camera", camera)),
            surface=str(p.get("surface") or ""),
        )

    def locate(
        self, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
    ) -> ObjectPose:
        """Find an object by a text prompt and measure it in 3D from the top camera.

        SAM3 segments the current ``cam_head`` image (as ``segment``); every
        pixel of the mask is projected into the world through the depth
        image, and the points above the table give the object's centre, top,
        footprint and heading.  Nothing moves.

        Args:
            text_prompt: one object by its visible properties, e.g. ``"the
                small red cube on the left"``.
            camera: ``"cam_head"``, the only camera with depth.
            min_score: masks scoring below this are reported as not found.
        Returns:
            ObjectPose.  For a top grasp: ``move_to([x, y, top_z + 0.06],
            pitch=90, yaw=grasp_yaw)`` above it, then down to the height to
            hold it at.  The mask is the best match for the text, not proof
            of identity: check it against the image.
        Raises:
            ToolError: a wrist camera was named, or the camera image, its
            depth or the SAM3 service is unavailable.
        """
        camera = _camera(camera, self.CAMERAS)
        prompt = str(text_prompt)
        if not prompt.strip():
            raise ValueError("text_prompt must not be empty")
        kwargs: dict[str, Any] = {
            "text_prompt": prompt,
            "camera": camera,
            "min_score": float(min_score),
        }
        p = self._readonly("locate", kwargs)
        centroid = p.get("centroid_rc") or ()

        def num(key: str) -> float | None:
            return float(p[key]) if p.get(key) is not None else None

        center = p.get("center_xyz")
        return ObjectPose(
            found=bool(p.get("found")),
            center_xyz=_tuple3(center) if center is not None else None,
            top_z=num("top_z"),
            height_m=num("height_m"),
            length_m=num("length_m"),
            width_m=num("width_m"),
            long_axis_deg=num("long_axis_deg"),
            grasp_yaw=num("grasp_yaw"),
            score=num("score"),
            centroid=(int(centroid[0]), int(centroid[1])) if len(centroid) == 2 else None,
            area_px=int(p.get("area_px") or 0),
            camera=str(p.get("camera", camera)),
            note=str(p["geometry_error"]) if p.get("geometry_error") else None,
        )

    # -- motion -------------------------------------------------------------

    def move_to(
        self,
        xyz: Sequence[float],
        arm: str = "right",
        gripper: int = 0,
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        speed: float = 0.08,
    ) -> Move:
        """Move one arm's TCP along a straight line to a world position, with an orientation.

        Each native action commands the next pose on the line (sim-exam
        solves the inverse kinematics and limits the joints' speed); the
        orientation turns evenly on the way, at most 45 degrees per simulated
        second.  The call then waits up to 15 actions for the arm to settle.

        Refused, with nothing executed (``refused`` says why): a target off
        the table or further than 0.68 m from the arm's shoulder, a TCP above
        z = 0.55, an orientation that would take the fingertips lower than
        4 mm above the table top, or a move longer than 0.35 m (split it:
        lift, travel, come down).

        If the arm meets something (it falls behind the line, cannot reach the
        pose, or comes to rest more than 1 mm short of the target), the motion
        stops and the arm holds where it is: ``blocked``.  The arm is stiff -
        a TCP commanded 1 mm into a rigid surface pushes with over 200 N - and
        a hand pressing over 50 N for 1 s, or an arm link over 50 N at all, is
        a guarded stop that ends the episode, so approach surfaces slowly and
        never aim deep into them.

        Args:
            xyz: target TCP position [x, y, z], metres.
            arm: ``"left"`` or ``"right"``.  The other arm holds.
            gripper: ``robo.CLOSE`` (1) or ``robo.OPEN`` (-1) to command the
                moving arm's gripper from the first action of the motion on,
                ``robo.KEEP`` (0, default) to keep what it was last told (a
                held object stays squeezed).
            pitch / yaw / roll: the orientation to arrive with, degrees (the
                class docstring defines them).  An angle left None keeps its
                current commanded value, so a plain position move does not
                turn the gripper.
            speed: TCP speed along the line, m/s (default 0.08, at most
                0.2).  Go slower (0.02-0.04) for the last centimetres of a
                descent, a placement or an insertion.
        Returns:
            Move; test ``reached`` (within 5 mm and 3 degrees), ``refused``
            and ``blocked``.
        Raises:
            ValueError: a malformed argument (nothing is sent).
        """
        arm = _arm(arm)
        target = _floats(xyz, 3, "xyz")
        command = _command(gripper, allow_keep=True)
        speed = _floats([speed], 1, "speed")[0]
        if not 0.0 < speed <= 0.2:
            raise ValueError(f"speed must be in (0, 0.2] m/s, got {speed!r}")
        kwargs: dict[str, Any] = {
            "xyz": list(target),
            "arm": arm,
            "gripper": command,
            "speed": speed,
        }
        for name, value in (("pitch", pitch), ("yaw", yaw), ("roll", roll)):
            angle = _angle(value, name)
            if angle is not None:
                kwargs[name] = angle
        return self._stateful("move_pose", kwargs, lambda p: self._move(arm, target, p))

    def set_gripper(self, arm: str, gripper: int, opening: float | None = None) -> Gripper:
        """Close or open one gripper, without moving the arms.

        The command is repeated until the fingers stop (4 to 40 native
        actions: the jaws travel 10 cm/s, 7 cm take 0.7 s).  The
        fingers are position-controlled with at most 10 N each: closed on an
        object they squeeze it with a force that grows with how far it keeps
        them apart.  After a close, ``holding`` tells whether something
        stopped the fingers and ``width_m`` how wide it is.  Later motions
        with ``robo.KEEP`` keep commanding what was commanded last.

        Args:
            arm: ``"left"`` or ``"right"``.
            gripper: ``robo.CLOSE`` (1) or ``robo.OPEN`` (-1).
            opening: with ``robo.OPEN`` only: open to this reading
                (0 < opening <= 1) instead of all the way; that fraction of
                the gripper full opening (task card) then fits between the pads.
        Returns:
            Gripper.  ``holding`` is not proof that the INTENDED object is
            held: confirm it moves with the arm (wrist camera, or ``locate``
            it again after a lift).
        """
        arm = _arm(arm)
        command = _command(gripper, allow_keep=False)
        kwargs: dict[str, Any] = {"arm": arm, "gripper": command}
        if opening is not None:
            try:
                fraction = float(opening)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"opening must be a number in (0, 1], got {opening!r}") from exc
            if command != -1 or not 0.0 < fraction <= 1.0:
                raise ValueError("opening goes with robo.OPEN and must be in (0, 1]")
            kwargs["opening"] = fraction

        def build(p: dict[str, Any]) -> Gripper:
            state = self._latest_state()
            width = p.get("width_m")
            return Gripper(
                arm=arm,
                commanded=str(p.get("gripper") or ("closed" if command > 0 else "open")),
                opening=float(p.get("opening", state.arm(arm).gripper)),
                holding=bool(p.get("holding")),
                width_m=float(width) if width is not None else None,
                steps_used=int(p.get("steps_used", 0)),
                truncated=state.truncated,
            )

        return self._stateful("grip", kwargs, build)

    def home(self, arm: str = "both") -> Home:
        """Return an arm, or both, to the pose it had when the episode started.

        A TCP more than 3 cm below its start height first goes straight up,
        then along a straight line back (``move_to``'s speed and blocking
        rules; no travel limit).  The grippers keep what they were told.
        Release what you hold and clear tall things first.

        Args:
            arm: ``"left"``, ``"right"`` or ``"both"`` (default; left first).
        Returns:
            Home; test ``reached``.
        """
        if arm not in (*self.ARMS, "both"):
            raise ValueError(f"arm must be 'left', 'right' or 'both', got {arm!r}")
        which = str(arm)

        def build(p: dict[str, Any]) -> Home:
            return Home(
                arm=str(p.get("arm", which)),
                reached=bool(p.get("reached")),
                max_error_m=float(p.get("max_error_m", math.inf)),
                blocked=bool(p.get("blocked")),
                steps_used=int(p.get("steps_used", 0)),
                truncated=self._latest_state().truncated,
            )

        return self._stateful("home", {"arm": which}, build)

    # -- internals ----------------------------------------------------------

    def _latest_state(self) -> State:
        if self._last_state is None:
            return self.state()
        return self._last_state

    def _move(self, arm: str, target: tuple[float, ...], p: dict[str, Any]) -> Move:
        angles = p.get("final_angles") or {}
        return Move(
            arm=str(p.get("arm", arm)),
            target_xyz=_tuple3(p.get("target_xyz") or target),
            start_xyz=_tuple3(p.get("start_xyz")),
            final_xyz=_tuple3(p.get("final_xyz")),
            dist_to_target_m=float(p.get("dist_to_target_m", math.inf)),
            orientation_error_deg=float(p.get("orientation_error_deg", math.nan)),
            pitch=float(angles.get("pitch", math.nan)),
            yaw=float(angles.get("yaw", math.nan)),
            roll=float(angles.get("roll", math.nan)),
            reached=bool(p.get("reached")),
            refused=str(p["refused"]) if p.get("refused") else None,
            blocked=bool(p.get("blocked")),
            steps_used=int(p.get("steps_used", 0)),
            truncated=self._latest_state().truncated,
        )

    def _state_from_envelope(self, envelope: dict[str, Any]) -> State:
        summary = envelope.get("state") or {}
        raw = summary.get("state") or {}
        frequency = summary.get("frequency")
        try:
            stroke = float(summary.get("jaw_stroke_m") or JAW_STROKE_M)
        except (TypeError, ValueError):
            stroke = JAW_STROKE_M
        step, limit = summary.get("native_step"), summary.get("native_step_limit")

        def seconds(value: Any) -> float | None:
            try:
                return round(int(value) / float(frequency), 3)
            except (TypeError, ValueError, ZeroDivisionError):
                return None

        return State(
            step=int(envelope.get("step", -1)),
            task=str(envelope.get("task_language") or summary.get("instruction") or ""),
            left=_arm_state(raw, "left", stroke),
            right=_arm_state(raw, "right", stroke),
            time_s=seconds(step),
            time_limit_s=seconds(limit),
            truncated=bool(envelope.get("truncated")),
        )

    def _summary_dict(self) -> dict[str, Any]:
        """Compact state for the per-turn tool feedback (host-facing)."""
        state = self.state()
        out: dict[str, Any] = {"step": state.step, "time_s": state.time_s}
        for name in self.ARMS:
            arm = state.arm(name)
            out[f"{name}_tcp"] = [round(v, 4) for v in arm.tcp_pos]
            out[f"{name}_pitch_yaw_roll"] = [
                round(arm.pitch, 1),
                round(arm.yaw, 1),
                round(arm.roll, 1),
            ]
            out[f"{name}_gripper"] = round(arm.gripper, 3)
        out["truncated"] = state.truncated
        return out


ADAPTER = RobotAdapter(
    name="sim_exam",
    robot_cls=SimExamRobot,
    host="pyrualean.hosts.xpolicylab_sim_exam",
    knowledge="sim_exam",
    blurb="a dual-arm AgileX Piper robot in the sim-exam benchmark",
    guides_subdir="",
    guide_names=(),
    show_examples=(
        "`robo.show('cam_head')`, `robo.show('cam_left_wrist')` or `robo.show('cam_right_wrist')`"
    ),
    services="a SAM3 segmentation service",
    services_novla="a SAM3 segmentation service",
)


__all__ = [
    "ADAPTER",
    "ArmState",
    "Gripper",
    "Home",
    "Move",
    "ObjectPose",
    "STATEFUL_TOOLS",
    "Segment",
    "SimExamRobot",
    "State",
    "WorldPoint",
]
