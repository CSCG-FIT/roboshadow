"""Evaluate a policy served by XPolicyLab on one scene and save the episode.

  python -m sim_exam xpolicylab TASK --policy-name NAME --port PORT --output DIR
      [--host HOST | --url ws://HOST:PORT] [--level N] [--seed S]
      [--variant V] [--split train|test] [--device cuda:0]
      [--action-type joint|ee] [--frequency 25] [--camera-size 640x480]
      [--latency wall|zero|SECONDS|tokens:RATE,OVERHEAD] [--replan-after K] [--align start|time]
      [--inference local|remote] [--preview-period 2.0] [--depth-calibration]
      [--start-pose scene|ready] [--additional-info K=V,...]

RoboShadow is the environment client of XPolicyLab (docs/xpolicylab.md): the
policy server runs elsewhere in the policy's own software stack, and this
process only exchanges observations and actions with it. RoboShadow runs the
episode loop itself (sim_exam/episodes/scheduler.py): it sends observations,
asks for chunks of actions and charges the time the policy takes as
simulated time (``--latency``, ``--replan-after``, ``--align``). With
``--inference remote`` (the policy computes elsewhere, e.g. behind an API)
the simulation runs on while a request is answered, which shortens the wall
time and changes nothing else.

The policy's ``XPolicyLab/policy/NAME/deploy.py`` is not run: either its
deploy loop is XPolicyLab's reference loop (``policy/demo_policy/deploy.py``,
compared as code), whose calls the scheduler makes itself, or it defines
``open_session(model_client, run_id)`` returning an object with ``begin()``,
``send_obs(obs)``, ``request_chunk()`` and ``end()``. Any other policy is
refused before anything is written. Only the scorer ends an episode; a
failure before then leaves an error in the summary, never a result.

The policy sees ``env.observe()`` converted to XPolicyLab's observation format
and nothing else; ``--depth-calibration`` adds the top camera's depth and the
three cameras' calibration, taken from the scene's camera configuration and the
measured wrist poses of the observation. Its actions are absolute targets, one per ``1 / frequency``
seconds of simulated time: joint angles (``--action-type joint``, executed
with ``env.step(..., action_mode="joint")``) or end-effector poses
(``--action-type ee``, ``action_mode="tcp"``). As on the real station, an
arm whose next target would bring the two arms within ``core.arm_gate``'s
clearance of each other is held at its last command instead
(``PhysicsEnvironment.enable_arm_gate``; the trace's ``control`` says
``held``), and so is one whose hand would be commanded below the table top.

The output directory receives the measured episode: provenance, scene,
actions, trajectory, trace, ``inferences.jsonl`` (one row per request) and
summary, in the same layout as ``run``. While
the episode runs, ``progress.json``, ``progress.jsonl`` and, every
``--preview-period`` seconds of simulated time (0 for none), a mosaic of the
camera frames the policy was given in ``preview/`` show how it is going
(sim_exam/episodes/policy_episode.py); they are previews, not results. What
the policy server answers to ``trial_end`` (its own record of the episode,
such as a language model's token counts) is saved as ``policy_report.json``.
"""

import argparse
import ast
import contextlib
import functools
import importlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from sim_exam import paths
from sim_exam.core.arm_gate import CLEARANCE_M, TABLE_CLEARANCE_M
from sim_exam.core.physics import PhysicsEnvironment
from sim_exam.episodes import provenance
from sim_exam.episodes.policy_episode import PolicyEpisode, frequency_problem
from sim_exam.episodes.run import resized_cameras
from sim_exam.episodes.scheduler import ALIGNS, INFERENCES, Clock, Scheduler
from sim_exam.io import atomic_json
from sim_exam.tasks import generate_scene, registry

# XPolicyLab grippers are normalised: 0 is closed, 1 is this opening (m). The
# V100 jaws open to 0.1 m (docs/robot.md); the benchmark tasks normalise to
# 0.07 m, which is 1 there. The real-replay tasks (R1-R9) open to the full
# 0.0996 m as the teleoperators did, so 1 is 0.1 m for them. Every observation
# says which (``additional_info["jaw_stroke_m"]``).
JAW_STROKE_M = 0.07
REAL_REPLAY_JAW_STROKE_M = 0.10
SIDES = ("left", "right")
# ``--start-pose ready``: joints 1-6 of both arms (rad) at the first observation,
# the real station's ready pose (READY_Q of its agent episodes). The scenes
# start at Piper's rest pose (all zeros, the recorded first frame of R1-R9):
# folded, with J2 and J3 at their limits and the wrist straight (J5 = 0, J4 and J6
# on one axis), where a straight TCP line asks J4 and J6 for large, fast turns.
# The real station moves both arms here before its first observation; the
# episode starts here instead (the scene's joints, so scene_hash changes).
READY_JOINTS_RAD = tuple(
    float(v) for v in np.deg2rad([0.0, 40.0, -45.0, 0.0, 45.0, 0.0])
)
START_POSES = ("scene", "ready")
CAMERAS = {"cam_head": "top", "cam_left_wrist": "left", "cam_right_wrist": "right"}
# deploy.yml keys forwarded to the websocket client; absent keys keep its defaults.
TRANSPORT_KEYS = (
    "ws_ping_interval_s",
    "ws_ping_timeout_s",
    "connect_timeout_s",
    "handshake_timeout_s",
    "request_timeout_s",
    "max_connect_attempts",
    "connect_retry_delay_s",
    "max_connect_seconds",
    "close_timeout_s",
)


class Calibration:
    """The work cameras' intrinsics and camera-to-world poses, as a policy may know them.

    Built from the scene's camera configuration (``scene.cameras``): the
    station's calibrated rig, the same for every task, resized as the episode's
    cameras are. The fixed top camera has one pose; a wrist camera's pose is
    its calibrated mount on ``link6`` composed with the ``link6`` pose that the
    observation itself measures (TCP position and wrist orientation, less the
    TCP offset). Nothing is read from the physics state or the renderer.

    Matrices use the OpenCV optical frame (x right, y down, z along the optical
    axis) and pixel centres at ``(col + 0.5, row + 0.5)``.
    """

    def __init__(self, cameras, tcp_offset):
        self.tcp_offset = np.asarray(tcp_offset, dtype=float)
        self.cameras = {}
        for camera in cameras:
            intr = camera["intrinsics"]
            matrix = np.array(
                [
                    [intr["fx"], intr.get("skew", 0.0), intr["cx"]],
                    [0.0, intr["fy"], intr["cy"]],
                    [0.0, 0.0, 1.0],
                ]
            )
            mount = camera.get("mount_body")
            self.cameras[camera["id"]] = {
                "intrinsic": matrix,
                "mount": None
                if mount is None
                else (mount.split("/")[0], np.asarray(camera["mount_transform"])),
                "pose": None if mount else np.asarray(camera["camera_to_world"]),
            }

    @classmethod
    def of(cls, scene):
        return cls(scene.cameras, scene.config["control"]["tcp_offset_m"])

    def extrinsic(self, source, arm):
        """``source``'s 4x4 camera-to-world pose; ``arm`` is the 14-D proprioception."""
        camera = self.cameras[source]
        if camera["mount"] is None:
            return camera["pose"]
        side, mount = camera["mount"]
        values = arm[SIDES.index(side) * 7 :][:7]
        link6 = np.eye(4)
        link6[:3, :3] = Rotation.from_euler("xyz", values[3:6]).as_matrix()
        link6[:3, 3] = np.asarray(values[:3], dtype=float) - link6[:3, :3] @ (
            self.tcp_offset
        )
        return link6 @ mount


def start_from_ready(scene):
    """Start both of ``scene``'s arms at :data:`READY_JOINTS_RAD` (the grippers keep theirs)."""
    for robot in scene.robots:
        for index, value in enumerate(READY_JOINTS_RAD, 1):
            robot["joints"][f"joint{index}"] = value


def jaw_stroke_m(task):
    """The opening (m) that a normalised jaw of 1 means for ``task`` (an id)."""
    from sim_exam.tasks import get_task

    if "real_replay" in get_task(task).capabilities:
        return REAL_REPLAY_JAW_STROKE_M
    return JAW_STROKE_M


def observation_message(
    observation, frequency, calibration=None, episode=None, jaw_stroke=JAW_STROKE_M
):
    """One ``env.observe()`` result in XPolicyLab's observation format (v1.0).

    Poses are ``[x, y, z, qw, qx, qy, qz]`` in the station frame. The top
    camera's depth has no agreed unit in the format and is sent only with a
    ``Calibration``: then every camera also carries ``intrinsic_matrix`` (3x3)
    and ``extrinsics_matrix`` (4x4 camera-to-world, OpenCV optical frame), the
    top camera its ``depth`` (float32 metres along the optical axis, 0 where
    nothing was hit), and ``additional_info["camera_frame"]`` is ``"opencv"``.
    ``episode`` (``task``, ``step``, ``step_limit``: the case, e.g. ``P3-L1``,
    or ``R1`` for a single-setting task, the actions executed so far and the
    most the timeout allows; and how the clock charges the policy: ``latency``,
    ``fixed_latency_s``, ``token_rate``, ``call_overhead_s``) is added to
    ``additional_info``, and so is ``jaw_stroke_m``, the opening a normalised
    jaw of 1 is (``jaw_stroke``).
    """
    arm = observation["proprioception"]
    vision = {}
    for name, source in CAMERAS.items():
        frame = observation["cameras"][source]
        rgb = frame["rgb"]
        vision[name] = {"color": rgb, "shape": list(rgb.shape[:2])}
        if calibration is not None:
            vision[name]["intrinsic_matrix"] = calibration.cameras[source][
                "intrinsic"
            ].astype(np.float32)
            vision[name]["extrinsics_matrix"] = calibration.extrinsic(
                source, arm
            ).astype(np.float32)
            if "depth" in frame:
                vision[name]["depth"] = np.asarray(frame["depth"], dtype=np.float32)
    info = {"frequency": int(frequency), **(episode or {}), "jaw_stroke_m": jaw_stroke}
    if calibration is not None:
        info["camera_frame"] = "opencv"
    return {
        "data_format_version": "v1.0",
        "instruction": observation["instruction"],
        "env_idx": 0,
        "additional_info": info,
        "vision": vision,
        "state": arm_state(arm, observation["joint_positions"], jaw_stroke),
    }


def arm_state(arm, joints, jaw_stroke=JAW_STROKE_M):
    """XPolicyLab's ``state`` of both arms (``*_ee_pose`` is ``[x, y, z, qw, qx, qy, qz]``).

    ``arm`` is the 14-value ``proprioception`` and ``joints`` the 12 measured
    arm joint angles; a jaw opening of ``jaw_stroke`` (m) is 1.
    """
    state = {}
    for index, side in enumerate(SIDES):
        values = arm[index * 7 : index * 7 + 7]
        quaternion = Rotation.from_euler("xyz", values[3:6]).as_quat(scalar_first=True)
        state[f"{side}_arm_joint_state"] = np.array(
            joints[index * 6 : index * 6 + 6], dtype=np.float32
        )
        state[f"{side}_ee_joint_state"] = np.clip(
            np.array([values[6] / jaw_stroke], dtype=np.float32), 0, 1
        )
        # RoboShadow has one end-effector pose: the TCP with the wrist's
        # orientation. It is also what an ee action commands.
        for name in ("ee_pose", "tcp_pose"):
            state[f"{side}_{name}"] = np.r_[values[:3], quaternion].astype(np.float32)
    return state


def _arm_commands(action, key, size, jaw_stroke):
    """Per side: the ``size`` values of ``<side>_<key>`` and the jaw opening (m)."""
    if not isinstance(action, dict):
        raise ValueError("An XPolicyLab action must be a dictionary")
    for side in SIDES:
        arm = np.asarray(action.get(f"{side}_{key}"), dtype=float)
        jaw = np.asarray(action.get(f"{side}_ee_joint_state"), dtype=float)
        if arm.shape != (size,) or jaw.shape != (1,):
            raise ValueError(
                f"The action needs {side}_{key} ({size}) and "
                f"{side}_ee_joint_state (1); --action-type must be the action "
                "type the policy is served with"
            )
        if not np.isfinite(arm).all() or not np.isfinite(jaw).all():
            raise ValueError("An action must contain finite values")
        yield arm, np.clip(jaw[0], 0, 1) * jaw_stroke


def joint_action(action, jaw_stroke=JAW_STROKE_M):
    """An XPolicyLab joint action as the 14-D ``action_mode="joint"`` command."""
    return np.concatenate(
        [
            [*joints, opening]
            for joints, opening in _arm_commands(
                action, "arm_joint_state", 6, jaw_stroke
            )
        ]
    )


def pose_action(action, jaw_stroke=JAW_STROKE_M):
    """An XPolicyLab end-effector action as the 14-D ``action_mode="tcp"`` command.

    Each ``ee_pose`` is ``[x, y, z, qw, qx, qy, qz]`` in the station frame, the
    pose the observation reports; the quaternion need not be normalised.
    """
    values = []
    for pose, opening in _arm_commands(action, "ee_pose", 7, jaw_stroke):
        if np.linalg.norm(pose[3:]) < 1e-6:
            raise ValueError("An ee_pose quaternion must not be zero")
        rotation = Rotation.from_quat(pose[3:], scalar_first=True)
        values.extend([*pose[:3], *rotation.as_euler("xyz"), opening])
    return np.asarray(values)


# XPolicyLab action type: the ``env.step`` action mode that executes it.
ACTION_TYPES = {"joint": "joint", "ee": "tcp"}
# ``env.step`` action mode: an XPolicyLab action as that mode's 14-D command.
COMMANDS = {"joint": joint_action, "tcp": pose_action}


class StandardSession:
    """XPolicyLab's reference deploy loop (``policy/demo_policy/deploy.py``) as calls.

    The loop resets the policy, sends an observation with ``update_obs``
    before every request and after every executed action, and asks for a
    chunk with ``get_action``; with ``eval_batch`` the same calls are the
    one-environment batch forms (``update_obs_batch``, ``get_action_batch``).
    """

    def __init__(self, client, *, batch):
        self.client = client
        self.batch = batch

    def begin(self):
        self.client.call(func_name="reset")

    def send_obs(self, obs):
        if self.batch:
            self.client.call(func_name="update_obs_batch", obs=[obs])
        else:
            self.client.call(func_name="update_obs", obs=obs)

    def request_chunk(self):
        if not self.batch:
            return self.client.call(func_name="get_action")
        chunks = self.client.call(func_name="get_action_batch", obs=[0])
        if not isinstance(chunks, (list, tuple)) or len(chunks) != 1:
            raise ValueError("get_action_batch must return one chunk per environment")
        return chunks[0]

    def end(self):
        pass


def _loop_code(path, name):
    """The code of function ``name`` in ``path`` without docstring and layout."""
    if not path.is_file():
        return None
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                body = body[1:]
            return [ast.dump(node.args), *(ast.dump(statement) for statement in body)]
    return None


def policy_session(policy_name, deploy, config, root=None):
    """``open(model_client, run_id)`` for ``policy_name``'s session.

    ``deploy`` is the policy's deploy module and ``config`` its deploy.yml.
    A deploy module with ``open_session`` provides its own; a deploy loop that
    is XPolicyLab's reference loop, as code, is the standard session. Raises
    ``ValueError`` for any other policy: running its own loop could not
    charge its time.
    """
    if hasattr(deploy, "open_session"):
        return lambda client, run_id: deploy.open_session(client, run_id=run_id)
    root = paths.xpolicylab_root() if root is None else Path(root)
    batch = bool(config.get("eval_batch", False))
    entry = "eval_one_episode_batch" if batch else "eval_one_episode"
    code = _loop_code(root / "policy" / policy_name / "deploy.py", entry)
    reference = _loop_code(root / "policy" / "demo_policy" / "deploy.py", entry)
    if code is None or reference is None or code != reference:
        raise ValueError(
            f"{policy_name}'s {entry}() is not XPolicyLab's reference loop "
            "(policy/demo_policy/deploy.py), so RoboShadow cannot run it on its "
            "clock: give its deploy.py an open_session(model_client, run_id) "
            "(docs/xpolicylab.md)"
        )
    return lambda client, run_id: StandardSession(client, batch=batch)


def add_to_import_path():
    """Make the XPolicyLab checkout importable as ``XPolicyLab`` (and ``client_server``)."""
    root = paths.xpolicylab_root()
    # The checkout is the package ``XPolicyLab`` (found from its parent) and
    # also holds the top-level ``client_server`` package.
    for entry in (str(root), str(root.parent)):
        if entry not in sys.path:
            sys.path.insert(0, entry)


def load_xpolicylab(policy_name):
    """Import XPolicyLab's websocket client and ``policy_name``'s deploy loop.

    Returns ``(WsModelClient, deploy module, deploy.yml contents)``.
    """
    import yaml

    root = paths.xpolicylab_root()
    policy = root / "policy" / policy_name
    if not (policy / "deploy.py").is_file():
        raise ValueError(
            f"No XPolicyLab policy at {policy}: this repository has demo_policy, ACT "
            "and PyRUA_Lean; copy another policy's directory from upstream XPolicyLab "
            "into policy/ or set SIM_EXAM_XPOLICYLAB (docs/xpolicylab.md)"
        )
    add_to_import_path()
    try:
        from client_server.ws import WsModelClient
    except ModuleNotFoundError as error:
        raise ValueError(
            f"XPolicyLab's websocket client needs the module {error.name!r}; "
            "install the xpolicylab dependency group (docs/xpolicylab.md)"
        ) from error
    deploy = importlib.import_module(f"XPolicyLab.policy.{policy_name}.deploy")
    config = yaml.safe_load((policy / "deploy.yml").read_text()) or {}
    return WsModelClient, deploy, config


def evaluate(
    episode,
    connect,
    open_session,
    clock,
    *,
    timer=None,
    gpu=None,
    task=None,
    calibration=None,
):
    """Run ``episode`` with a policy on the scheduler's clock and save it.

    ``connect()`` returns the connected model client and
    ``open_session(client, run_id)`` the policy's session; ``clock`` is the
    scheduler's ``Clock``; ``task`` names the case (``P3-L1``, ``R1``) in
    each observation and ``calibration`` (a ``Calibration``) adds depth and camera
    matrices to it. Returns the summary. The episode is a result
    (``success`` or ``failed`` by the report's SR) only if the scorer ended it
    and the session then ended cleanly. Anything raised before, including a
    ``BaseException`` that is not an ``Exception``, is an error in the
    summary, with the simulated time it happened at; a ``KeyboardInterrupt``
    is ``interrupted``. The server hears ``trial_end`` only for a result; a
    JSON object it answers with is saved as ``policy_report.json``, the
    policy's own account of the episode (tokens, cost, what ran).
    The session is ended only when no request is still being answered in
    the scheduler's thread (an interrupt while waiting for one): the model
    client serves one thread at a time.
    """
    step_limit = round(episode.scene.config["limits"]["timeout_s"] * episode.frequency)
    stroke = jaw_stroke_m(episode.scene.task)
    charging = {
        key: value
        for key, value in clock.describe().items()
        if key in ("latency", "fixed_latency_s", "token_rate", "call_overhead_s")
    }

    def message(observation):
        return observation_message(
            observation,
            episode.frequency,
            calibration,
            episode={
                "task": task,
                "step": len(episode.actions),
                "step_limit": step_limit,
                **charging,
            },
            jaw_stroke=stroke,
        )

    scheduler = Scheduler(
        episode,
        clock,
        message=message,
        command=functools.partial(COMMANDS[episode.action_mode], jaw_stroke=stroke),
        timer=timer,
    )
    status, error, client, session = "failed", None, None, None
    try:
        client = connect()
        client.call(func_name="reset")
        session = open_session(client, str(episode.root.resolve()))
        session.begin()
        scheduler.run(session)
        # Ended here, a failing end() is the episode's error.
        session, ending = None, session
        ending.end()
        status = "success" if episode.report["SR"] else "failed"
    except KeyboardInterrupt:
        status, error = "interrupted", "Evaluation interrupted"
    except BaseException as exc:
        # A policy's own BaseException (an infrastructure failure, sys.exit)
        # is no result either, and must not leave the summary without error.
        error = (
            f"{type(exc).__name__}: {exc} "
            f"(at {episode.state['time']:.3f} s of simulated time)"
        )
    finally:
        if session is not None and not scheduler.calling:
            # Free what the server holds for the episode; the error reported
            # stays the one that ended it.
            with contextlib.suppress(Exception):
                session.end()
        summary = scheduler.close()
        summary["gpu"] = gpu
        result = episode.save_result(status=status, error=error, clock=summary)
        if client is not None:
            try:
                if error is None:
                    answer = client.call(
                        func_name="trial_end",
                        obs={
                            "status": status,
                            "SR": episode.report["SR"],
                            "P": episode.report["P"],
                            "Q": episode.report["Q"],
                        },
                    )
                    if isinstance(answer, dict):
                        atomic_json(episode.root / "policy_report.json", answer)
            finally:
                client.close()
    return result


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m sim_exam xpolicylab",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("task", choices=sorted(registry()))
    p.add_argument("--policy-name", required=True, help="XPolicyLab/policy/<NAME>")
    p.add_argument("--host", default="localhost", help="policy server host")
    p.add_argument("--port", type=int, help="policy server port")
    p.add_argument("--url", help="policy server URL instead of --host/--port")
    p.add_argument("--level", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--variant", type=int, default=0)
    p.add_argument("--split", choices=["train", "test"], default="test")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--frequency",
        type=int,
        default=25,
        help="actions per simulated second (default 25)",
    )
    p.add_argument(
        "--action-type",
        choices=sorted(ACTION_TYPES),
        default="joint",
        help="the action_type the policy is served with: absolute joint targets "
        "(default) or absolute end-effector poses (ee)",
    )
    p.add_argument(
        "--camera-size",
        help="work camera WIDTHxHEIGHT; a new aspect ratio crops about the centre",
    )
    p.add_argument(
        "--latency",
        default="wall",
        help="the simulated time a call of the policy takes: its measured wall "
        "time (wall, the default), none (zero), SECONDS per request, or "
        "tokens:RATE,OVERHEAD (output tokens at RATE per second plus OVERHEAD "
        "seconds per model call, as the session reports them)",
    )
    p.add_argument(
        "--replan-after",
        type=int,
        help="ask for the next chunk once this many actions of the current one "
        "ran (default: when it is used up)",
    )
    p.add_argument(
        "--align",
        choices=ALIGNS,
        help="where a new chunk starts: its first action (start, the default "
        "without --replan-after) or the action planned for now (time)",
    )
    p.add_argument(
        "--timeout-scale",
        type=float,
        default=1.0,
        help="multiply the task's time limit by this (the bonus time is "
        "unchanged); the scene_hash changes with it, and the result is not "
        "comparable with one at the task's own limit",
    )
    p.add_argument(
        "--start-pose",
        choices=START_POSES,
        default="scene",
        help="where the arms are at the first observation: the scene's own joints "
        "(scene, the default) or the real station's ready pose (ready: joints 1-6 "
        "at 0, 40, -45, 0, 45, 0 degrees, the grippers as in the scene); the "
        "scene_hash changes with it",
    )
    p.add_argument(
        "--inference",
        choices=INFERENCES,
        default="local",
        help="where the policy computes: on this node's GPU or next to it "
        "(local, the default: the simulation pauses during every call) or "
        "elsewhere, e.g. behind an API (remote: the simulation runs on while "
        "a request is answered; same result, less wall time)",
    )
    p.add_argument(
        "--preview-period",
        type=float,
        default=2.0,
        help="simulated seconds between saved mosaics of the policy's camera "
        "frames (default 2.0; 0 saves none)",
    )
    p.add_argument(
        "--depth-calibration",
        action="store_true",
        help="also send the top camera's depth and every camera's intrinsic and "
        "camera-to-world matrices (OpenCV frame) with each observation",
    )
    p.add_argument(
        "--additional-info",
        default="",
        help="XPolicyLab's K=V,... run description, recorded in provenance",
    )
    args = p.parse_args(argv)
    if (args.url is None) == (args.port is None):
        p.error("give the policy server as --port (with --host) or as --url")
    url = args.url or f"ws://{args.host}:{args.port}"
    if not args.device.startswith("cuda"):
        p.error("Physics runs on CUDA: pass --device cuda:N")
    if args.frequency < 1:
        p.error("--frequency must be positive")
    if not args.preview_period >= 0:
        p.error("--preview-period must be positive, or 0 for no previews")
    try:
        latency, fixed = Clock.parse_latency(args.latency)
        rate, overhead = Clock.parse_tokens(args.latency)
        clock = Clock(
            latency,
            fixed,
            args.replan_after,
            args.align,
            args.inference,
            token_rate=rate,
            call_overhead_s=overhead,
        )
    except ValueError as error:
        p.error(f"--latency/--replan-after: {error}")
    if args.output.exists() and (
        not args.output.is_dir() or any(args.output.iterdir())
    ):
        p.error(
            "Output must be a new or empty directory; existing episode data is preserved"
        )
    try:
        client_class, deploy, deploy_config = load_xpolicylab(args.policy_name)
    except ValueError as error:
        p.error(str(error))
    if deploy_config.get("protocol", "ws") != "ws":
        p.error(
            f"{args.policy_name} uses the legacy_tcp transport; only ws is supported"
        )
    try:
        open_session = policy_session(args.policy_name, deploy, deploy_config)
    except ValueError as error:
        p.error(str(error))

    scene = generate_scene(
        args.task, args.level, args.seed, split=args.split, variant=args.variant
    )
    if not (math.isfinite(args.timeout_scale) and args.timeout_scale > 0):
        p.error("--timeout-scale must be a positive number")
    if args.timeout_scale != 1:
        limits = scene.config["limits"]
        limits["timeout_s"] = round(limits["timeout_s"] * args.timeout_scale, 9)
    if args.start_pose == "ready":
        start_from_ready(scene)
    if args.camera_size is not None:
        try:
            width, height = map(int, args.camera_size.lower().split("x"))
            scene.cameras = resized_cameras(scene.cameras, width, height)
        except ValueError as error:
            p.error(f"--camera-size: {error}")
    action_mode = ACTION_TYPES[args.action_type]
    problem = frequency_problem(scene, args.frequency, action_mode)
    if problem is not None:
        p.error(f"--frequency {args.frequency}: {problem}")
    args.output.mkdir(parents=True, exist_ok=True)
    record = provenance.collect(
        task=args.task,
        level=args.level,
        seed=args.seed,
        variant=args.variant,
        split=args.split,
        policy=f"XPolicyLab.policy.{args.policy_name}",
        device=args.device,
        solver=None,
        command="xpolicylab",
        argv=sys.argv[1:] if argv is None else argv,
    )
    record["policy"].update(
        xpolicylab=provenance.repository(paths.xpolicylab_root()),
        server=url,
        action_type=args.action_type,
        action_hz=args.frequency,
        clock=clock.describe(),
        depth_calibration=args.depth_calibration,
        timeout_scale=args.timeout_scale,
        start_pose=args.start_pose,
        additional_info=args.additional_info,
        arm_gate={"clearance_m": CLEARANCE_M, "table_clearance_m": TABLE_CLEARANCE_M},
    )
    atomic_json(args.output / "provenance.json", record)

    case_id = (
        args.task
        if scene.config.get("single_setting", False)
        else f"{args.task}-L{args.level}"
    )
    run_id = f"{case_id}-s{args.seed}-v{args.variant}-{time.time_ns()}"
    with PhysicsEnvironment(scene, device=args.device) as env:
        gpu = wp.get_device(args.device).name
        episode = PolicyEpisode(
            env,
            args.output,
            frequency=args.frequency,
            policy_id=f"xpolicylab:{args.policy_name}",
            action_mode=action_mode,
            device=args.device,
            preview_period_s=args.preview_period,
            arm_gate=CLEARANCE_M,
            table_gate=TABLE_CLEARANCE_M,
        )
        transport = {k: deploy_config[k] for k in TRANSPORT_KEYS if k in deploy_config}
        connect = functools.partial(
            client_class,
            url=url,
            evaluation_id=run_id,
            trial_id=run_id,
            action_case_id=case_id,
            **transport,
        )
        result = evaluate(
            episode,
            connect,
            open_session,
            clock,
            gpu=gpu,
            task=case_id,
            calibration=Calibration.of(scene) if args.depth_calibration else None,
        )
    print(
        json.dumps(
            {
                **{k: result[k] for k in ["status", "error", "action_count"]},
                "termination_reason": result["report"]["termination_reason"],
                "wall_time_s": result["wall_time_s"],
            },
            ensure_ascii=False,
        )
    )
    raise SystemExit(0 if result["status"] == "success" else 1)


if __name__ == "__main__":
    main()
