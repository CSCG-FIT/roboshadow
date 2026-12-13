"""Record one episode of a policy that only observes and acts, with live progress.

``PolicyEpisode`` is the recorder behind every command that runs an episode
(``run``, ``xpolicylab``, ``hold``, ``teleop``, ``replay``). For one episode it
owns the physics environment and the scorer, executes the 14-D commands it is
given with ``env.step`` and writes the episode directory
(docs/architecture.md): ``scene.json``, ``trace.jsonl``, ``trajectory.json``,
``actions.npz`` and ``summary.json``.

A policy gets two calls. ``observe()`` returns ``env.observe()`` and nothing
else. ``act(values)`` executes one command for ``1 / frequency`` simulated
seconds in the episode's ``env.step`` action mode. Every action is retained;
``sample_frequency`` independently sets the measured trajectory rate and must
divide ``frequency``. Scoring still observes every completed action. The simulation only
advances with ``act``; when the policy's own time is charged as simulated time
(``xpolicylab``, sim_exam/episodes/scheduler.py), the steps the robot spent
waiting for it are ``act(..., source="wait")`` and each request is a row of
``inferences.jsonl``.

For watching an episode while it runs, the recorder also writes

  progress.json        the state of the episode so far; replaced atomically, at
                       most every 2 s of wall time and once when it ends
  progress.jsonl       one row per executed action: simulated time ``t``, ``P``,
                       ``Q``, Score ``S`` and ``wait`` (the robot waited for
                       the policy); committed to storage whenever
                       progress.json is rewritten
  preview/NNNNNN.jpg   the camera frames the policy was given after NNNNNN
                       actions (top | left | right, each 256 px wide), one per
                       ``preview_period_s`` of simulated time
  preview/index.jsonl  one row per mosaic: file, simulated time, action count

and, for reviewing it afterwards, the policy's cameras at every action from
its first observation on:

  observed/<camera>.mp4  the ``top``, ``left`` and ``right`` frames of the
                       state each action starts from, at the camera's
                       resolution and the action rate (real time), H.264 in
                       fragmented MP4: one fragment per keyframe interval
                       (250 frames), playable while it grows and, after a
                       crash, up to its last finished fragment
  observed/index.jsonl one row per video frame: frame number, action count,
                       simulated time and ``observed`` (the policy was sent
                       this frame)

These are previews, not results (AGENTS.md hard rule 6): a result is read
from ``summary.json``. A mosaic, and a video frame the policy observed, is a
copy of what the policy received. A state the policy was not sent (the robot
waited for the policy, or it was busy with a request) is captured by the same
cameras outside the policy's calls and its clock and goes to the video, so the
video does not skip the world moving on. Nothing is interpolated or repeated.

That capture is not only a preview: each work camera keeps a temporal (DLSS)
history, so it changes the next frame the policy is given. From the policy's
first observation on the cameras capture every state an action starts from, as
on the paused clock, where the policy observes every step, so what it sees
does not depend on how long it took to answer, nor on whether the video can be
written.
"""

import io
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from sim_exam.core.contacts import robot_contact_bodies
from sim_exam.core.physics import POLICY_STEP_S, station_label
from sim_exam.core.reward import RewardEvaluator
from sim_exam.io import atomic_bytes, atomic_json

SIDES = ("left", "right")
ACTION_MODES = ("joint", "joint_sample", "tcp", "delta_tcp")
PROGRESS_SCHEMA = "sim_exam.progress.v1"
# Wall time between two rewrites of progress.json.
PROGRESS_PERIOD_S = 2.0
PREVIEW_CAMERAS = ("top", "left", "right")
PREVIEW_WIDTH = 256
PREVIEW_QUALITY = 80
VIDEO_CRF = 23


def frequency_problem(scene, frequency, action_mode="joint"):
    """Why ``scene`` cannot execute ``frequency`` actions per second (None if it can)."""
    if not math.isfinite(frequency) or frequency <= 0:
        return "the action frequency must be finite and positive"
    if action_mode == "delta_tcp" and not math.isclose(
        1 / frequency, POLICY_STEP_S, rel_tol=0, abs_tol=1e-9
    ):
        return f"a delta_tcp action lasts exactly {POLICY_STEP_S:g} s"
    units = [(scene.config["limits"]["substep_ms"] / 1000, "physics substep")]
    if action_mode != "joint_sample":
        units.append(
            (1 / scene.config["control"]["controller_hz"], "controller period")
        )
    for unit, name in units:
        count = 1 / frequency / unit
        if abs(count - round(count)) > 1e-9:
            return f"one action must last a whole number of {unit * 1000:g} ms {name}s"
    return None


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _line(row):
    return json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"


def _scaled(rgb):
    """An H x W x 3 uint8 frame as an image ``PREVIEW_WIDTH`` pixels wide."""
    from PIL import Image

    image = Image.fromarray(np.ascontiguousarray(rgb))
    height = max(1, round(image.height * PREVIEW_WIDTH / image.width))
    return image.resize((PREVIEW_WIDTH, height), Image.Resampling.BILINEAR)


def _jpeg(image):
    stream = io.BytesIO()
    image.save(stream, "JPEG", quality=PREVIEW_QUALITY)
    return stream.getvalue()


def _mosaic(cameras):
    """The work camera frames of one observation side by side."""
    from PIL import Image

    tiles = [_scaled(cameras[role]["rgb"]) for role in PREVIEW_CAMERAS]
    sheet = Image.new(
        "RGB", (PREVIEW_WIDTH * len(tiles), max(tile.height for tile in tiles))
    )
    for index, tile in enumerate(tiles):
        sheet.paste(tile, (index * PREVIEW_WIDTH, 0))
    return sheet


class ObservedVideo:
    """The policy's camera frames, one per state, as MP4s at the action rate.

    ``step`` is the number of actions executed before a frame; frames come in
    order, and a state that already has a frame adds none. ``PolicyEpisode``
    gives a frame to every state an action starts from, so the video plays in
    real time at ``frequency``; ``observed`` says whether the policy was sent
    the frame, and ``index.jsonl`` has the simulated time of every frame.
    """

    def __init__(self, folder, frequency):
        self.folder = Path(folder)
        self.frequency = frequency
        self.count = 0
        self._last_step = None
        self._writers = {}
        self._index = None

    def add(self, step, time_s, cameras, *, observed):
        if step == self._last_step:
            return
        self._last_step = step
        frames = {role: cameras[role]["rgb"] for role in PREVIEW_CAMERAS}
        if not self._writers:
            self._open(frames)
        for role, writer in self._writers.items():
            writer.send(np.ascontiguousarray(frames[role], np.uint8).tobytes())
        row = {"frame": self.count, "step": step, "t": round(time_s, 6)}
        self._index.write(_line({**row, "observed": observed}))
        self.count += 1

    def close(self):
        for writer in self._writers.values():
            writer.close()
        if self._index is not None:
            self._index.close()
        self._writers, self._index = {}, None

    def _open(self, frames):
        import imageio_ffmpeg

        self.folder.mkdir(exist_ok=True)
        # Line buffered: a reader finds whole rows, each for a frame already sent.
        self._index = (self.folder / "index.jsonl").open("w", buffering=1)
        for role, rgb in frames.items():
            writer = imageio_ffmpeg.write_frames(
                str(self.folder / f"{role}.mp4"),
                (rgb.shape[1], rgb.shape[0]),
                fps=self.frequency,
                codec="libx264",
                pix_fmt_in="rgb24",
                pix_fmt_out="yuv420p",
                macro_block_size=2,
                quality=None,
                # A fragment per keyframe (x264's interval: 250 frames, 10 s
                # at 25 fps), each packet written out at once rather than
                # held in ffmpeg's 32 KB buffer, so the file holds every
                # finished fragment while the episode runs or after a crash.
                output_params=[
                    *("-crf", str(VIDEO_CRF), "-preset", "medium"),
                    *("-movflags", "+frag_keyframe+empty_moov+default_base_moof"),
                    *("-flush_packets", "1"),
                ],
            )
            writer.send(None)
            self._writers[role] = writer


class PolicyEpisode:
    """One recorded episode driven through ``observe()`` and ``act(values)``.

    ``action_mode`` is the ``env.step`` mode every command is executed in
    (``"joint"``, ``"tcp"`` or ``"delta_tcp"``; a ``delta_tcp`` action lasts
    exactly 0.1 s, so its ``frequency`` is 10). ``preview_period_s`` is the
    simulated time between two saved camera mosaics; 0 saves none.
    ``sample_frequency`` independently controls measured trajectory frames;
    every action remains in the trace and NPZ, and scoring observes every step.
    ``arm_gate`` is the clearance (m) of the real station's arm-separation gate
    (``PhysicsEnvironment.enable_arm_gate``), None for no gate; ``table_gate`` that
    gate's clearance (m) of a hand above the table top, None for none (it needs
    ``arm_gate``). Both are kept in ``actions.npz`` so that a replay applies them too.
    """

    def __init__(
        self,
        env,
        directory,
        *,
        frequency,
        policy_id,
        action_mode,
        device=None,
        preview_period_s=2.0,
        sample_frequency=None,
        arm_gate=None,
        table_gate=None,
    ):
        if action_mode not in ACTION_MODES:
            raise ValueError(f"action_mode must be one of {', '.join(ACTION_MODES)}")
        problem = frequency_problem(env.scene, frequency, action_mode)
        if problem is not None:
            raise ValueError(f"frequency {frequency}: {problem}")
        if not preview_period_s >= 0:
            raise ValueError("preview_period_s must be positive, or 0 for no previews")
        sample_frequency = frequency if sample_frequency is None else sample_frequency
        stride = frequency / sample_frequency if sample_frequency > 0 else 0
        if stride < 1 or not math.isclose(
            stride, round(stride), rel_tol=0, abs_tol=1e-9
        ):
            raise ValueError("Sample frequency must divide the action frequency")
        self.sample_frequency = sample_frequency
        self.sample_stride = round(stride)
        self.env = env
        self.action_mode = action_mode
        if table_gate is not None and arm_gate is None:
            raise ValueError("table_gate needs arm_gate")
        self.arm_gate, self.table_gate = (
            (None, None)
            if arm_gate is None
            else env.enable_arm_gate(arm_gate, table_gate)
        )
        self.scene = env.scene
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.frequency = frequency
        self.step_s = 1 / frequency
        self.device = device
        self.preview_period_s = preview_period_s
        self.started = time.monotonic()
        self.started_utc = _utc_now()
        names = {
            station_label(label): i for i, label in enumerate(env.model.joint_label)
        }
        self._joints = {
            side: (
                env.model.joint_qd_start.numpy()[
                    [names[f"{side}/joint{i}"] for i in range(1, 9)]
                ],
                env.model.joint_q_start.numpy()[
                    [names[f"{side}/joint{i}"] for i in range(1, 9)]
                ],
            )
            for side in SIDES
        }
        self.evaluator = RewardEvaluator(self.scene, policy_id=policy_id)
        self.state = env.snapshot()
        self.report = self.evaluator.observe(self.state)
        self.actions = []
        self.frames = []
        # Requests the policy was asked, as rows of inferences.jsonl.
        self.inferences = []
        self._inference_file = None
        self.wait_steps = 0
        self.trace = (self.root / "trace.jsonl").open("w")
        atomic_json(self.root / "scene.json", self.scene.to_dict())
        self._record(None, None)

        self._stopped = set()
        self._progress_written = -math.inf
        self._preview_slot = -1
        self.preview_count = 0
        self.video = ObservedVideo(self.root / "observed", frequency)
        # The step the work cameras last captured, None before the policy's
        # first observation.
        self._captured = None
        self._rows = None
        self._monitor("progress.jsonl", self._open_rows)
        self._progress()

    @property
    def finished(self):
        """The scorer has ended the episode; further actions are not executed."""
        return bool(self.report["finished"])

    def _record(self, action, control, source=None, chunk=None):
        if (
            action is not None
            and len(self.actions) % self.sample_stride
            and not self.finished
        ):
            self.trace.write(
                _line(
                    {
                        "action": action,
                        "time_s": self.state["time"],
                        "stage": "policy",
                        "source": source,
                        "chunk": chunk,
                    }
                )
            )
            return
        frame = {
            "time_s": self.state["time"],
            "stage": "policy",
            "bodies": {
                name: [*body["position"], *body["quaternion"]]
                for name, body in self.state["bodies"].items()
            },
            "joints": {
                side: self.env.runtime.get_joint_state(dofs, position_ids=coords)
                .position[0]
                .tolist()
                for side, (dofs, coords) in self._joints.items()
            },
            "progress": self.report["P"],
            "quality": self.report["Q"],
            "score": self.report["Score"],
            "gripper_openings_m": {
                side: g["opening"] for side, g in self.state["grippers"].items()
            },
            "task_feedback": self.state.get("mechanisms", {}),
            "robot_contact_bodies": sorted(robot_contact_bodies(self.state)),
        }
        self.frames.append(frame)
        row = {"action": action, **frame}
        if action is not None:
            row["control"] = control
            row["source"] = source
            row["chunk"] = chunk
        self.trace.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.trace.flush()

    # -- live monitoring ------------------------------------------------------
    #
    # progress.json, progress.jsonl, preview/ and observed/ are previews, so
    # they must not be able to end an episode. Which errors are fatal is decided here:
    #
    # - An OSError while writing one of them (full disk, quota, a stale network
    #   file-system handle, a directory someone removed) is NOT fatal. It is reported once
    #   on stderr and that output stops for the rest of the episode, so a full
    #   disk is not hit again on every step. Only the progress.json written by
    #   ``save_result`` is tried once more: it is the last one, and the one a
    #   reader of a finished episode sees. A stopped video is still released
    #   there (its encoders closed), without writing anything more; the
    #   cameras go on capturing every state (``_capture_unobserved``), since
    #   that changes what the policy sees next.
    # - Any other exception stays fatal: it is a bug here or an observation
    #   that is not what ``env.observe()`` promises, and hiding it would hide it
    #   from the tests too.
    # - scene.json, trace.jsonl, inferences.jsonl, trajectory.json, actions.npz
    #   and summary.json are the measured episode. Failing to write them stays
    #   fatal: an episode that cannot be recorded is not a result.
    #
    # Readers need no cooperation. These are plain files, with no lock, pipe or
    # socket, so a reader that arrives late, stalls or never comes cannot block
    # or fail the writer. Whole files are replaced atomically (never seen half
    # written, and replacing one that a reader holds open is fine), line files
    # only grow by whole lines, and a mosaic or video frame is sent before its
    # index row. Every file is complete from the start of the episode, so a late
    # reader misses nothing; a video is the exception: the encoder adds frames
    # to the file a fragment (one keyframe interval, 250 frames) at a time.

    def _monitor(self, output, write, *, retry=False):
        if output in self._stopped and not retry:
            return
        try:
            write()
        except OSError as error:
            if output not in self._stopped:
                print(
                    f"sim_exam: {output} is no longer written ({error}); "
                    "the episode continues",
                    file=sys.stderr,
                )
            self._stopped.add(output)

    def _open_rows(self):
        # Line buffered: every row reaches the file whole, as soon as it exists.
        self._rows = (self.root / "progress.jsonl").open("w", buffering=1)

    def _commit_rows(self):
        # A flushed row is still only in this host's page cache. Episodes run
        # on shared storage and are watched from another host, which sees a
        # row once it is committed: left to the kernel that was up to 30 s
        # after the action (measured on a network file system).
        if self._rows is not None:
            self._monitor("progress.jsonl", lambda: os.fsync(self._rows.fileno()))

    def _progress(self, *, force=False, last=False):
        """Rewrite progress.json if it is due (``force``: now; ``last``: at the end)."""
        now = time.monotonic()
        if not (force or last) and now - self._progress_written < PROGRESS_PERIOD_S:
            return
        self._progress_written = now
        # The rows first, so that progress.json does not count actions whose
        # rows a reader on another host cannot see yet.
        self._commit_rows()
        value = {
            "schema": PROGRESS_SCHEMA,
            **{
                key: self.report[key]
                for key in ("task", "level", "seed", "variant", "policy_id")
            },
            "instruction": self.scene.goal["instruction"],
            "time_s": self.state["time"],
            "timeout_s": self.scene.config["limits"]["timeout_s"],
            "action_count": len(self.actions),
            "action_hz": self.frequency,
            **{key: self.report[key] for key in ("P", "Q", "Score", "counts")},
            "finished": self.finished,
            "termination_reason": self.report["termination_reason"],
            "started_utc": self.started_utc,
            "updated_utc": _utc_now(),
            "wall_s": now - self.started,
            "inference_count": len(self.inferences),
            "latency_median_s": self._latency_median(),
            "wait_steps": self.wait_steps,
            "preview_count": self.preview_count,
        }
        self._monitor(
            "progress.json",
            lambda: atomic_json(self.root / "progress.json", value),
            retry=last,
        )

    def _latency_median(self):
        # The first request is free (it loads and compiles), so it is left out.
        measured = [row["latency_s"] for row in self.inferences if row["inference"]]
        return float(np.median(measured)) if measured else None

    def _row(self, wait):
        if self._rows is None:
            return
        row = {
            "t": round(self.state["time"], 6),
            **{
                key: round(self.report[name], 6)
                for key, name in (("P", "P"), ("Q", "Q"), ("S", "Score"))
            },
            "wait": wait,
        }
        self._monitor("progress.jsonl", lambda: self._rows.write(_line(row)))

    def _preview(self, observation):
        """Save the frames of ``observation`` if a mosaic is due."""
        if not self.preview_period_s:
            return
        # One mosaic per period: the first observation at or after each multiple.
        slot = math.floor(self.state["time"] / self.preview_period_s + 1e-9)
        if slot <= self._preview_slot:
            return
        self._preview_slot = slot
        self._monitor("preview", lambda: self._save_preview(observation))

    def _film(self, cameras, *, observed):
        step, time_s = len(self.actions), self.state["time"]
        self._monitor(
            "observed",
            lambda: self.video.add(step, time_s, cameras, observed=observed),
        )

    def _capture_unobserved(self):
        """Capture the current state for the video if the cameras have not."""
        # From the policy's first observation on, the cameras capture every
        # state an action starts from, as on the paused clock. Their temporal
        # (DLSS) history makes this part of what the policy sees next, so it
        # happens whether or not the video is still written. A state the
        # policy was not sent (it was waiting for the policy, or busy) is
        # captured here, outside the policy's calls and so outside its clock.
        step = len(self.actions)
        if self._captured in (None, step):
            return
        cameras = self.env.observe(device=self.device)["cameras"]
        self._captured = step
        self._film(cameras, observed=False)

    def _save_preview(self, observation):
        folder = self.root / "preview"
        step = len(self.actions)
        name = f"{step:06d}.jpg"
        # The image first: a reader of the index always finds the file it names.
        atomic_bytes(folder / name, _jpeg(_mosaic(observation["cameras"])))
        with (folder / "index.jsonl").open("a") as index:
            index.write(
                _line({"file": name, "t": round(self.state["time"], 6), "step": step})
            )
        self.preview_count += 1

    # -- the policy's two calls ------------------------------------------------

    def observe(self):
        """``env.observe()`` at the current state; does not advance physics."""
        observation = self.env.observe(device=self.device)
        self._captured = len(self.actions)
        self._preview(observation)
        self._film(observation["cameras"], observed=True)
        self._progress()
        return observation

    def act(self, values, *, source="policy", chunk=None):
        """Execute one 14-D command for ``1 / frequency`` simulated seconds.

        ``source`` is ``"policy"`` for a command the policy chose and
        ``"wait"`` for one repeated while the robot waited for it; ``chunk``
        is ``[inference, index]``, where a policy command came from. Nothing
        is executed once the episode has finished. Once the policy has
        observed, a state it was not sent is first captured by the cameras
        (for ``observed/``, and for their temporal history).
        """
        if self.finished:
            return
        if source not in ("policy", "wait"):
            raise ValueError("source must be policy or wait")
        values = np.asarray(values, dtype=float)
        if values.shape != (14,):
            raise ValueError("A command must contain fourteen values")
        self._capture_unobserved()
        self.state = self.env.step(
            self.step_s, action=values, action_mode=self.action_mode
        )
        self.actions.append(values.tolist())
        self.wait_steps += source == "wait"
        self.report = self.evaluator.observe(self.state)
        self._record(self.actions[-1], self.state["control"], source, chunk)
        self._row(source == "wait")
        self._progress(force=self.finished)

    def record_inference(self, row):
        """Append one request of the policy to ``inferences.jsonl``."""
        if self._inference_file is None:
            self._inference_file = (self.root / "inferences.jsonl").open("w")
        self.inferences.append(dict(row))
        self._inference_file.write(_line(row))
        self._inference_file.flush()

    def save_result(self, *, status, error=None, clock=None, **metadata):
        """Persist the measured frames, actions and final report.

        ``clock`` is how the policy's time was charged (the scheduler's
        summary), None for a policy that takes no time (``hold``).
        """
        if self.frames[-1]["time_s"] != self.state["time"]:
            self._record(None, None)
        self.trace.close()
        if self._inference_file is not None:
            self._inference_file.close()
        self._progress(last=True)
        if self._rows is not None:
            self._monitor("progress.jsonl", self._rows.close, retry=True)
        # A video that stopped on an error is still released here.
        self._monitor("observed", self.video.close, retry=True)
        atomic_json(
            self.root / "trajectory.json",
            {
                "schema": "sim_exam.trajectory.v1",
                "scene": "scene.json",
                "sample_rate_hz": self.sample_frequency,
                "joint_names": [f"joint{i}" for i in range(1, 9)],
                "frames": self.frames,
            },
        )
        np.savez_compressed(
            self.root / "actions.npz",
            schema=np.array("sim_exam.actions.v1"),
            actions=np.asarray(
                self.actions,
                dtype=np.float64 if self.action_mode == "joint_sample" else np.float32,
            ).reshape((-1, 14)),
            policy_hz=np.array(self.frequency),
            action_mode=np.array(self.action_mode),
            sample_hz=np.array(self.sample_frequency),
            **(
                {}
                if self.arm_gate is None
                else {"arm_gate_clearance_m": np.array(self.arm_gate)}
            ),
            **(
                {}
                if self.table_gate is None
                else {"table_gate_clearance_m": np.array(self.table_gate)}
            ),
        )
        summary = {
            **metadata,
            "status": status,
            "error": error,
            "backend": self.env.metadata,
            "report": self.report,
            "action_mode": self.action_mode,
            "action_hz": self.frequency,
            "action_count": len(self.actions),
            "sample_hz": self.sample_frequency,
            "wait_steps": self.wait_steps,
            "clock": clock,
            "simulation_time_s": self.state["time"],
            "wall_time_s": time.monotonic() - self.started,
        }
        atomic_json(self.root / "summary.json", summary)
        return summary
