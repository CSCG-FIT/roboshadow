# Writing Your Own Policy

A policy is a Python module that turns observations into 14-D commands. `python -m sim_exam run` loads it, builds the scene of one task, level and seed, and runs one episode: it observes the scene, asks the policy for a command, executes that command with `env.step` and repeats until the scorer ends the episode. The policy only observes and acts: it gets the observation and nothing else, and the simulation advances only through `env.step` with the policy's commands. Nothing sets an object's pose: objects move through physics alone, pushed or carried by the robot or moved by the task's own mechanisms (a conveyor, a door hinge, water).

A minimal example is [`examples/hold_policy.py`](../examples/hold_policy.py); policies served by XPolicyLab (VLAs, world-action models) are evaluated with `python -m sim_exam xpolicylab` instead, see [xpolicylab.md](xpolicylab.md).

## The module contract

```python
# my_policy.py
import numpy as np

ACTION_MODE = "joint"  # joint (default), tcp, delta_tcp or joint_sample
FREQUENCY = 10  # commands per simulated second (default 10)


def make_policy(task):
    # task: {"task", "level", "seed", "variant", "split", "instruction",
    #        "action_mode", "frequency"}
    def act(observation):
        ...
        return command  # 14 values, left arm first

    return act
```

| Name | Required | Meaning |
|---|---|---|
| `make_policy(task)` | yes | Called once per episode, before physics starts. Returns a callable `observation -> command`. |
| `ACTION_MODE` | no | How commands are executed: `joint` (default), `tcp`, `delta_tcp` or `joint_sample` (see [Actions](#actions)). |
| `FREQUENCY` | no | Positive integer, commands per simulated second (default 10). Each command lasts `1 / FREQUENCY` s. |

`task` is a plain dict: the task ID (`"P3"`), `level` (1-3; 1 for the single-setting R tasks), `seed`, `variant` (goal variant), `split` (`train` or `test`), the English `instruction` (also in every observation), and the module's `action_mode` and `frequency`.

`FREQUENCY` must fit the action mode: `delta_tcp` runs at exactly 10 Hz; for `joint` and `tcp`, `1 / FREQUENCY` must be a whole number of 5 ms controller periods and of the level's physics substeps (0.5-2 ms), so 10, 20, 25, 50 and 100 Hz always work; `joint_sample` needs a whole number of physics substeps. `run` checks this, and the module itself, before it writes anything.

The returned callable is called with one observation per command. It may keep state (a closure or an object with `__call__`); `make_policy` is called again for every episode, so nothing carries over between episodes. An exception raised by the policy ends the episode; the error is recorded in `summary.json`.

**What a policy may use.** Only the observation. Do not regenerate the scene from the `task` dict, import simulator internals to read ground truth, or read episode files while the episode runs: such a policy is not evaluated by this benchmark. The goal of each task is in the instruction and, where the instruction says so, on cards or objects in the scene that the cameras see.

## Observations

Each observation is `env.observe()` (`sim_exam/core/observation.py`), a dict:

| Key | Content |
|---|---|
| `cameras["top"]` | `rgb`: H x W x 3 `uint8`; `depth`: H x W `float32`, metric depth along the optical axis (m), 0 where nothing is hit |
| `cameras["left"]`, `cameras["right"]` | wrist cameras, `rgb` only |
| `proprioception` | 14 `float32`, per arm (left first): measured TCP position x, y, z (m), wrist (`link6`) orientation as xyz Euler angles (rad), jaw opening (m) |
| `joint_positions` | 12 `float32`, per arm (left first): measured `joint1`-`joint6` (rad) |
| `instruction` | the task instruction in English: the goal, where to find goal information (the instruction itself or a card on the table), order, constraints and when the task counts as done |
| `time_s` | simulated time (s) |

- Positions and orientations are in the world frame: X forward (away from the robots), Y left, Z up, metres; the table top is at z = 0.041763 m, not 0 ([robot.md](robot.md#coordinate-frames)). The TCP is the point between the finger joints, 0.1358 m along `link6`'s z axis (0.1423 m for R1-R9).
- Images are 1280 x 720 for the benchmark tasks and 1920 x 1080 with real lens distortion for R1-R9; `--camera-size WxH` rescales them (cropping about the centre when the aspect ratio changes). Camera placement and intrinsics: [robot.md](robot.md#cameras).
- Observations contain no goal poses, checkpoints, scores or simulator state. The jaw entries of `proprioception` are entries 6 and 13.

## Actions

Every command has 14 values: seven for the left arm, then seven for the right. The four modes are those of `env.step(..., action_mode=...)` (`sim_exam/core/control.py`; full controller behaviour in [robot.md](robot.md#controller)):

| Mode | Per arm | Units |
|---|---|---|
| `joint` | `[q1, q2, q3, q4, q5, q6, opening]` | absolute joint angles (rad), jaw opening (m) |
| `tcp` | `[x, y, z, roll, pitch, yaw, opening]` | absolute TCP position (m, world), wrist xyz Euler angles (rad), jaw opening (m); laid out like `proprioception` |
| `delta_tcp` | `[dx, dy, dz, droll, dpitch, dyaw, opening]` | TCP translation (m, world axes) and rotation increment (rad), absolute jaw opening (m) |
| `joint_sample` | `[q1, ..., q6, jaw_ref]` | servo references (rad, m) held for whole physics steps |

**`joint`.** An absolute joint target. It is clipped to the joint limits and approached along a straight line in joint space, slowed so that no joint exceeds its speed limit and limited to 5 rad/s² of commanded acceleration; a distant target takes several commands. A target is never rejected. The diagnostics in the trace's `control` field say whether it was `joint_limited`, `speed_limited` or `accel_limited`.

**`tcp`.** An absolute end-effector pose. It is solved by inverse kinematics from the current joint command and the solution is approached like a `joint` target. A pose without an IK solution is not simply rejected: the arm aims at the farthest point on the straight line toward it that does solve (1/2, 1/4, ... 1/32 of the way) and holds when none does. The path between two commands is a joint-space line, not a straight TCP line. `target_fraction` in the diagnostics says how much of the way the step covered.

**`delta_tcp`.** A relative move of exactly 0.1 s. The translation is added along world axes to the *commanded* TCP (forward kinematics of the current joint command, not the measured pose); the rotation is applied as `Rotation.from_euler("xyz", [droll, dpitch, dyaw]) * R_commanded`. The step is interpolated into 200 Hz knots, each solved by IK. If any knot misses the pose tolerance (50 µm, 0.001 rad), leaves the joint limits or needs a joint faster than its limit, that arm keeps its previous command for the step (`accepted: false` and a `reason` in the diagnostics); the other arm continues. All-zero arm deltas solve nothing and hold the arm. The controller does **not** limit the acceleration of `delta_tcp` commands.

**`joint_sample`.** A servo reference held unchanged, with zero target velocity, for whole physics steps: no interpolation, no speed or acceleration limiting and no clipping to the joint stroke. It exists to replay recorded servo streams (R1-R9, [real-replay.md](real-replay.md)); everything about smoothness is up to the sender.

Common rules:

- The jaw `opening` is an absolute target in metres, 0 (closed) to 0.1 m (V100 gripper), approached at up to 0.10 m/s, so a full stroke takes about a second. The jaws grip through position control; how hard they squeeze depends on how far the commanded opening is below the object's width.
- A command that is not 14 finite values, or (except in `joint_sample`) an opening outside the jaw stroke, is an error: the episode ends with that error.
- `proprioception` reports the measured TCP, while `delta_tcp` adds to the commanded one; they differ by the joint tracking error, more so under motion and load.

## Piper hardware limits

Commands must stay within what the real Piper can do. The simulated controller enforces part of this:

| Quantity | Limit | Enforced by the controller |
|---|---|---|
| Joint speed | 3 rad/s per joint (URDF) | yes, in every mode except `joint_sample` |
| Joint acceleration | 5 rad/s² (upper end of the firmware's `max_joint_acc`) | for `joint` and `tcp` commands only |
| Joint jerk | no official value; must not exceed that of the real teleoperation recordings | no |

So a `delta_tcp` or `joint_sample` policy must bound its own acceleration, and every policy its own jerk. Limits are checked on the 25 Hz measured joint angles of an episode, differenced per joint: speed ≤ 3 rad/s; acceleration ≤ 5 rad/s² after a 0.2 s centred moving average. For 10 Hz commands this means that consecutive per-step increments of one joint differ by at most 0.05 rad. The most common way to exceed the limits is near a straight wrist (`joint5` ≈ 0), where a small end-effector rotation needs large, opposite turns of `joint4` and `joint6`. Details and reference values: [robot.md](robot.md#hardware-limits).

Pressing too hard ends the episode with a protective stop: more than 50 N on an arm link for 5 ms, or the hand pushing with more than 50 N for 1 s ([evaluation.md](evaluation.md#protective-stop-and-contact-incidents)).

## Running

Run from the repository root so that the module is importable (or put its directory on `PYTHONPATH`):

```bash
python -m sim_exam run example --policy examples.hold_policy --output data/runs/example-hold
python -m sim_exam run P3 --level 2 --seed 7 --policy my_policy --device cuda:0 --output data/runs/p3-l2-s7
```

| Option | Default | Effect |
|---|---|---|
| `--policy MODULE` | required | importable module defining `make_policy` |
| `--output DIR` | required | new or empty directory; existing episode data is never overwritten |
| `--level N` | 1 | difficulty level 1-3 (single-setting tasks have none) |
| `--seed S`, `--variant V`, `--split train\|test` | 0, 0, `test` | scene randomisation, goal variant and split ([evaluation.md](evaluation.md#seeds-splits-and-goal-variants)) |
| `--device` | `cuda:0` | physics and cameras need CUDA |
| `--max-steps N` | none | stop after N commands; the status is then `partial` if the scorer had not ended the episode yet |
| `--camera-size WxH` | calibrated size | resize the work cameras |

`python -m sim_exam tasks` lists the tasks and their levels. The simulation pauses while the policy computes: its computing time is not charged as simulated time (`xpolicylab` charges it by default). The command prints one JSON line (`status`, `error`, `action_count`, `termination_reason`, `wall_time_s`) and exits with 0 on success, 1 otherwise.

## The episode directory

The output directory has the same layout as `hold` and `xpolicylab` episodes ([architecture.md](architecture.md#episode-directory-and-replay)):

| File | Content |
|---|---|
| `summary.json` | the result: `status` (`success`, `failed`, `partial`, `interrupted`), `error`, and `report` with progress `P`, quality `Q`, `Score` and `SR` ([evaluation.md](evaluation.md#scoring)) |
| `provenance.json` | code, physics-engine and renderer commits (and uncommitted changes), asset release, device, the policy module (with its file and sha256 when it lives outside the repository), action mode and rate |
| `scene.json` | the full initial scene with its `scene_hash` |
| `trace.jsonl`, `trajectory.json` | every command with the controller diagnostics; measured body poses, joints, jaw openings and scores over time |
| `actions.npz` | the N x 14 commands, mode and rate |
| `progress.json`, `progress.jsonl`, `preview/` | live progress and camera mosaics while the episode runs |
| `observed/top.mp4`, `left.mp4`, `right.mp4` | what the policy saw: one frame per command from its first observation on |

Previews and videos are for watching, not results: success is read from `summary.json`.

To look at an episode afterwards:

```bash
python -m sim_exam render data/runs/p3-l2-s7 --video                       # offline path-traced video and WebP
python -m sim_exam render data/runs/p3-l2-s7 --camera-id top --video       # the same, from a work camera
python -m sim_exam replay data/runs/p3-l2-s7 --output data/runs/p3-l2-s7-replay --device cuda:0
```

`render` draws only measured poses ([rendering.md](rendering.md)). `replay` regenerates the scene, refuses it if its `scene_hash` changed, and re-executes the recorded commands from the initial state in fresh physics, with the current scoring ([architecture.md](architecture.md#replay)). GPU physics is not bit-reproducible across processes, so a replay near a threshold can end differently.

## Evaluating a policy

One successful episode says little. A policy's result is its success rate over many seeds, levels and tasks, with failures and interrupted episodes counted. Batch evaluation draws a seed table, runs one `run` episode per row on one or many GPUs and reports per task and level:

```bash
python -m scripts.eval.plan EVAL --policy-kind policy --policy-module my_policy --policy-id my-policy --tasks all --seeds 5
python3 -m scripts.eval.worker EVAL --slots 2
python3 -m scripts.eval.report EVAL --markdown
```

See [batch-evaluation.md](batch-evaluation.md) for the options, Slurm submission and the report; the zero-action `hold` baseline gives the score of doing nothing.
