# Evaluating policies with XPolicyLab

[XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) wraps every policy (VLA, WAM, …) in an adapter that a policy server loads; the evaluation environment is the client and exchanges observations and actions with it over a WebSocket. RoboShadow is one such environment client: `python -m sim_exam xpolicylab` evaluates a policy served by XPolicyLab on one scene and writes an episode directory with the same layout as `run`.

- The policy sees only what `env.observe()` returns ([evaluation.md](evaluation.md#observation)); it sees no scene, goal poses or measured state.
- Actions are absolute targets: joint angles (XPolicyLab `action_type=joint`) or end-effector poses (`action_type=ee`), executed by `env.step` in `joint` or `tcp` mode ([evaluation.md](evaluation.md#action)).
- Scoring, time limits, protective stops and contact counting are the same for every policy.
- Wall-clock time spent on policy inference is charged as simulated time: while the policy thinks the robot can only execute the actions it already has, and stands still when there are none, while the world keeps moving (see [Episode loop and clock](#episode-loop-and-clock)).

The code is in four places:

- `sim_exam/episodes/xpolicylab.py`: the XPolicyLab side: observation and action format conversion, the policy session (the standard session `StandardSession` or the policy's own `open_session`), the client and the command line.
- `sim_exam/episodes/scheduler.py`: the `Scheduler`, which sends observations and fetches action chunks on a virtual clock and places the policy's latency on the simulated time axis. It knows nothing about XPolicyLab.
- `sim_exam/episodes/policy_episode.py`: the episode recorder `PolicyEpisode`, which executes actions, scores them and writes the episode directory. It knows nothing about XPolicyLab. The zero-action baseline `python -m sim_exam hold` and `python -m sim_exam run --policy` use it too ([batch-evaluation.md](batch-evaluation.md#zero-action-baseline-hold)).
- `xpolicylab/`: robot configuration and the environment-side entry point that XPolicyLab needs, scripts for building policy-server environments and starting servers, and the PyRUA-Lean submodule (a policy in which a language model writes code that drives the robot; see [PyRUA-Lean](#pyrua-lean)).

This page covers a single episode. For evaluating a policy over the whole "task × level × seed" table and comparing it with the zero-action baseline, see [batch-evaluation.md](batch-evaluation.md).

## Layout

XPolicyLab requires its checkout to sit under a "bench root" and reads the robot configuration from there. RoboShadow's bench root is `xpolicylab/` in the repository:

```text
xpolicylab/
  env_cfg/piper.yml              env_cfg_type "piper": dual Piper, 6 joints + 1 gripper per arm
  env_cfg/robot/_robot_info.json
  env_cfg/sim/sim_exam.yml       one environment per process
  envs/ACT.txt                   dependency list of a policy server, one per policy (also envs/PyRUA_Lean.txt)
  scripts/eval_policy.sh         environment-side entry point called by XPolicyLab's eval.sh
  scripts/build_policy_env.sh    build a policy server's Python environment from its dependency list
  scripts/serve_policy.sh        start the server of one policy
  scripts/act_untrained_checkpoint.py   write untrained ACT weights, only to check the pipeline
  XPolicyLab/                    XPolicyLab, a submodule pinned to one commit
  PyRUA-Lean/                    PyRUA-Lean, a submodule pinned to one commit; XPolicyLab/policy/PyRUA_Lean links to its adapter
```

```bash
git submodule update --init xpolicylab/XPolicyLab
```

- `git clone --recurse-submodules` fetches it along with everything else; for an existing clone or a new worktree use the command above (about 150 MB).
- The submodule is pinned to one commit and does not follow XPolicyLab's `main`: adapters change almost daily, and results must map to a concrete version. An episode's `provenance.json` records the commit actually used and whether it had uncommitted changes (`policy.xpolicylab`).
- The policy server also reads `env_cfg/`. To run the server on another machine, copy the whole `xpolicylab/` directory (including submodules) there and use the same commit on both sides.
- To use another checkout, point `SIM_EXAM_XPOLICYLAB` at it; the directory must be named `XPolicyLab`. In a directory made by `scripts/freeze-code.sh` this submodule is empty, so evaluations from a frozen directory must set it. A checkout used by the server also needs the same `env_cfg/` in its parent directory and must not be a symlink: XPolicyLab finds its configuration through `../../env_cfg` relative to its own file, and a symlink resolves elsewhere.

### Changing the pinned commit

```bash
git -C xpolicylab/XPolicyLab fetch origin
git -C xpolicylab/XPolicyLab checkout <commit>
git add xpolicylab/XPolicyLab
```

After switching, run the pipeline self-check below, then commit the pointer together with any adaptation it needs. If XPolicyLab's observation format, the calls its reference loop (`policy/demo_policy/deploy.py`) makes, or the transport protocol change, `sim_exam/episodes/xpolicylab.py` has to follow: once the reference loop changes, every policy without an `open_session` is rejected (see [Session](#episode-loop-and-clock)).

When the adapter needs an option or fix that upstream does not have, make the change inside the submodule on a branch named `sim-exam/<topic>` rather than keeping patch files in the main repository. Such branches must be pushed to the XPolicyLab fork that the submodule points to, and the submodule pointer in the main repository may only point to a pushed commit. To move to a newer upstream commit, add the upstream remote, merge or rebase those branches onto it, push to the fork, then switch the pointer as above. Do not force-push over a fork commit that a main-repository commit already points to: submodule checkouts of those commits would fail.

The pinned commit carries these changes on top of upstream (see the XPolicyLab fork for the exact commits):

| Change | Why upstream lacks it |
|---|---|
| The VPP2 adapter gains `bundle_env_cfg_type` (the robot the weights were trained on) and `video_block_split` (split the video modules across two GPUs) | VPP2 accepts only `arx_x5` and keeps the whole model on one GPU, which does not fit on 24 GB |
| ACT's temporal ensemble (`temporal_agg`, on by default) keeps only the latest `chunk_size` predictions and `reset` clears it in place; actions are bit-identical to before | After 5000 executed actions per episode, fetching another action fails (a CUDA assertion on GPU), after which that server is unusable; the ensemble table also takes 1.4 GB of GPU memory and is reallocated on every `reset` |
| `policy/PyRUA_Lean` is a symlink to `../../PyRUA-Lean/integrations/xpolicylab/PyRUA_Lean`, the adapter in the neighbouring PyRUA-Lean submodule | Upstream has no PyRUA_Lean; the adapter lives in PyRUA-Lean's own repository and its instructions ask for it to be copied or linked into `policy/`. Outside this directory layout the link dangles and the policy does not exist |

When you use another checkout (`SIM_EXAM_XPOLICYLAB` on both the environment side and the server side), it must contain the changes the evaluation needs. `provenance.json` records the commit actually used.

### Pipeline self-check

XPolicyLab's own `demo_policy` loads no model and returns two all-zero joint targets each time; use it to check that both ends connect. Run the server in an environment that has the eight server packages listed in [Dependencies](#dependencies):

```bash
cd xpolicylab/XPolicyLab
PYTHONPATH=$PWD/..:$PWD python setup_policy_server.py --config_path policy/demo_policy/deploy.yml --overrides port=19000 host=127.0.0.1 bench_name=sim-exam task_name=example-L1 ckpt_name=none env_cfg_type=piper seed=0 policy_name=demo_policy action_type=joint
```

```bash
python -m sim_exam xpolicylab example --policy-name demo_policy --port 19000 --device cuda:0 --output data/runs/xpl-demo
```

The episode should execute 1500 actions and end with `timeout` (SR = 0, exit code 1): both arms receive the zero pose and the grippers close.

## Dependencies

The environment side uses only XPolicyLab's WebSocket client and needs `websockets`, `msgpack`, `msgpack-numpy` and `pydantic`. These (plus `h5py`) are in the `xpolicylab` dependency group of `pyproject.toml`:

```bash
uv sync --locked --group xpolicylab
```

Policy servers run in each policy's own environment, not in RoboShadow's. Their dependencies have two layers:

- XPolicyLab's server itself (`setup_policy_server.py`, the same for every policy including `demo_policy`) needs `numpy`, `pyyaml`, `opencv-python-headless` (`cv2`), `h5py`, `websockets`, `msgpack`, `msgpack-numpy` and `pydantic`: besides the four transport packages it imports XPolicyLab's image and file utilities.
- The policy's own model dependencies (torch, …); see that policy's `install.sh`.

`scripts/build_policy_env.sh` builds such an environment from `xpolicylab/envs/<policy>.txt` (see [Policy server](#policy-server)); elsewhere install the policy as its `install.sh` describes.

## Model weights

Policy weights and upstream code are not part of the repository and do not go into the submodule directories. Keep them in a directory of your own (for example `models/<model>/<download date>/`) and point the adapter at them with its checkpoint option or environment variable:

- Keep the layout of the upstream model repository, verify the checksums after download and make the directory read-only.
- Note the source, version and usage in a `README.md`, and list every file's size and checksum in an `index.json`.
- Write training outputs and exported weights to your own directories, not there.
- When an adapter supports an environment variable for the weight location, use it rather than creating links inside the submodule.

The upstream VPP2 adapter accepts only `arx_x5` and keeps the whole model on a single GPU, which does not fit on 24 GB cards. Serving it on `piper` with two 24 GB GPUs needs the options `bundle_env_cfg_type` and `video_block_split`, which the pinned commit has. A batch-evaluation worker has one GPU per job, so start such a server elsewhere and connect the workers with `--url` ([batch-evaluation.md](batch-evaluation.md#worker)).

## Policy server

Policy servers use their own Python environments. Two scripts in the repository build the environment and start the server; elsewhere you can keep using XPolicyLab's `policy/<name>/setup_eval_policy_server.sh` (with `env_cfg_type` set to `piper`).

### Environment

```bash
xpolicylab/scripts/build_policy_env.sh POLICY [DEST]
```

- It needs network access to PyPI. With uv it creates a venv at `DEST` (default `<data dir>/envs/<policy>`), installs `xpolicylab/envs/<policy>.txt` and prints what it installed.
- An existing `DEST` is not overwritten; delete it to rebuild.
- Currently only `envs/ACT.txt` and `envs/PyRUA_Lean.txt` exist. `ACT.txt` pins `torch 2.4.1` (the version the adapter itself pins), the matching `torchvision 0.19.1`, `numpy 1.26.4`, `ipython` and `packaging` for ACT's DETR code, and the server dependencies above: 53 packages, about 3.9 GB. A list covers serving only; training needs more. Add a list like it for a new policy.

### Starting a server

```bash
xpolicylab/scripts/serve_policy.sh POLICY PORT [key=value ...]
```

```bash
xpolicylab/scripts/serve_policy.sh ACT 19000 ckpt_dir=/abs/checkpoints/ACT-run
```

- It starts XPolicyLab's `setup_policy_server.py` with the environment built above and replaces itself with the server process, so signals sent to the script (`scancel`, a worker's termination) reach the server directly.
- The server is fixed to `env_cfg_type=piper` and the WebSocket protocol, and listens on `127.0.0.1:PORT` by default.
- A policy server keeps the state of one episode: to run several episodes at once, start several servers on different ports.
- `key=value` arguments override that policy's `deploy.yml`. They follow the script's defaults (`host=127.0.0.1`, `bench_name=sim-exam`, `task_name=all`, `seed=0`, `policy_name`, `action_type=joint`) and replace them; `port`, `env_cfg_type` and `protocol` are fixed by the script and cannot be overridden. Values are parsed as Python literals, so write `temporal_agg=False`, not `false`. Use absolute paths, because the server runs in the XPolicyLab directory.
- The caller's `PYTHONPATH` is not passed on: the server imports only from its own environment and XPolicyLab.

| Variable | Default | Purpose |
|---|---|---|
| `POLICY_ENV` | `<data dir>/envs/<policy>` | the policy's Python environment |
| `TORCH_HOME` | `<data dir>/cache/torch` | torch download cache (ACT's ResNet18 backbone); if absent it is simply downloaded again |
| `SIM_EXAM_DATA` | `data/` of the checkout containing the script | data directory; only supplies the defaults of `POLICY_ENV` and `TORCH_HOME` |
| `SIM_EXAM_XPOLICYLAB` | the submodule of the checkout containing the script | the XPolicyLab checkout |
| `LAUNCHER` | empty | optional command prefix used to launch the Python interpreter (for example a container launcher); set it empty to run the environment's Python directly |

If the environment or policy directory does not exist, the script exits with 1 before starting anything and names the variable that pointed there; a usage error exits with 2. From a frozen directory ([batch-evaluation.md](batch-evaluation.md#running-from-frozen-code)) the default locations do not exist, and when the caller points `SIM_EXAM_DATA` at a temporary directory the environment and cache defaults are wrong too: in both cases give `POLICY_ENV`, `TORCH_HOME` and `SIM_EXAM_XPOLICYLAB` explicitly.

### ACT

- The ACT server needs `ckpt_dir=<absolute path>` (or `ckpt_name`) containing `policy_last.ckpt` and `dataset_stats.pkl`. The action dimension comes from the robot in `env_cfg` (14 for `piper`) and is passed to the adapter by the script.
- The pinned commit contains the ACT temporal-ensemble fix (see the table above). Another XPolicyLab checkout needs it too, unless every episode has at most 5000 actions: with `temporal_agg` on (the default), upstream ACT fetches an action after every executed action and fails after 5000. An episode has at most time limit × `--frequency` actions; the environment side defaults to 25 actions per simulated second, so episodes with a time limit above 200 simulated seconds are affected.
- There are no trained ACT weights in the repository. `xpolicylab/scripts/act_untrained_checkpoint.py OUT [--seed 0] [--action-std 0.05]` writes an **untrained** checkpoint (run with the ACT environment's Python on a GPU; an existing `OUT` is not overwritten) that only checks the path from server to report; scores obtained with it are meaningless. Commands are in [batch-evaluation.md](batch-evaluation.md#checking-the-pipeline-with-an-untrained-act), latency and memory in [batch-evaluation.md](batch-evaluation.md#timing-and-size).

## Running

Start the server first (previous section; use the `action_type` the policy supports, `joint` or `ee`), then run the environment side with a matching `--action-type`:

```bash
python -m sim_exam xpolicylab P3 --level 1 --seed 0 --policy-name Pi_05 --host 10.0.0.5 --port 19000 --device cuda:0 --output data/runs/p3-l1-pi05
```

| Option | Default | Purpose |
|---|---|---|
| `--policy-name` | required | `XPolicyLab/policy/<name>`; the environment side checks its `deploy.py` (see [Episode loop and clock](#episode-loop-and-clock)) and reads the transport settings in `deploy.yml` |
| `--host`, `--port` or `--url` | `localhost` | address of the policy server |
| `--level`, `--seed`, `--variant`, `--split` | 1, 0, 0, `test` | the scene, as in `run` |
| `--action-type` | `joint` | action type the policy returns; must equal the server's `action_type`: `joint` (joint targets) or `ee` (end-effector pose) |
| `--frequency` | 25 | actions executed per simulated second; must divide 200 (controller period 5 ms) and each step must be a whole number of physics substeps |
| `--camera-size` | the scene's resolution (benchmark tasks 1280×720, R1–R9 1920×1080) | working-camera resolution, as in `run` |
| `--latency` | `wall` | simulated time one policy call occupies: measured wall-clock time (`wall`), 0 (`zero`), a fixed number of seconds per action fetch (for example `0.3`; observations are not timed), or by amount of model output (`tokens:50,2`; see [Episode loop and clock](#episode-loop-and-clock)) |
| `--replan-after` | none | fetch the next chunk after the current one has executed this many actions; without it the chunk is used up first (synchronous) |
| `--align` | `start`; `time` when `--replan-after` is given | whether a new chunk starts from its first action (`start`) or skips actions whose planned time has already passed (`time`) |
| `--timeout-scale` | 1 | multiply the task's time limit by this number (reward time unchanged). `scene_hash` changes with it and the result is not comparable with results under the task's own limit; recorded in `provenance.json` as `policy.timeout_scale` |
| `--start-pose` | `scene` | where the arms are at the first observation: `scene` is the scene's own joints; `ready` is the real workstation's ready pose, joints 1–6 of both arms at 0, 40, −45, 0, 45, 0° with grippers as in the scene. R1–R9 scenes start from Piper's stowed pose (all zeros, the first frame of the recording): J2 and J3 folded at their limits, the wrist straight (J5 = 0, J4 and J6 coaxial), so any straight end-effector line with a small orientation change needs large, fast J4 and J6 rotations. On the real station both arms are first moved to the ready pose before the first observation (the RoboBench agent episode); `ready` lets a simulated episode start directly from there, and the move is not simulated. `scene_hash` changes; recorded as `policy.start_pose` in `provenance.json` |
| `--inference` | `local` | where the policy computes: on this machine's GPU or the same node (`local`, simulation is paused during each call), or elsewhere, for example behind a closed VLM/agent API (`remote`, simulation runs ahead while waiting for the answer; the result is unchanged, wall time shorter); see [Episode loop and clock](#episode-loop-and-clock) |
| `--preview-period` | 2.0 | save a preview of what the policy sees every this many simulated seconds; 0 disables it |
| `--depth-calibration` | off | additionally send the top camera's depth and the intrinsics and extrinsics of the three cameras (see [Observation](#observation)); recorded as `policy.depth_calibration` in `provenance.json` |
| `--additional-info` | empty | XPolicyLab's `K=V,...` run notes, written only to `provenance.json` |
| `--output` | required | a new or empty episode directory |

Exit code: 0 when the policy succeeds (SR = 1), otherwise 1. One process runs one episode; several episodes can connect to the same server, and at the start of each the environment side makes the policy `reset`.

Only the scorer can end an episode (timeout, protective stop, task success or failure condition). Any exception raised before that, including an empty action chunk returned by the policy, a malformed action, and any `BaseException` that is not an `Exception` (for example the policy's own infrastructure failure classes or `sys.exit`), ends the episode with an error: `summary.json` has an `error` field naming what was raised and the simulated time, and the exit code is 1; a failing session `end()` also counts as an error. Ctrl-C (`KeyboardInterrupt`) is recorded as `interrupted`. Only episodes ended by the scorer send `trial_end` (with `status`, SR, P, Q) to the server; failed episodes do not. If the server answers `trial_end` with a JSON object, it is written unchanged to `policy_report.json` in the episode directory (see [Episode directory](#episode-directory)).

XPolicyLab's own `eval.sh` and `setup_eval_env_client.sh` call `xpolicylab/scripts/eval_policy.sh`. For graded tasks `--task_name` is written `TASK-L<level>[-v<variant>]` (for example `P3-L1`, `S4-L2-v1`); single-setting tasks are written `TASK[-v<variant>]` (for example `R8`) and omit `--level`. The action type is taken from `action_type=…` in `--additional_info` (where each XPolicyLab policy's `eval.sh` puts it), `joint` if absent; output goes to `$SIM_EXAM_DATA/xpolicylab/<policy>/`, and the interpreter is chosen with the environment variable `PYTHON`. XPolicyLab's two scripts activate the environment side with conda; if your environment side is not a conda environment, run `python -m sim_exam xpolicylab` directly as above.

## Observation

`observation_message` converts one `env.observe()` into XPolicyLab's observation format (v1.0):

| XPolicyLab field | Source |
|---|---|
| `vision/cam_head/color` | top camera RGB |
| `vision/cam_left_wrist/color`, `vision/cam_right_wrist/color` | left and right wrist camera RGB |
| `state/left_arm_joint_state`, `state/right_arm_joint_state` | measured `joint1`–`joint6` (radians) |
| `state/left_ee_joint_state`, `state/right_ee_joint_state` | gripper opening divided by `additional_info/jaw_stroke_m`: 0 is closed, 1 is open (benchmark tasks 0.07 m; R1–R9 0.1 m, the full stroke of 99.6 mm); the action's gripper is converted by the same ratio |
| `state/left_ee_pose`, `state/right_ee_pose` | measured TCP position and `link6` orientation, `[x, y, z, qw, qx, qy, qz]`, in the workstation frame |
| `state/left_tcp_pose`, `state/right_tcp_pose` | the same as `ee_pose`: RoboShadow has only one end-effector pose definition, and `ee` actions command it |
| `instruction` | the task instruction (English) |
| `additional_info/frequency` | `--frequency` |
| `additional_info/task` | `TASK-L<level>`, for example `P3-L1` |
| `additional_info/jaw_stroke_m` | opening (metres) corresponding to normalised gripper 1: 0.07 for benchmark tasks, 0.1 for R1–R9 (`real_replay` tasks) |
| `additional_info/step`, `additional_info/step_limit` | number of actions executed so far (including `wait` steps), and the number the time limit allows: `timeout_s × --frequency`, rounded |
| `additional_info/latency`, `additional_info/fixed_latency_s` | how the clock charges the policy's time (`--latency`: `wall`, `zero`, or `fixed` with its seconds; see [Episode loop and clock](#episode-loop-and-clock)), so the policy can decide how long to think |

Goals come only from the instruction text and the cards printed in the scene (visible to the working cameras); there is no separate goal image in the observation ([evaluation.md](evaluation.md)).

### Depth and camera calibration (`--depth-calibration`)

By default neither the top camera's depth nor any camera matrix is sent: XPolicyLab's format allows them but fixes no units or conventions. With `--depth-calibration` the following is also sent:

| XPolicyLab field | Content |
|---|---|
| `vision/cam_head/depth` | top-camera depth, 720×1280 (or the `--camera-size` size) `float32`, metric distance along the optical axis, 0 meaning no hit; the same as `cameras["top"]["depth"]` of `env.observe()` |
| `vision/<camera>/intrinsic_matrix` | 3×3 intrinsics, pixel centres at `(column + 0.5, row + 0.5)`; scaled with `--camera-size` |
| `vision/<camera>/extrinsics_matrix` | 4×4 camera-to-world (workstation frame) pose, OpenCV optical frame: x right, y down, z forward along the optical axis |
| `additional_info/camera_frame` | `"opencv"`, stating the convention of the two entries above |

- Intrinsics and extrinsics are rig configuration, not scene ground truth: they come from the scene's camera configuration `scene.cameras` (the workstation calibration, the same for all tasks, [robot.md](robot.md#cameras)); `snapshot()`, shape ids and renderer data are not read.
- The top camera is fixed and its extrinsics are the configured `camera_to_world`. A wrist camera's extrinsics are the configured `mount_transform` on `link6`, left-multiplied by the `link6` pose measured in this observation: the TCP position and wrist orientation from proprioception, minus the TCP offset `scene.config["control"]["tcp_offset_m"]` (0.1358 m). So it belongs to the same instant as the picture of this observation.
- Only the top camera has depth; wrist cameras have only intrinsics and extrinsics, so a pixel gives a ray.
- The option is recorded as `policy.depth_calibration` in `provenance.json`. Batch evaluation turns it on with the plan's `--depth-calibration` ([batch-evaluation.md](batch-evaluation.md#plan)).

Images are sent as raw arrays: three 1280×720 views are about 8 MB per observation (R1–R9 at 1920×1080 about 19 MB), depth adds 3.5 MB (about 8 MB for R1–R9). When the server is on another machine, lower the resolution with `--camera-size`.

## Action

The policy returns an action chunk (several action dictionaries) each time; the scheduler decides how many of them to execute and when to fetch again (see the next section). Each action lasts `1 / frequency` simulated seconds. The arm fields depend on `--action-type`:

| `--action-type` | XPolicyLab fields | Meaning |
|---|---|---|
| `joint` | `left_arm_joint_state`, `right_arm_joint_state` | absolute targets of the 6 joints (radians) |
| `ee` | `left_ee_pose`, `right_ee_pose` | absolute end-effector pose targets `[x, y, z, qw, qx, qy, qz]`, defined as `ee_pose` in the observation; quaternions need not be normalised |
| both | `left_ee_joint_state`, `right_ee_joint_state` | gripper targets, 0–1, clipped outside that range |

- Joint targets outside the limits are clipped to the limits; a target that cannot be reached in one step is approached in a straight line at the joint velocity limit and is not rejected ([robot.md](robot.md#controller)).
- An end-effector pose is solved with IK and then executed as joint targets. A pose with no solution is replaced by the farthest solvable point on the straight line leading to it; if all are unsolvable the arm does not move that step, and the reason is recorded in `control` of `trace.jsonl` ([evaluation.md](evaluation.md#action)). From the initial pose a lateral translation with unchanged orientation is almost impossible: poses off the feasible motion make the arm slow down or stop ([robot.md](robot.md#controller)).
- An action that lacks the fields of the selected type, contains non-finite values, or has a zero quaternion ends the episode with an error (`error` in `summary.json`).

### Arm, table and column gates

The real station (its safety gate) solves joint angles for every joint or end-effector action of an XPolicyLab policy and checks them; a command that would make the two arms collide is not sent, and that arm stays at its previous command. The simulation originally had no such layer, and two arms colliding caused a protective stop. Every `xpolicylab` episode now carries the same kind of gate (`core/arm_gate.py`, `PhysicsEnvironment.enable_arm_gate`):

- Each arm's next joint target (after joint limits and acceleration limits for a joint action, after IK for an end-effector action) is placed, together with the other arm's command, on the controller's own kinematic chain (`ArmIK`) with the collision geometry of `link1`–`link8`: the URDF collision meshes plus the scene's `collision_additions` (the wrist camera, bracket and cable on `link6`), one surface sample every 8 mm.
- If the minimum surface distance between the two arms is below `CLEARANCE_M` (0.02 m) and smaller than for the current command, that arm's target is replaced by holding the current command, braking as usual through the acceleration limit; motion away from the other arm is not restricted. The left arm is checked first (against the right arm's current command), then the right arm (against the left arm's target of this step).
- The reason for a held arm is written under `control.arms.<side>.held` in `trace.jsonl`; `actions.npz` records `arm_gate_clearance_m`, and `replay` enables the gate in the same way.
- The real station decides by the distance between link axes, 0.12 m. Judging by axes misses the hand: the gripper housing and wrist camera are thicker than the links, and in practice two arms collided while their axes were still more than 0.12 m apart (for example a left `link5` hitting the right gripper housing at about 0.125 m). So the simulation judges by the actual collision geometry.
- Table: the same gate also checks the hand (the `link6` wrist with gripper housing and wrist camera, and the `link7`/`link8` fingers). The supporting surfaces are the scene's `table` and `mount_plate` (the plate under both arm bases, 8 mm above the table); each one's top height and extent (including the rotation about the vertical axis) are read by `arm_gate.table_top`, and a hand above a plate is judged by that plate's top. With only the table considered, a left wrist at J1 −88° returning near the base presses its wrist on the mounting plate and stops (75–250 N) while still 8 mm above the table. The real station also has a TCP x ≥ −0.05 m working range that keeps the hand off the mounting plate.
  - The hand geometry is all vertices of the collision meshes and `collision_additions` (a convex hull per link, `hand_vertices`), not the sparse 8 mm sample points used for the two-arm test: sparse points miss the lowest corner, and a `link6` that already touches the table appeared 0.3–1.8 mm above it, while this arm is stiff and a command 1 mm into the table gives hundreds of newtons.
  - Two configurations are judged: this step's target, and the position where the arm would stop if it held from that target immediately, braking at the acceleration limit (5 rad/s²; every joint keeps this step's increment and decelerates by `JOINT_ACCEL_LIMIT·dt²` per step). If either puts the hand's lowest point within the table extent below the table top plus `TABLE_CLEARANCE_M` (0) and lower than the current command, the current command is held; lifting the hand is not restricted. When already below the table surface only targets that are not lower are allowed, with none of the 0.1 mm tolerance of the two-arm test, which would otherwise let the hand sink 0.1 mm per step.
  - The reason is written as `the hand would reach … mm from the table top`; `actions.npz` records `table_gate_clearance_m`, replay enables it as well, and old episodes without that entry are replayed without it.
- Column: the top camera's column (`column`) and its camera housing and bracket (`top_camera_housing`, `top_camera_bracket`) are placed as the scene's collision boxes (`arm_gate.station_obstacles`). If the target or braking configuration brings any link of either arm (surface samples of `link1`–`link8`) within `CLEARANCE_M` (0.02 m) of them and closer than now, the current command is held in the same way. The real station has a comparable keep-out zone around the column (`pole_clearance_m` 0.075 m, by link axes).
- Mounting plate side edges: besides the convex-hull vertices, the hand's test points include the 8 mm surface samples, and the supporting surface's extent is widened by one sample spacing. With vertices only, an edge of the convex hull can cut sideways into the 8 mm tall side of the mounting plate with no vertex above the plate.
- Only `xpolicylab` episodes enable it: the zero-action baseline, teleop replay and your own policies run through `run` do not.
- The PyRUA-Lean planner makes the same check before sending (`ArmGate` in `src/pyrualean/hosts/sim_exam_tools.py`, with geometry that `scripts/export_sim_exam_arms.py` exports from this repository into `src/pyrualean/hosts/data/sim_exam_arms.npz`): a waypoint that would bring the two arm surfaces within 0.02 m and closer than now is not sent, the tool reports it as blocked, and the model can take another route; the simulation layer is a backstop for every policy. The planner also has its own table check (waypoints with fingertips lower than 4 mm above the table are not sent).

## Episode loop and clock

Simulation is much slower than real time, so the simulation must not run on the wall clock, and the policy must not gain time while the simulator computes. The environment side runs the episode loop itself (`sim_exam/episodes/scheduler.py`) with a single time axis, simulated time, and every policy call is placed on it with its measured duration:

1. A call issued at a control-period boundary t (an integer multiple of `1 / frequency`) starts at `s = max(t, m)`, where m is the moment the previous policy call ended: the policy does one thing at a time. The simulation is paused during the call, so the measured wall time L does not depend on the simulation; afterwards the policy is busy until `m = s + L`.
2. The action chunk obtained is available from `s + L` and starts executing at the first boundary after that. Until then the robot executes the actions it still has; once they run out it repeats the last command (a `wait` step: joint or pose target unchanged, the world keeps moving).
3. The observation a call carries is the one of the boundary at which it was issued and is not refreshed.
4. The first action fetch of every episode (and the observation before it) is not timed; its time goes into loading and compiling, not inference.

Example: at 10 Hz the policy fetches an action at 0.4 s and takes 0.4 s of wall time. The new chunk is only available at 0.8 s: the previous chunk is used up, the robot waits from 0.4 s to 0.8 s, the new chunk starts executing at 0.8 s, and the next fetch is at the earliest at 0.8 s.

| Setting | Meaning |
|---|---|
| `--latency wall` | a call occupies its measured wall time (use this for evaluation) |
| `--latency zero` | not timed: the simulation waits for the policy, a control without latency |
| `--latency 0.3` | every action fetch occupies a fixed 0.3 s, observations are not timed; the result is independent of hardware, for ablations and cross-hardware comparison |
| `--latency tokens:50,2` | timed by the amount the model actually generates: 2 s per model call plus output tokens (including reasoning tokens) at 50 per second, observations not timed. After each fetch the session reports the `usage` of that fetch (see [Session](#session)); the result does not depend on hardware or on how fast the API happened to be, only on how much the model generated |
| `--replan-after K` | fetch the next chunk after K actions of the current one; the next chunk is computed while the robot keeps executing; without it the chunk is used up first and the robot waits for the policy |
| `--align start` / `time` | whether a new chunk starts from its first action or skips actions whose planned time has passed (counted from the boundary at which the request was issued, the i-th action planned at step i). If omitted: `start` when synchronous (no `--replan-after`), otherwise `time` |
| `--inference remote` | the policy computes elsewhere (an API, another machine): while waiting for the answer the simulation runs ahead on the actions already determined, see [Remote inference](#remote-inference); default `local` |

- An observation is sent after each action the policy chose (not after a `wait` step), provided the policy is idle at that moment; before a fetch the current boundary's observation is always sent first. Observations skipped while the policy is busy are not sent later, so when an observation itself takes longer than one control period the policy only sees one every other period. The cameras still capture on every step: a state the policy did not receive is also photographed before the next action (written to `observed/`, not timed), because the working cameras have a temporal accumulation (DLSS) history, and capturing only at observation times would make what the policy sees depend on its latency; with this the wall-clock picture matches the paused-clock picture.
- A new chunk replaces the remaining actions of the old one; actions that were not executed are recorded as `unexecuted` in `inferences.jsonl`.
- With `local` everything runs in one thread: the policy cannot compute while the simulation steps, so its time can be measured. The environment side does not run the policy's own `eval_one_episode`; its session makes the same calls.
- Wall time depends on the GPU and the load on the same card. In batch evaluation, plans with `latency=wall`, `inference=local` run only one episode per GPU; plans with `inference=remote` can run several episodes per GPU because inference is not on that GPU ([batch-evaluation.md](batch-evaluation.md#worker)). `clock.gpu` in `summary.json` records the environment side's GPU model. When the server is on another machine, the network round trip is part of L.

### Remote inference

When inference is elsewhere, whether the simulation runs or not does not change L, so it need not stand still while waiting for the answer. After a fetch request is sent, `request_chunk()` waits for the answer in a separate thread while the main thread advances the simulation with the actions already determined: the remaining actions of the current chunk, and `wait` steps repeating the last command once they run out. L is at least the wall time e already used by this call, so the new chunk is available at the earliest at `s + e` (with `--latency 0.3` that is `s + 0.3`; for the untimed first fetch it is s). The simulation executes only the boundaries before that moment: on those boundaries, whatever L finally is, the new chunk cannot have arrived, the policy is not idle, and the robot does exactly what it would without overlap. At the first boundary where the answer could change things the simulation waits for it, then computes `ready_s = s + L` and `ready_step` as usual, fills the steps in between and switches to the new chunk. The simulation never runs past the moment the answer becomes available, so there is no rollback: executed actions, sent observations, the step at which the chunk is switched and every line of `inferences.jsonl` are step-for-step identical to `local`; only the wall time of the episode is shorter.

- Observations are still sent and timed with the simulation paused; the observation message is built before timing starts, so fetching the observation, rendering and format conversion are not counted as policy time.
- While a policy call is being measured (`local` and `remote` alike) automatic garbage collection is off and Python's thread switch interval is reduced to 0.5 ms; both are restored after the call. Late in an episode the trace is large, and a full garbage collection can hold the GIL for tens to hundreds of milliseconds; with overlap it runs in the main thread, and a request whose answer arrives just then waits for it to finish before it can read the table, so extra time would be recorded and change the step at which the chunk is switched. Before this rule extra time of 49 ms was measured for a single request in one episode, and 36–363 ms with two episodes on one GPU, with the new chunk starting 1–9 steps late; with it the extra time is at most 5 ms and the number of waiting steps equals `local` ([batch-evaluation.md](batch-evaluation.md#timing-and-size)).
- Only one thread uses the session at a time (XPolicyLab's client is not thread-safe): while waiting, the main thread neither sends observations nor calls the session. `request_chunk()` is called in another thread, so a session you write must not rely on the main thread, for example by using `signal` for timeouts.
- If the scorer ends the episode while waiting, that answer is not executed but the call is still awaited and recorded in `inferences.jsonl` as without overlap (`delivered_step` is `null`); no background thread is left. An exception raised in the call becomes the episode's `error` as usual; the only difference is the simulated time in the message, the moment the main thread received the exception, which may be later than when the request was issued. If the simulation itself fails first, the simulation's error is reported, after the call finishes.
- Each fetch saves at most the smaller of L and "the wall time the overlapped steps would need": when the simulation is slower than real time the waiting steps nearly all complete during the answer; when it is faster than real time it catches up to `s + e` and then waits. `clock.overlapped_steps` in `summary.json` is the number of steps executed during calls; measurements are in [batch-evaluation.md](batch-evaluation.md#timing-and-size).
- Do not use `remote` for a local model: it uses the same GPU (or the same CPUs) as the simulation, L grows and the result changes. The local overhead on the session side (serialisation, a proxy process that forwards requests on the same node) is still counted in L, and competes with the main thread's simulation for CPU and the Python GIL.

**Notes on evaluating remote APIs:**

- API latency varies with network, server load and time of day, so L differs between two evaluations of the same policy and results may differ too. When you need reproducibility, or comparison across times or policies, also run with `--latency <seconds>` as a control (for example the median measured L, `clock.latency_s.median` in `summary.json`): with a fixed latency the result does not depend on how fast the API was.
- To remove wall-clock variation, time by the model's nominal speed: `--latency tokens:RATE,OVERHEAD`. Each fetch is charged `OVERHEAD × number of model calls + output tokens ÷ RATE` seconds, output tokens including reasoning tokens (APIs bill reasoning as output too). There is no "at least the wall time already used" lower bound, so under `remote` the simulation also waits for every answer and `overlapped_steps` is 0; wall time does not enter the result, so the plan does not limit the number of episodes per GPU. If the session does not report `usage`, the episode ends with an error.
- When a session retries after a 429 (rate limit) or a timeout, the back-off and re-send happen inside this one `request_chunk()` and are counted in L, and the robot waits meanwhile as usual; do not retry outside the session. When the session knows the retry count it writes it to its `retries` attribute (see [Session](#session)), recorded as `retries` in `inferences.jsonl`; the standard session cannot see reconnects inside XPolicyLab's client and records `null`.
- For a slow API raise the batch evaluation's `--wall-per-sim` ([batch-evaluation.md](batch-evaluation.md#wall-clock-limit-retries-and-errors)). Waiting for answers alone takes an episode about `time limit × frequency ÷ actions used per chunk × L` seconds of wall time; overlap only turns "that plus the simulation itself" into roughly the larger of the two. For example a 60 s limit, 25 Hz, one action used per call and L = 5 s gives 7500 s, above the default cap of 1800 + 80 × 60 = 6600 s.

### Session

The scheduler talks to the server only through four session methods: `begin()`, `send_obs(obs)`, `request_chunk()` (returns the action chunk) and `end()`. The session comes from the policy's `deploy.py`:

- If `deploy.py` defines `open_session(model_client, run_id)`, the object it returns is used. `run_id` identifies the episode (the absolute path of the episode directory), for policies that keep per-episode state on the server. `--latency tokens:…` requires the session to write the usage of each `request_chunk()` to the attribute `usage`: `{"model_calls": number of model calls, "output_tokens": number of output tokens (including reasoning)}`; the scheduler times by it and records it in `inferences.jsonl`. When the session itself retries a request (for example the API returns 429) it can write the number of retries of this `request_chunk()` to the attribute `retries` (a non-negative integer or `None`), which the scheduler reads after the call returns and records in `inferences.jsonl`; any other type of value ends the episode with an error.
- Otherwise, the loop that `eval_batch` in `deploy.yml` selects (`eval_one_episode` or `eval_one_episode_batch`), with docstrings removed, must have the same code as the function of the same name in `policy/demo_policy/deploy.py` of the same checkout (compared by syntax tree; comments and formatting do not count). Then the standard session is used: `reset` at the start, observations through `update_obs` (batch form `update_obs_batch`, one environment), actions through `get_action` (`get_action_batch`), the same calls as XPolicyLab's reference loop makes; with `--latency zero` the call sequence is identical to the reference loop's, call for call.
- If neither holds, the command refuses to run before writing anything. In the pinned commit, 43 policies have a loop identical to the reference loop, including ACT, Pi_05, X_VLA, Xiaomi_Robotics_1 and InternW0_delta; policies with a custom loop such as OpenDM or VPP2 need an `open_session` added in the fork.

## Episode directory

The same as `run` ([architecture.md](architecture.md#directory-contents)), with these differences:

- There is no `program.json`, `events` in `summary.json` is empty, and after success the arms are not returned to a neutral pose.
- `sample_rate_hz` in `trajectory.json` equals `--frequency`, and `render --video` produces video at that frame rate.
- `action_mode` in `actions.npz` is `joint` or `tcp` (`ee` actions are stored as 14-D `tcp` mode: position, Euler angles and opening per arm), and `policy_hz` is `--frequency`. `replay` re-executes `delta_tcp` action streams only and explicitly refuses such episodes for now.
- `summary.json` gains `action_mode`, `action_hz`, `wait_steps` and `clock`: the clock settings (`latency`, `fixed_latency_s`, `replan_after`, `align`, `inference`, `token_rate`, `call_overhead_s`), the number of action fetches `inferences`, the duration of the first one `first_latency_s`, the durations of the others `latency_s` and observation duration `obs_latency_s` (each with `median`, `p90`, `max`, in wall seconds), the total charged as simulated time `charged_s`, `wait_steps` and `wait_s`, the number of boundaries at which the policy was still busy `busy_boundaries`, the steps executed during fetch calls `overlapped_steps` (0 for `local`), the number of unexecuted actions `unexecuted_actions` and `gpu`.
- Each action in `trace.jsonl` gains `source` (`policy` or `wait`) and `chunk` (`[fetch index, index within chunk]`, `null` for `wait` steps).
- `inferences.jsonl`: one line per action fetch, written when its chunk is replaced or the episode ends: the step `step` and simulated time `t` at issue, the duration of the preceding observation `obs_latency_s`, the fetch duration `latency_s`, the retry count `retries` reported by the session (`null` if not reported), `model_calls` and `output_tokens` reported by the session (`null` if no `usage` is reported), `start_s`, `charged_s` and `ready_s` on the time axis, `ready_step` and `delivered_step`, the step at which execution actually began (`null` when the chunk was not used before the episode ended), and how many of the chunk's `actions` were `skipped`, `executed` and `unexecuted`.
- When the server answers `trial_end` with a JSON object, `policy_report.json` is written: the policy's own record of the episode, for example the code commit, runtime, model and token usage that PyRUA-Lean reports. It is not a result; scoring uses `summary.json` only. The batch evaluation report aggregates the numbers under `usage` and the text under `agent` ([batch-evaluation.md](batch-evaluation.md#status-and-means)).
- While running, `progress.json`, `progress.jsonl`, `preview/` and `observed/` are also written so that people can look at an episode during and after it ([architecture.md](architecture.md#progress-and-preview-files)). The preview is a downscaled mosaic of the three camera views the policy received, one per `--preview-period` simulated seconds; `observed/` holds the full-resolution videos of the policy's three cameras, one frame per action, played in real time: the frame the policy received is the picture it saw, and for `wait` steps (the policy waiting) the state the policy did not receive is photographed too and marked `"observed": false` in `index.jsonl`; it is not sent to the policy and not counted in its time. The cameras have a temporal accumulation (DLSS) history, so capturing on every step affects what the policy receives afterwards: in wall-clock evaluation the cameras capture on every step, as with the paused clock ([architecture.md](architecture.md#progress-and-preview-files)). These files are previews, not results.

All of these files are written by `PolicyEpisode`, so the episode directory of the zero-action baseline `hold` is the same, except that `action_mode` is fixed to `joint`, there is no `preview/`, `observed/` or `inferences.jsonl`, `clock` is `null` and `wait_steps` is 0.

## PyRUA-Lean

[PyRUA-Lean](https://arxiv.org/abs/2610.01939) lets a language model write Python while the episode runs: it has one tool, `python(code)`, which in a sandbox calls motion, gripper and perception primitives on a robot object `robo`, plus `finish` to end the episode. It plugs in as the XPolicyLab policy `PyRUA_Lean`: the environment side is the usual `python -m sim_exam xpolicylab`, the server starts the agent when the first observation of an episode arrives, and the primitives turn every motion into a series of end-effector pose actions that the server hands to RoboShadow for execution. RoboShadow has no special code for it and uses only the generic interfaces above: `--depth-calibration`, `additional_info` in the observation, `open_session` and `policy_report.json`.

### Where the code is

- `xpolicylab/PyRUA-Lean` is a submodule pinned to one commit of a fork of `DAGroup-PKU/PyRUA-Lean` (URL in `.gitmodules`). Changes are committed to a `sim-exam/<topic>` branch of the fork and pushed, and the pointer only ever points to a pushed commit, as for XPolicyLab (see [Changing the pinned commit](#changing-the-pinned-commit)).
- The robot `sim_exam` is in `src/pyrualean/sim_exam.py`: its docstring is the API reference the model reads. The primitives are in `src/pyrualean/hosts/sim_exam_tools.py` (motion, gripper, homing) and `sim_exam_sight.py` (depth back-projection, measuring objects by mask); the host is `hosts/xpolicylab_sim_exam.py`; the operating knowledge the model reads is `src/pyrualean/knowledge/sim_exam-novla.md` (no task-specific procedures). PyRUA-Lean's `docs/robots/sim-exam.md` lists all primitives.
- The adapter `integrations/xpolicylab/PyRUA_Lean/` selects the bench by `bench_name`: `sim-exam` uses the robot `sim_exam` and `action_type=ee`. XPolicyLab's `policy/PyRUA_Lean` is a link to it.

### What it reads and how it moves

- The observation must carry depth and calibration (`--depth-calibration`), otherwise the server rejects the episode at its start. The primitives compute only from the observation and the public rig constants in [robot.md](robot.md) (table, the two arm bases, arm reach, gripper stroke); they do not read the scene, goals or ground truth.
- The action type is `ee`: each action is the absolute TCP pose of both arms plus a normalised gripper target, and the IK is solved by RoboShadow's controller. `move_to` sends poses along a straight line step by step, default 0.08 m/s. A target outside the table boundary, farther than 0.68 m from the shoulder, above z = 0.55, with a fingertip lower than 4 mm above the table, or a single move longer than 0.35 m is rejected outright without executing any action. When the arm stops following the line (blocked, out of reach) it stops and resets the command to the measured pose so that it does not keep pushing against the obstacle: the arm body stops at once above 50 N, and the hand pressing above 50 N for 1 s also stops the episode ([evaluation.md](evaluation.md#protective-stop-and-contact-incidents)). The knowledge text follows this rule and says that a brief hand press is only counted. The other arm holds its last command rather than the measured pose (otherwise it would sink every step by its tracking error).
- Perception: `locate` segments by text in the top camera with SAM3 and projects the mask into world coordinates through depth, giving centre, top surface, footprint size and orientation; `back_project` reads depth for the top camera and, for a wrist camera, intersects the pixel ray with a plane at a given height.
- The session is `open_session` in `deploy.py`: one action fetch is all the time before the agent gives its next action; the server answers `wait` every `poll_s` seconds and the session asks again, so however long the model thinks falls into the same request and is timed by `--latency`. After the agent calls `finish`, every fetch returns one second of the last command, both arms held still, until the scorer ends the episode by success or timeout; the scorer's result reaches the server in RoboShadow's own `trial_end`.
- The clock decides whether the model's thinking counts as simulated time. `zero`: the simulation waits for the model, like the earlier paused clock. `wall`: the wall time from one action to the next (model thinking, tool calls, image analysis) is charged as simulated time, with both arms holding the last command meanwhile; only the wait before the first action is free. A fixed value such as `0.3`: every action takes 0.3 s more, and the primitives send one action per step, so motion is proportionally slower. The task card states the current clock, and the agent sees the remaining time from `step` and `step_limit` in the observation; `task` is a task–level such as `P3-L1`, and single-setting tasks (R1–R9) have only the task name `R1`.
- The agent framework's formal evaluation uses `--latency wall --inference remote`: the model's thinking time counts against the task time limit just as VLA inference time does; the model computes behind an API, and while waiting for the answer the simulation runs ahead on the actions already determined (the `wait` steps with both arms holding), with results step-for-step identical to `local` and only wall time saved (see [Remote inference](#remote-inference)). `zero` and fixed values are only for ablations (for example, how far it gets without thinking time). In `summary.json` under `wall`, `clock.charged_s` is the total thinking time charged as simulated time, `wait_s` is the time the robot stood still because of it, `clock.latency_s` is each fetch's wall time and `clock.overlapped_steps` is the number of steps already executed while waiting for the answer. The task time limits are not relaxed for agents; for slow-thinking models they are tight for some tasks.
- Timing by amount of generation (`--latency tokens:50,2`): only the `openai` and `pi` runtimes report the usage of every model response one by one (PyRUA-Lean's `pyrualean.meter`, which the session reads as differences through `get_usage`); the `codex` runtime reports only at the end of the episode and cannot use this clock (the episode ends with an error). The task card states "2 s per model response, output at 50 tok/s". Add the server overrides for the runtime and model (for example `runtime=openai model=<model>` and an `openai_options` dictionary with `max_tokens`, `nudges` and `extra_body`), and point the environment variables `OPENAI_BASE_URL` and `OPENAI_API_KEY` at the API endpoint. The agent loops of the `openai` and `codex` runtimes differ, so their results are not directly comparable.
- `remote` assumes that L is not affected by the simulation. Most of PyRUA-Lean's L is the API's thinking, but one request also contains SAM3 segmentation and inverse kinematics (segmentation under 1 s each). When SAM3 is loaded inside the policy server process it competes with the simulation for the same GPU, and each server's first segmentation first loads the model (tens of seconds, which under the `wall` clock also counts as simulated time). Batch evaluation can therefore let all slots share one SAM3 service (see [Shared SAM3 service](#shared-sam3-service)): the server processes no longer use the GPU and segmentation queues on a dedicated card at a fraction of a second each, negligible against the variation of the API. The session uses the client only in the thread the scheduler gives it and does not depend on the main thread, and when the scorer ends an episode during thinking it waits for the request to return; both satisfy what remote inference requires of a session. The session reports no retries (`retries` is `null`), and reconnecting is handled by XPolicyLab's client.

### Environment, SAM3 and model

```bash
xpolicylab/scripts/build_policy_env.sh PyRUA_Lean
```

- The list is `xpolicylab/envs/PyRUA_Lean.txt`: `torch 2.7.1` (SAM3 needs 2.7 or later), `torchvision 0.22.1`, NumPy 1.x, the XPolicyLab server dependencies, the packages PyRUA-Lean's runtime imports, and SAM3. PyRUA-Lean itself is not installed into the environment: `serve_policy.sh` adds the submodule's `src/` to `PYTHONPATH` (`PYRUALEAN_ROOT` can point to another checkout), so the environment follows the submodule's commit.
- SAM3's sources (`RLinf/sam3`, the version PyRUA-Lean measures masks with) and weights are obtained separately and kept in a directory of your choice; the server (or the SAM3 service below) finds the weights through `SAM3_CHECKPOINT_PATH`. Loaded in a process it takes about 6.4 GiB of GPU memory (including the CUDA context).
- The model that writes code is chosen by the runtime, with the server overrides `runtime=…` and `model=…`: `codex` calls `codex exec` with the account's own `~/.codex` configuration (`codex_home=…` can point to a clean directory, `reasoning_effort=…` defaults to `xhigh`); `openai` requests `OPENAI_BASE_URL` directly (key in `OPENAI_API_KEY`); `claude` goes through the Claude Agent SDK.
- The server answers `trial_end` with the record of the episode: PyRUA-Lean's commit, runtime, model, robot, the token counts under `usage` (and cost when the runtime reports prices) and the record directory. The environment side writes it as `policy_report.json`. Each episode's programs, tool calls and full conversation are written under `PYRUALEAN_RESULT_DIR` (default `<data dir>/pyrualean`).

### One episode

```bash
export SAM3_CHECKPOINT_PATH=/path/to/sam3.pt
xpolicylab/scripts/serve_policy.sh PyRUA_Lean 19000 runtime=codex model=<model> codex_bin=$CODEX &
python -m sim_exam xpolicylab P3 --level 1 --seed 1000 --policy-name PyRUA_Lean --action-type ee --depth-calibration --inference remote --camera-size 640x360 --port 19000 --device cuda:0 --output data/runs/p3-l1-pyrua
```

- Both processes are on the same GPU: the server holds SAM3, the environment side holds physics and rendering. `serve_policy.sh` fixes `robot=sim_exam`, `action_type=ee` and `wrap_up_s=600` for `PyRUA_Lean` (after the episode ends, `trial_end` waits at most 600 s for the agent to wrap up, below the 900 s request timeout in `deploy.yml`; a model often needs a minute or two to wrap up).
- The command line's default clock is `--latency wall --inference local`; formal evaluation adds `--inference remote` (same result, shorter wall time), and ablations add `--latency zero`, with the simulation paused while the model thinks. Wall time is mostly the model's thinking: an episode often takes minutes to tens of minutes.
- The `codex` runtime may need to call the musl executable in the vendor directory directly (`codex_bin=…/vendor/x86_64-unknown-linux-musl/bin/codex`) if the `codex` wrapper script cannot create its working directory in a restricted environment.

### Batch evaluation

Use the `xpolicylab` kind with `--depth-calibration`, the clock `--latency wall --inference remote` (formal evaluation), and the command that starts the server:

```bash
python -m scripts.eval.plan evals/pyrua \
  --policy-kind xpolicylab --policy-id 'PyRUA-Lean@<model>' --policy-name PyRUA_Lean \
  --action-type ee --depth-calibration --latency wall --inference remote --camera-size 640x360 --tasks P1,P3 --levels 1 --seeds 3 \
  --xpolicylab /path/to/xpolicylab/XPolicyLab --client-pythonpath /path/to/client-site-packages \
  --server-command "POLICY_ENV=/path/to/envs/PyRUA_Lean SAM3_CHECKPOINT_PATH=$SAM3 PYRUALEAN_ROOT=/path/to/PyRUA-Lean PYRUALEAN_RESULT_DIR={eval}/pyrualean SIM_EXAM_XPOLICYLAB={xpolicylab} {code}/xpolicylab/scripts/serve_policy.sh PyRUA_Lean {port} runtime=codex model=<model> codex_bin=$CODEX"
```

`$CODEX` is the executable mentioned above; `budget_s=…` and `max_turns=…` tighten each episode's wall-clock and decision budget (default 5400 s and 100 turns). An episode's wall-clock cap (the plan's `--wall-base` plus `--wall-per-sim` times the time limit) must hold `budget_s` and the simulation itself.

- The report aggregates the tokens and cost of every episode's `policy_report.json` under "All levels" and lists the commit, runtime and model that each episode reported ([batch-evaluation.md](batch-evaluation.md#status-and-means)).
- There is one policy server per slot (a server keeps the state of one episode). SAM3 does not belong in the server: by default every server loads its own copy, about 6.4 GiB of GPU memory, so a 24 GiB card fits only two slots; with the shared SAM3 service below the servers use no GPU and the number of slots per card is set by the simulation. `--server-command` cannot be changed once written into `eval.json`, so to use the shared service put `PYRUALEAN_SAM3_SERVICE=…` into the command when planning.
- When the plan is written inside a container image the current image is recorded (`runtime.sif`); workers run episodes with it and also pass it to the server, and PyRUA-Lean writes it into `agent.image` of `policy_report.json`.

### Shared SAM3 service

By default every slot's policy server loads its own SAM3: about 6.4 GiB of GPU memory, a first segmentation that first loads the model (tens of seconds, also counted as simulated time under the `wall` clock), and therefore at most two slots on a 24 GiB card. SAM3 calls (the tools `locate` and `segment`) do not advance the simulation and are rare (on the order of ten per episode), so a SAM3 service can instead occupy a GPU of its own and be shared by all slots over the network:

```bash
export SAM3_CHECKPOINT_PATH=/path/to/sam3.pt
xpolicylab/scripts/submit_sam3.sh evals/pyrua/sam3 --replicas 2    # one Slurm job and one GPU per replica
# in the plan's --server-command: drop SAM3_CHECKPOINT_PATH and add
#   PYRUALEAN_SAM3_SERVICE={eval}/sam3
python3 -m scripts.eval.submit evals/pyrua --workers 16 --slots 6
```

- **Starting.** `submit_sam3.sh DIR` submits one job per replica (`sbatch`; partition, time, CPUs and memory are options of the script); in the job `serve_sam3.sh` runs PyRUA-Lean's `pyrualean.hosts.sam3_service`. Only after the service has loaded and warmed up (about a minute and a half) does it write one `host:port` line to `DIR/<job id>.addr`, and it removes the file when it ends; output is in `DIR/slurm/`. A replica listens only on the address of the network interface it is told to use, and exits with an error if the interface does not exist rather than falling back (use `--host 127.0.0.1` for local trials). A replica lives as long as the partition's time limit: for a longer evaluation submit another in time and the clients will find it in the directory.
- **Selection.** The environment variable `PYRUALEAN_SAM3_SERVICE` is a comma-separated list of `host:port` entries or paths (a file with one `host:port` per line, or a directory of `*.addr` files; a missing directory is treated as no replicas). If unset, behaviour is as before: SAM3 is loaded in the process. When it is set, `serve_policy.sh` no longer requires `SAM3_CHECKPOINT_PATH`.
- **Protocol.** Length-prefixed frames with a JSON header and a payload on a long-lived connection; images are RGB bytes deflated (lossless, which lets the server cache features per image), masks are packed bits; no pickle. The server is `LocalSam3` (the same inference: bfloat16 autocast, keep all candidates, return the highest-scoring instance), one thread executing in arrival order, caching the features of the last 16 images (interleaved episodes defeat an in-process cache of one image). `python -m pyrualean.hosts.sam3_remote DIR` prints each replica's status (request counts, quantiles of queueing and compute time, cache hits).
- **Client.** `RemoteSam3.segment` has the same arguments and return values as `LocalSam3.segment`, and raises the same `ValueError` for bad arguments. The same image always goes to the replica ranked first by the image's hash (several prompts on one image share the cache; different images spread over replicas). On a dropped connection, a refusal, or no answer within `PYRUALEAN_SAM3_TIMEOUT_S` (default 60 s) it moves to the next replica, and the failed replica goes last for 5 s. If all are unreachable it backs off and retries (at most every 5 s, re-reading the directory) until `PYRUALEAN_SAM3_RETRY_S` (default 300 s), then raises `Sam3Unavailable`; it **never** treats an unasked image as "not found". At the start of an episode (before the first action, not counted as simulated time) it first waits for one replica to answer, at most `PYRUALEAN_SAM3_WAIT_S` (default 900 s); if the service is not up yet (the workers were submitted first) the episode waits here. If that times out, PyRUA-Lean's episode record `result.json` has `status` `boot_error` with error type `Sam3Unavailable` naming the paths searched, and in the evaluation that episode is an `error` (retried, not entering means; see [batch-evaluation.md](batch-evaluation.md#status-and-means)).
- **Mask equivalence.** Through the service and loaded in-process give bit-identical masks, scores and boxes, and server-cache hits and misses and repeated in-process calls are bit-identical as well. Measured on a 24 GB consumer GPU, a single call takes about 0.15 s (about 0.13 s of model computation, the rest compression and transfer), one replica sustains roughly 7 new images per second, and real traffic uses only a few percent of one replica's capacity, so two replicas are for redundancy rather than capacity. A replica holds about 6.5 GiB of GPU memory, 12 GiB with a full 16-image cache.
