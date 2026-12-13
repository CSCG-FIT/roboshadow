# Evaluation: capabilities, difficulty, interface and scoring

This document explains what the benchmark measures and how: the capability dimensions and the three difficulty levels, the policy's observations and actions, the scoring formula, the anti-shortcut constraints, seeds and splits, time modes and time limits, and the protective stop.

Related documents:

- Robot arms, cameras, controller and collision model: [robot.md](robot.md)
- Scene data model, physics, scoring flow and the episode directory: [architecture.md](architecture.md)
- The `task.yaml` format and the three hashes: [task-config.md](task-config.md)
- Levels, goals, checkpoints and quality metrics of each task: the task READMEs (index in [tasks.md](tasks.md))
- Writing your own policy: [writing-policies.md](writing-policies.md)
- Evaluating a policy on the whole task–level–seed table, and the zero-action baseline: [batch-evaluation.md](batch-evaluation.md)

## What the tasks are meant to answer

The benchmark targets general robot manipulation policies; its main subjects are agents built around a vision-language model that read images and output actions, and VLAs are supported as well. The registry holds 18 benchmark tasks and one `example` that does not count towards the benchmark, each with three levels L1–L3. Every success condition is decided by a program from the measured simulation state, with no human or model grading.

The design emphasises two kinds of weakness:

- **High precision**: alignment, rotational alignment and small-clearance insertion, from centimetre level down to millimetre level.
- **Dynamic closed loop**: whether the policy can keep up when the environment changes and targets move.

Understanding tasks also carry a real physical execution threshold: understanding without stable execution does not succeed.

| Question | Capability tag | Tasks |
|---|---|---|
| Can the policy read the goal from images, examples or rules and turn it into the correct physical state | `vision`, `semantics`, `reasoning` | `vision`: P1, S1, P2, S2, S3, S4, M1, D4, M2; `semantics`: S3; `reasoning`: S1 |
| Can contact-control precision go from centimetres to millimetres | `precision` | P1, S1, P2, B2, P3, P4, S2, D1, D2, T3 |
| Can the policy keep up when the environment and targets move | `dynamic` | D1, M1, D2, D3, D4, M2, T3 |
| Can the policy operate articulated mechanisms (doors, lids) | `articulation` | T1, S3, T2 |
| At which step do multi-step procedures and bimanual coordination break | `long_horizon`, `bimanual` | `long_horizon`: P1, B2, P3, S2, T1, S4, D3, D4, T2; `bimanual`: B2, P4, T1, D3, T3 |
| Can the policy change viewpoint actively to obtain information | `active_observation` | S4, M1 |
| Spatial reasoning, memory, soft bodies | `spatial`, `memory`, `soft_body` | `spatial`: P4; `memory`: M2; `soft_body`: T2, T3 |

The tags come from `capabilities` in each task's `task.yaml` and are collected in [tasks.md](tasks.md) (they can also be listed with `python -m sim_exam tasks --json`). Which levels run in the dynamic time mode is described under "Time modes and time limits" below.

## The three difficulty levels

Every task must define L1, L2 and L3, which is checked when the registry loads. The three levels progress by a uniform semantics, each step up adding one new capability:

| Level | Meaning | Typical form |
|---|---|---|
| L1 | basic manipulation | the goal is given directly (instruction text or a picture card on the table); tests whether basic actions such as picking and placing, translating, pouring and handing over can be completed stably |
| L2 | visual and spatial understanding | the goal has to be read from a card on the table, an example or observation, or requires rotating, flipping or aligning |
| L3 | reasoning, long horizon or higher precision | rule reasoning, multi-step long horizon, active observation, dynamic feedback, or pushing precision to the millimetre level |

- **No "just more repetitions".** If L2 only repeats the same kind of action as L1 several times, it measures only the compounding of error rates, not a new capability. The design must be able to answer what L2 tests beyond L1.
- **Exception for high-precision tasks.** The B family takes tolerance as its main axis, and tightening from centimetres to millimetres is itself a capability increase.
- **The capabilities of L1 should be a subset of those of L2.** Long-horizon tasks do not use pure prefixes: each level provides only the utensils it needs and adds different steps.

How this shows up in code:

- A level setting is `sim_exam.tasks.Level`: label, position and orientation tolerance, time limit, bonus time (no longer scored), time mode, physics substep, retry limit, quality weight, level parameters and goal mode, written in `task.yaml`. The exact values of each level are in the "levels" table of the task README.
- Tolerances enter scoring directly: the generic predicate `at` and the default quality metric both use the tolerance of the level, so the same placement can score full marks at L1 and only half at L3.
- How the goal is given: every task has only two routes, the instruction text, or a physical item printed in the scene and seen by the work cameras (work card, order card, game record, copybook, menu, order slip, step card and so on). There is no separate reference-image channel, see "Observation" below.
- Goal mode `goal_mode`: most levels use `reference_variants`, with two goal variants for the same scene. S1 L3 is a rule objective (`rule_objective`): there is a single goal and no reference end state (a mate in one is required). All levels of M1, D2, D3 and M2 are scene objectives (`scene_objective`): there is a single goal, and what to do is decided by the scene itself (the defect of an object, the location of a coaster, the exit of a maze, the cup hiding the ball), all of which vary with the seed and have no second goal to choose from.

## Policy observations and actions

### Observation

`PhysicsEnvironment.observe(include_wrench=False, device=None)` returns all the input the policy is supposed to see (`core/observation.py`):

| Key | Contents |
|---|---|
| `cameras["top"]` | `rgb`: 720×1280×3 `uint8` (1080×1920 for R1–R9, with the real lens distortion); `depth`: `float32` of the same size, metric depth along the optical axis, 0 meaning no hit |
| `cameras["left"]`, `cameras["right"]` | `rgb` of the two wrist cameras, same size as above, no depth |
| `instruction` | the task instruction: English, stating the goal, where the goal information is (the instruction itself or which card on the table), the order and constraints, and what counts as done |
| `proprioception` | 14 `float32`, 7 per arm, left arm first: measured TCP position (midpoint of the two fingers, metres), xyz Euler angles of the `link6` orientation (radians), gripper opening (metres) |
| `joint_positions` | 12 `float32`, 6 per arm, left arm first: measured `joint1`–`joint6` (radians) |
| `time_s` | simulation time (seconds) |
| `wrench` | only provided when `include_wrench=True`: 2×6, the external contact resultant force and torque on each arm's fingers, referenced to the TCP, in the world frame |

- The observation contains no goal reference image. A task that needs the policy to read an image prints it on a card in the scene, and the policy looks at it with the work cameras (bringing a wrist camera close when necessary). The goal's `views` are used only to produce the images of the table cards and for offline review ([rendering.md](rendering.md#reference-images)), and are never given to the policy.
- Goal poses, checkpoints and the internal quantities of scoring never appear in the observation. `env.capture_cameras()` returns management data with intrinsics, extrinsics and shape IDs, and `env.snapshot()` returns all ground truth; neither is a policy input.
- Camera rendering and physics both need CUDA: the benchmark tasks all use rigid-family backends (the rigid-body solver) and run only on a GPU.
- `observe()` by default renders the current measured state with the Vulkan PBR cameras; repeated calls for the same physics frame, state and visual content return copies of the image. It does not advance the simulation and does not run automatically; a policy that calls it after every `env.step` obtains images frame by frame.
- Camera mounting positions and intrinsics are in [robot.md](robot.md#cameras).

### Action

There are four action modes, all 14-D with the left arm first, selected by the `action_mode` of `env.step` (`core/control.py`, settings in `core/task-control.json`). The environment allows mixing them; the first three plan a trajectory from the current joint command, and `joint_sample` holds the given servo input directly.

**End-effector delta (`delta_tcp`, default)**: `env.step(action=a)` advances 0.1 s.

- 7 values per arm `[dx, dy, dz, droll, dpitch, dyaw, opening]`, left arm first.
- Displacement: in the world frame, in metres, added to the **commanded** TCP. The commanded TCP is obtained from forward kinematics of the current joint command, not from the measured pose.
- Rotation: `Rotation.from_euler("xyz", [droll, dpitch, dyaw])` left-multiplies the commanded orientation, i.e. a rotation increment in the world frame, in radians.
- `opening`: the absolute target opening of the gripper, checked against the actual joint travel of the robot; 0–0.1 m for the V100 in all tasks.
- The controller interpolates the step into 200 Hz control nodes and solves IK at each. If the IK of an arm fails or a joint speed is exceeded, that arm keeps its previous command for this step while the other arm and simulation time advance as usual; the reason is recorded in `snapshot()["control"]["arms"][side]`.
- An action that is not 14 finite values, or an opening outside the gripper travel, is an error and does not advance the physics.

**Joint target (`joint`)**: `env.step(duration, action=a, action_mode="joint")` advances `duration` seconds. A policy served by XPolicyLab whose action type is `joint` uses this mode ([xpolicylab.md](xpolicylab.md)), and so does the zero-action baseline `hold` to keep the initial command ([batch-evaluation.md](batch-evaluation.md#zero-action-baseline-hold)); it is also the default mode of a `run --policy` module.

- 7 values per arm `[q1, …, q6, opening]`: the absolute targets of the 6 joints (radians) and the gripper target opening, with the same range as in the end-effector delta mode.
- `duration` must be an integer multiple of the controller period (5 ms) and of the physics substep, for example 0.04 s at 25 Hz.
- The joint command moves from the current command to the target along a straight line in joint space. A target outside the joint limits is clipped to the limits; when it cannot be reached in one step, the whole arm shortens the step by the same ratio so that no joint exceeds its speed limit, and approaches further in the next step.
- A target is never rejected: if an absolute target were rejected, every later step would be equally out of reach and the arm would stay stuck. Clipping and rate limiting are recorded in `joint_limited` and `speed_limited` of `snapshot()["control"]["arms"][side]`.
- The gripper and error rules are the same as in the end-effector delta mode.

**End-effector pose (`tcp`)**: `env.step(duration, action=a, action_mode="tcp")` advances `duration` seconds. A policy served by XPolicyLab whose action type is `ee` uses this mode.

- 7 values per arm `[x, y, z, roll, pitch, yaw, opening]`: the absolute TCP position (world frame, metres), the xyz Euler angles of the `link6` orientation (radians) and the gripper target opening, arranged the same as the proprioception `proprioception`.
- The requirement on `duration` is the same as in the joint target mode.
- The controller solves IK once for the target pose from the current joint command, obtaining a joint target, and then approaches it along a straight line in joint space with rate limiting as in the joint target mode, so a distant pose takes several steps. The TCP path between two actions is not guaranteed to be a straight line.
- When the target pose has no solution it is not rejected outright: the farthest solvable point on the straight line from the commanded pose to the target pose is taken, trying 1/2, 1/4, … 1/32 of the whole way in turn; once a solution is found, if this step can still reach it, the fraction is doubled again starting from that solution. When none has a solution, the arm keeps its previous command for this step.
- Diagnostics are recorded in `snapshot()["control"]["arms"][side]`: `accepted` (whether a joint target was found), `target_fraction` (how much of the way to the target pose the joint target covers, 1 meaning the target pose itself, 0 meaning hold), `speed_limited`, the IK residual, and, when there is no solution, `reason`.
- The gripper and error rules are the same as in the end-effector delta mode.

**Per-physics-step servo (`joint_sample`)**: `env.step(duration, action=a, action_mode="joint_sample")` holds one servo input for whole physics steps. The recorded input of the R tasks uses this mode, see [real-replay.md](real-replay.md).

- 7 values per arm `[q1, …, q6, jaw_ref]`: six arm position references (radians, which may contain an explicit velocity feed-forward encoding) and the complete two-finger servo reference in metres.
- `duration` must be a positive integer multiple of the physics step; for example a 1 ms scene can send actions at 1000 Hz.
- The position reference is held for the whole span with `qd_target = 0`; no IK is solved, there is no 200 Hz planning, target interpolation or rate limiting, and the reference is not clipped to the geometric travel. `jaw_ref` may be negative or exceed the geometric travel to express a limited target motor force; physical joint and gripper travel constraints, actuator torque limits and the protective stop remain in force.
- The velocity feed-forward can be encoded transparently as `q_eff = q_ref + (kd / kp) * v_ref`, with the geometric target and the actual source velocity stored separately. This formula is algebraically equivalent only under unsaturated PD; the source's separate actuator limits cannot be regarded as the same as the current merged force limit.
- The action must be fourteen finite values representable by the float32 actuator; the actual-opening range checks of the other three modes keep their original rules. The recorder keeps every action and scores after each action; 1 kHz control can record a 25 Hz measured trajectory independently, and the terminal state may lie outside a sample tick. An action file can be physically replayed in its original mode and at its original frequency.

Proprioception gives the measured TCP while the end-effector delta is added to the commanded TCP, and the two differ by the tracking error of the joint PD: at rest about 0.06 mm with the gains of the shared profile, about 0.6 mm and 5.6 mm for D2 and `example`, which have lower gains, and larger during motion (measured values in [robot.md](robot.md#controller)). The full behaviour of the controller is in [robot.md](robot.md#controller).

### One episode

```python
from sim_exam.core.physics import PhysicsEnvironment
from sim_exam.core.reward import RewardEvaluator
from sim_exam.tasks import generate_scene

scene = generate_scene("P3", level=1, seed=0, split="test")
with PhysicsEnvironment(scene, device="cuda:0") as env:
    evaluator = RewardEvaluator(scene, policy_id="my-policy")
    report = evaluator.observe(env.snapshot())
    while not report["finished"]:
        observation = env.observe()
        action = policy(observation)  # 14 values
        report = evaluator.observe(env.step(action=action))
```

- The scorer reads only the physics snapshot and accepts no externally supplied success flag.
- The simulation pauses between two `step` calls: `env` itself does not count the policy's thinking time, and simulation time advances only with `step`. For `xpolicylab` a scheduler runs this loop and charges the policy's inference time as simulation time, during which the robot holds its last command ([xpolicylab.md](xpolicylab.md#episode-loop-and-clock)); `run --policy` and `hold` do not.
- After a protective stop, a task failure, a success, a decided outcome or a timeout, `report["finished"]` becomes true. The environment itself does not refuse further steps, and the caller has to stop on its own.
- Every episode creates a new physics environment and keeps no state of the previous one; that the policy keeps no context across episodes is guaranteed by the caller.
- `PolicyEpisode` in `sim_exam/episodes/policy_episode.py` wraps this loop into two calls, `observe()` and `act(values)`, handing out neither the scene, the goal nor the measured state, and is responsible for writing the episode directory, the progress and preview files and the video of what the policy saw. `python -m sim_exam run --policy`, `xpolicylab` and `hold` are all built on it ([architecture.md](architecture.md#directory-contents)). A `run --policy` module receives only the observation; the policy of `xpolicylab` lives in a server process and receives only observations ([xpolicylab.md](xpolicylab.md#observation)), and its calls are placed on the simulation timeline by the scheduler in `sim_exam/episodes/scheduler.py`.

## Scoring

`RewardEvaluator` (`core/reward.py`) reads the physics snapshot at 10 Hz or lower and scores:

```text
P      = Σ w_k · c_k                   checkpoint-weighted progress; Σ w_k = 1, c_k is never revoked once achieved
Q      = task quality metric           computed on the latest sample; position-type metrics are scored with a tolerance kernel
Pt     = Σ w_k · c_k · f(t_k)           each checkpoint discounted for lateness at its first-achievement time t_k
Score  = 100 · Pt · ((1 − qw) + qw · Q)  range 0–100
SR     = 1 if and only if the episode ends in success
```

The lateness factor `time_factor` (`core/reward.py`): within the standard time limit `t_std`, `f = 1`; after that it falls with a cosine smoothing, `f = 0.6 + 0.4 · (1 + cos(π·x))/2` with `x = (t − t_std)/(t_limit − t_std)`, reaching 0.6 at the time limit `t_limit` (`timeout_s`) (`LATE_SHARE` = 0.2, `LATE_FLOOR` = 0.6). The curve is flat at both ends and steep in the middle: barely anything is deducted just after the standard limit, and the midpoint of the last 20% is 0.8. Each checkpoint is discounted separately at its own first-achievement time, so the lateness deduction is at most 40% of the undiscounted score.

The tolerance kernel `tolerance_kernel` (k = 1): for error e ≤ τ, `s = 1`; for τ < e < 2τ, `s = 1 − (e − τ)/τ`; for e ≥ 2τ, `s = 0`.

| Constant | Value |
|---|---|
| sampling period `SAMPLE_PERIOD_S` | 0.1 s; a snapshot less than 0.1 s after the previous sample is ignored, and time must be monotonic |
| quality weight `qw` | default 0.5; 0.8 for S2 and D1 |
| retry limit `max_retry` | default 4, currently 4 at all levels |

- **Standard time limit**: the first 80% of the time limit, i.e. the time limit minus 20% of the robot's time budget (`TaskDefinition.time_budget`, which defaults to the whole time limit). A level whose time limit is rewritten per scene counts only the budget left to the robot: for M2 it is `timeout_after_shuffle_s` after the cup shuffle ends, and for M1 L3 it is `final_placement_budget_s` after the last item leaves the inspection zone. D3 has no lateness discount: its Q (`maze_time`) already decays with time against the deadline in the instruction.
- **Terminal checkpoints** (`terminal_only`) are likewise discounted at their own achievement time: once the other checkpoints are settled it is evaluated at every sample, and the achievement time is the moment the action completes (for example the mate of S1 L3, or closing the door in T2); only when the other checkpoints are still not settled at the time limit is it judged at the time limit, with a factor of 0.6.
- The `penalty` of the report is the score lost to lateness (the undiscounted score minus Score), and `standard_s` is the standard time limit of this episode (`null` for D3). Contacts, drops and retries are only counted and carry no deduction; `bonus_s` is still written in `task.yaml` but no longer takes part in scoring.

### Success and termination

After each sample, whether the episode ends is decided in the following order (`termination_reason`):

1. `protective_stop`: a protective stop occurred.
2. A failure condition of the task (`failure_conditions`) holds, for example the maze disc dropping in D3 (`maze_dropped`), or food spilling from any bowl in D4 (`food_spilled`).
3. `success`: all checkpoints are achieved, the goal's `success_conditions` still hold on this sample, and `Q ≥ quality.pass`. `pass` defaults to 1.0, i.e. the quality must be full; it is 0.5 for P4 and 0 for S1, D1, T1 and T2 L3.
4. `outcome_decided`: the result is decided: every checkpoint is achieved or can never be achieved (it or its prerequisite has failed), the task declares that Q can no longer rise (see below), and success is no longer possible (a checkpoint cannot be achieved, or Q is below `pass`).
5. `timeout`: the simulation time reaches the time limit.

Only the third kind of ending gives SR = 1. Whichever way the episode ends, the checkpoints already achieved are kept and P is not reset. A checkpoint records the first time it was achieved in history, while `success_conditions` check the actual state at the moment of success, to avoid judging a result that collapsed or was knocked about on the way as a success; a task that does not set it looks only at checkpoints and Q.

`outcome_decided` only saves time: P and the achievement times of the checkpoints can no longer change and Q cannot rise, so later actions can only lower Q. Its score is therefore the score at that moment, which running to the time limit cannot improve; later possible losses are no longer recorded, just as when the episode ends immediately on success.

Whether Q can no longer rise is declared by the task per metric in `TaskDefinition.quality_settled` (`(ev, state) -> bool`): the Q of D2 looks only at the first finger contact; the Q of D4 looks only at the checkpoints; the Q of P2 looks at the peak force of inserted blocks, which only grows; the Q of T3 is constantly 0 after a self-collision or the ball touching the ground. A metric with no declaration is computed from the state of the current sample (body positions, water volume, handwriting), which the policy can still improve, so those episodes run to the time limit. The `maze_time` of D3 is not declared either: after leaving the maze Q decays with time, and ending early would change the score.

### Checkpoints

The goal's `checkpoints` are a set of checkpoints; the fields are in `Checkpoint` of `core/scene.py`:

| Field | Meaning |
|---|---|
| `id`, `weight` | unique ID and weight; weights are positive and sum to 1 |
| `predicate`, `args` | predicate name and arguments; looked up first among the task's own predicates, then among the generic predicates |
| `stage` | stage name, default `task`; the report gives the completion fraction per stage, `stage_scores` |
| `requires` | prerequisite checkpoints: when the predicate holds, all prerequisites must already be achieved for it to be recorded as achieved |
| `strict_order` | when the predicate holds while the prerequisites are not yet achieved, the checkpoint fails permanently (currently only used by the hole checkpoints of P2 L3) |
| `terminal_only` | judged only at the end: evaluated once the other checkpoints are achieved or failed, or at timeout, and the evaluation likewise requires all `requires` to be achieved (evaluated in list order, so it may depend on earlier terminal checkpoints achieved at the same time); not evaluated at a protective stop. Once it holds it is recorded as achieved and not rechecked; if all checkpoints of a goal are `terminal_only` (such as S2), they are evaluated at every step from the first sample |

Checkpoints of the "did nothing wrong" kind (touched no other chess piece, dropped no oversized piece, bodies stayed on the table, the door was not hit, no out-of-stock item taken by mistake, lid or cabinet door closed) hold naturally when nothing is done, so all of them take the completion of the main task as a prerequisite, and the P and Score of a zero-action episode must be 0 (`tests/tasks/test_hold_scores_zero.py`). The same goes for quality metrics: when none of the corresponding operations was performed, Q is 0, not full.

Weights are set by each task according to structural dependency or procedural order; for example D3 weights each segment more heavily along the maze path, and P3 weights lower layers more by support relationships; see the task READMEs for details.

Generic predicates (task predicates are in the task READMEs):

| Predicate | Definition |
|---|---|
| `held(body)` | a gripper is closed (commanded opening < 0.065 m), both fingers have contact force on the body, and the body's velocity relative to the gripper is < 0.01 m/s |
| `at(target, released=True)` | both the position error and the orientation error of the target body are within the level tolerance; by default it also requires that the body is not being held |
| `in_region(body, region)` | the body origin is inside the region's box |
| `lifted(body, height)` | the body is higher than its initial position by `height` |
| `stable(bodies, duration=1.0)` | the displacement of every body within the window is < 2 mm and its rotation < 2° |

The generic quality metric `target_pose`: for each target body take `s(|Δp| + 0.05 m/rad · Δθ; τ)` (τ being the position tolerance) and average. Most tasks use their own quality metric, such as insertion force, ink, water volume or the sorting T2 score.

### Contacts, drops and retries

These three items are only counted, written into `counts` of the report, and carry no deduction.

- **Contact** `n_contact`: unintended sustained contact of an arm, judged as described below under "Protective stop and contact incidents".
- **Drop** `n_drop`: the origin of a movable body is below z = −0.08 m (72 mm below the table top), it is not held at the time, and it is not in a region marked `drop_exempt`. Each body records at most one drop. It is detected at every physics substep (`core/drops.py`). A fallen body lands on the workstation floor and the episode continues ([robot.md](robot.md#workbench)).
- **Retry** `n_retry`: retries measured by the task mechanisms (P2 putting a shape block into the wrong hole, T1 grabbing debris directly by hand). When the retry count of one checkpoint reaches `max_retry`, that checkpoint fails.

Protective stops are counted separately and end the episode. A hand press (`press`) carries no deduction and is counted separately, reported as a safety metric apart from SR and Score; only a hand press that lasts 1 s becomes a protective stop.

### Report

Main fields of `evaluator.report()`: `P`, `Q`, `SR`, `Score`, `penalty`, `standard_s`, `counts` (`contact`, `protective_stop`, `press`, `drop`, `retry`), `contact_incidents`, `drop_events`, `extra_metrics` (additional quantities of the quality metric), `stage_scores`, `checkpoints` (each with `achieved_at` and `failed`), `finished`, `termination_reason`, and `task`, `level`, `seed`, `variant`, `policy_id`, `scene_hash`. For a run, the report is written into `summary.json` of the episode directory. The task–level summaries over several episodes (mean, standard error, incident counts, latency) are given by the report of batch evaluation ([batch-evaluation.md](batch-evaluation.md#status-and-means)).

The scorer keeps a copy of the scene from its creation, and the `scene_hash` of the report is fixed to the physical digest of that initial state, identifying where the episode came from. `Scene.scene_hash` is still recomputed dynamically as the scene definition is modified; to start an episode from a changed initial state, recreate the environment and the scorer.

## Anti-shortcut constraints

After generating a scene, `generate_scene` calls `validate_scene` (`sim_exam/tasks/__init__.py`), which raises an error when the following constraints are not met:

| Constraint | Implementation |
|---|---|
| One scene has several goals | at least two goal variants, whose goal poses, checkpoints and instructions all differ from each other, so the policy has to look at the goal (instruction or the card on the table) to act correctly; variants that differ only in checkpoints (the insertion order of P2 L3) also count as different. Exceptions: the rule objective `goal_mode: rule_objective`, exactly one goal that carries a `rule_objective` mark and no goal poses (S1 L3); the scene objective `goal_mode: scene_objective`, exactly one goal, determined by a scene that varies with the seed (M1, D2, D3, M2) |
| Reference views differ from the work cameras | the relative rotation angle and the angle between optical axes of every reference view and every work camera must both exceed 30°, so that goal renderings printed on the table (the P3 reference card is rendered from a goal viewpoint) cannot degenerate into template matching. The pose of wrist cameras is computed at the initial joint configuration. Views that are two-dimensional diagrams in nature (`diagram`: the P1 work card, S1 game record, P2 sequence diagram, P4 manual page, S2 copybook and strokes, S4 L3 shopping list) are exempt |
| Training and test asset pools are not mixed | the asset `pool` of each body must be `fixture` or equal to the split of this scene (`train`/`test`) |
| Checkpoint structure is valid | weights positive and summing to 1 (error 1e-9), IDs unique, prerequisites all existing and acyclic |
| Scene data is valid | bodies referenced by goals exist; body poses are finite and quaternions normalised |

The observation boundary is itself a constraint: goal poses, checkpoints and goal reference renderings never enter the observation.

## Seeds, splits and goal variants

`generate_scene(task, level, seed, split="test", variant=None)`:

- The seed determines the initial placement, asset selection, goals and dynamic process. Randomised tasks use independent random streams for layout, appearance, goal and motion; the interface still passes `numpy.random.default_rng(seed)` to `build`. The dimensions, ranges and problem banks of each task are in the "randomness and splits" section of its README.
- Goal variant: a given `variant` is used; otherwise one is drawn uniformly among all variants with `default_rng([seed, 1])`. The `--variant` of `python -m sim_exam run` and `scene show` defaults to 0, and `scene init` without `--variant` draws by seed.
- The split `train`/`test` determines the asset or problem-bank pool: S1 L3 splits by base position and mirror images follow the original problem; S2 L3 uses an independent vocabulary; M1 generates objects and defects independently; D3 uses 128 training mazes and 64 test mazes per level. P3, D2, M2 and `example` have the same physical scene in both splits.
- With the same code and asset version, the same task, level, seed, split and variant always generate the same scene, identified by `scene_hash`, `goal_hash` and `config_hash` (see [task-config.md](task-config.md#the-three-hashes)). GPU physics is not bit-reproducible across processes, and two runs of the same scene may differ slightly.

The seed table of batch evaluation is generated by `scripts.eval.plan`: for each task–level, it takes the first N seeds from a starting seed (default 1000) for which the scene can be generated, and records them with the variants the seeds draw in `eval.json` of the evaluation directory ([batch-evaluation.md](batch-evaluation.md#seed-table)). Which seeds and how many are decided by each plan; no seed list is hard-coded.

The three insertion checkpoints of P2 at every level use a chain of strict prerequisites in random order, and an early insertion is judged a failure. S4 scores by SKU and count: instances of the same product are interchangeable, but taking too many, too few, or an excluded item does not count as completion.

One success shows only that this seed is executable; scene-generation checks on a CPU cannot replace physical success rates. When comparing code versions, rerun with several seeds on a GPU and compare success rates ([AGENTS.md](../AGENTS.md) section 8).

## Time modes and time limits

Each level has a time mode `time_mode`:

| Time mode | Levels |
|---|---|
| `dynamic` | all levels of D1, M1 L3, all levels of D2–M2, T2 L3, T3 L3 |
| `static` | all other levels |

- In dynamic levels, bodies move or change by themselves with simulation time (conveyor, turntable, cup shuffle, moving base, rolling or thrown balls, flowing water), and the policy has to react within a window of simulation time.
- `time_mode` is only a label written into `Scene.config` and the scene snapshot and does not change how stepping works. The policy's inference time is charged as simulation time in both modes (the scheduler of `xpolicylab`, [xpolicylab.md](xpolicylab.md#episode-loop-and-clock)): in dynamic levels the world keeps moving while the policy thinks, and in static levels this time uses up the time limit.

Time limits:

- `timeout_s` (simulation seconds) is written per level in `task.yaml`. 80% of it is the standard time limit; checkpoints achieved after that are discounted by the lateness factor, a timeout is declared at 100%, and the policy's inference time is counted within this time (see below). The limits of R1–R9 are set separately ([real-replay.md](real-replay.md#time-limits)). `env.step` never goes beyond the time limit (the last step is shortened), and the scorer ends the episode with `timeout` when simulation time reaches the time limit.
- When the deadline falls between two physics substeps, stepping and scoring both take the last complete substep that does not exceed the time limit; the last span is scored even when shorter than 0.1 s. In this way the non-integer dynamic time limit of M2 cannot leave the physics stopped while the scorer waits forever for a timeout; no executable simulation time is added.
- Some tasks rewrite the time limit when the scene is generated, according to the plan of this episode: for M2 it is the moment the cup shuffle ends plus `timeout_after_shuffle_s` (90 s for L1/L2, 135 s for L3); for M1 L3 it is estimated from the conveyor speed.
- A task can provide a `deadline(scene, state)` callback that computes the time limit from the measured state; returning `None` means timing has not started. With a callback, the scorer and `env.step` both follow the callback's result. At present all tasks use a finite `timeout_s`; M1 L3 determines the time limit at scene generation from the conveyor travel of the last item plus a 90 s placement budget.
- The standard time limit is described under "Scoring". `bonus_s` is no longer scored.
- Scoring looks only at simulation time and has no wall-clock limit. The wall-clock limit that batch evaluation sets for each episode process serves only to end hung processes; exceeding it records an error and a retry and does not affect scores ([batch-evaluation.md](batch-evaluation.md#wall-clock-limit-retries-and-errors)).

## Protective stop and contact incidents

`core/contacts.py` records contacts involving the arms at every physics substep (`ContactCapture`), and the scorer reads this record, so brief impacts between two 10 Hz samples are not missed. Contacts are counted per "contact pair" (for example `left/link5` and `table`), summing the force magnitudes over all contact points of the same pair:

- **Overload**: the resultant force of a contact pair exceeds 50 N for at least 5 ms. The consequence depends on which part presses; the rules follow the two protections of the real PiPER ([robot.md](robot.md#how-the-real-robot-stops-when-pressing-on-something)):
  - **Collision stop**: the contact pair includes an arm body link (`base_link`–`link5`), whatever the other side is (environment, body or the other arm). The episode ends immediately (`protective_stop`, `cause` is `collision`), corresponding to the collision detection that is on by default on the real robot. For XPolicyLab policies there is also an anti-collision between the two arms like the real robot station, which does not send a command that would make the arms collide; a command that would press the hand into the table is likewise not sent ([xpolicylab.md](xpolicylab.md#arm-table-and-column-gates)).
  - **Hand press** `press`: only the hand (the `link6` wrist and gripper housing, `link7`, `link8` fingers) takes part, pressing on the table, a fixture, a task body, a soft body, its own other finger or the other hand. Each overload segment records one `press` with its duration `duration` and peak force `peak_force`; a segment that drops below 50 N for less than 0.1 s before pressing again counts as the same segment. A hand press carries no deduction and is counted separately in `counts["press"]`.
  - **Overload stop**: a hand-press segment lasting 1 s (`contacts.OVERLOAD_HOLD_S`) ends the episode (`protective_stop`, `cause` is `overload`), corresponding to the joint overload disabling of the real robot when it keeps pushing against something.
  - At a stop, SR = 0, the checkpoints already achieved are kept, and checkpoints judged only at the end are no longer judged.
- **Contact incident**: a contact pair without fingers that stays in contact for more than 0.5 s records one `contact`. Pairs that include a finger (`link7`, `link8`) are not timed, so normal grasping and pushing carry no deduction.
- **One record per pair**: a pair records only the first event during one continuous contact, and may record again only after separating. Separation means 0.1 s or more without contact (`contacts.CONTACT_GAP_S`): when a resting body touches a link, the contact may come and go within single substeps, and such a break does not count as separation, and the timing of a sustained contact is not interrupted. An arm body link that has already been recorded for sustained contact therefore records nothing more and triggers no collision stop if it exceeds 50 N again without separating. Hand presses are recorded per overload segment, are not subject to this rule, and the overload stop is still judged as usual.
- The coupling force of soft bodies (the tea bag of T2, the cable of T3) on robot links is also treated as contact, with the other side recorded as `deformable_material`.
- Events are written in `report["contact_incidents"]`: type (`contact`, `protective_stop`, `press`), contact pair, time, resultant force, duration, with `cause` for a protective stop and `peak_force` for a hand press; `counts["protective_stop"]` and `counts["press"]` are counted separately.
- An arm cannot push along or through the fixed environment without consequence: an arm body pressing too hard stops, a hand pressing for 1 s stops, and a non-finger link rubbing for more than 0.5 s is penalised (for the exception for the same contact pair see "One record per pair" above).
- **Brief hand overloads do not stop**: in a pi0.5 L1 evaluation, most protective stops happened in the few milliseconds when a fingertip had just landed on a cup rim, bottle cap or the table, with hardly any visible force in the picture → arms are position-controlled, and a command a fraction of a millimetre deeper than the contact surface pushes the contact force above 50 N, whereas the real robot looks at joint current and a brief contact does not stop it → a hand overload records a hand press first and stops only after 1 s. The 1 s comes from 88 episodes of the pi0.5 L1 evaluation (1256 hand-press segments recorded while hand overloads did not stop): segments shorter than 1 s have a median peak force of 76 N, and those of 1 s or longer 386 N, far more than the real robot's joints can push; with a value between 0.5 s and unlimited, P changes only between 0.216 and 0.225 and the number of successes is unchanged.
