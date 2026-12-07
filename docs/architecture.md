# Architecture

This document describes the layering of the `sim_exam` package (and of `scripts/`, which sits outside it), the scene data model and hashes, scene generation, and the implementation of physics, control, contacts and scoring. It then covers the episode directory, replay and the command line, and ends with the known behaviour of physics and contacts. The meaning of the scoring formulas and the anti-shortcut constraints are in [evaluation.md](evaluation.md); the robot arms, workstation and cameras are in [robot.md](robot.md); `task.yaml` and physics profiles are in [task-config.md](task-config.md); rendering is in [rendering.md](rendering.md).

## Package layering

```text
paths.py, io.py      file locations (assets, data, caches, generator inputs, renderer) and atomic writes
      ↓
core/                scene model and hashes, workstation, physics, control, contacts and drops, scoring,
                     cameras and observations
      ↓
tasks/               registry and scene generation, task.yaml loading, scene snapshots, one package per task
      ↓
episodes/            run (run a user policy module), xpolicylab (evaluate a policy served by XPolicyLab),
                     hold (zero-action baseline), teleop (replay the real recordings of R1–R9),
                     policy_episode (the episode recorder shared by all of them), replay, provenance
      ↓
review/ and CLI      offline rendering and review plugins; __main__.py, scene_cli.py, asset_store.py, docgen.py
```

| Module | Contents |
|---|---|
| `core/scene.py`, `core/asset_files.py` | the `Scene` data model, `canonical_hash`, asset file digests |
| `core/station.py`, `core/station_appearance.py` | the dual-Piper workstation (table, two arms, three cameras) and its appearance |
| `core/assets.py` | asset geometry, textures and GLB export |
| `core/physics.py` | `PhysicsEnvironment` and the `Mechanism` plugin interface |
| `core/control.py`, `core/task-control.json` | the controller for the four 14-D action modes (end-effector delta, joint target, end-effector pose, per-physics-step servo input) and its settings |
| `core/contacts.py`, `core/drops.py`, `core/contact_monitor.py` | grasp test, contact incidents and protective stops, drops; contact reduction inside the CUDA graph |
| `core/reward.py`, `core/timing.py` | checkpoints and scoring; deadline quantisation shared by physics and scoring |
| `core/cameras.py`, `core/policy_renderer.py`, `core/vulkan.py`, `core/observation.py`, `core/render.py`, `core/image_recipe.py` | work cameras, policy observations, goal reference rendering (table cards and review), image-card recipes stored as scene data |
| `core/fluid_volume.py`, `core/fluid_surface.py`, `core/visual_motion.py`, `core/state.py` | water volume in containers, water-surface meshes, visual caster wheels, initial state without physics |

Dependencies point downward only and are checked by `tests/architecture` (which also checks that generating a scene does not load the simulator, that module names carry no legacy/probe/version suffix, and that no task ID appears in `core`). The task queries are the exception; they are imported lazily inside functions:

- `core/physics.py` and `core/reward.py` obtain the task's hooks for `scene.task` through the query functions of `sim_exam.tasks` (`task_mechanisms`, `task_predicates`, `task_metrics`, `task_deadline`). Core code only calls these hooks and never tests a task ID.

The shared Vulkan export, lighting and rendering wrappers live in `core/vulkan.py`; the work cameras and `review/` both depend on it.

`review/` depends only on the base layer, `core` and `tasks` (the task plugins read geometry functions from the task packages), not on `episodes`.

Importing `sim_exam`, loading the registry and generating scenes never import Warp, Newton, MuJoCo or `solver`, so all scenes can be generated and validated without a GPU. The simulator is imported when a `PhysicsEnvironment` is created; the first run compiles the Warp kernels and is noticeably slower than later runs.

### Orchestration scripts outside the package

`scripts/` is not part of the `sim_exam` package and is not in the layering above. The batch-evaluation scripts are launched by module name from the checkout root:

| Directory | Purpose | Documentation |
|---|---|---|
| `scripts/eval/` | batch evaluation: `plan` (seed table and `eval.json`), `state` (evaluation-directory layout, claiming and status rules), `worker`, `submit`, `report` | [batch-evaluation.md](batch-evaluation.md) |

- They run on the host's `python3` and start each episode as a separate `python -m sim_exam …` command.
- Modules in `scripts/eval` other than `plan` use only the standard library, support Python 3.9 and do not import `sim_exam` (checked by `tests/batch/test_eval_state.py`); `plan` generates scenes, so it runs in the full environment and may import `sim_exam`.
- Conversely, the `sim_exam` package does not import `scripts/`.

## Scene data model

`Scene` (`core/scene.py`) is plain data: a task generates it, `PhysicsEnvironment` simulates it, and scoring and rendering read it. `Scene.to_dict()` produces the `scene.json` of an episode directory and `Scene.from_dict()` restores it (the recorded hashes are discarded and recomputed from the content).

A robot can carry additional rigid shapes in `collision_additions`, keyed by URDF link name. The shared workstation uses them to describe the wrist cameras and the per-arm brackets: shape coordinates and visual meshes are in the `link6` frame, and the physics backend adds them to the corresponding body after fixed joints are merged, keeping the adjacent-joint collision filter; collision checks for the own arm, the other arm and the payload all use them, and the added hardware is also checked for self-collision against non-adjacent links of its own arm. The shape density is 0, so they only add collision volume and assume no unmeasured inertia. The top-camera hardware is an ordinary static scene body; cables do not take part in collision.

Conventions:

- Lengths in metres, angles in radians, time in seconds, mass in kilograms.
- World frame: X forward (from the arm bases towards the workspace), Y left, Z up. The table top is at z = −0.008 m (`TABLE_TOP_Z`), the left arm base is at (−0.1, +0.34, 0.036) m, and the right arm base and the three cameras follow the calibration in `core/camera-calibration.json`; the remaining workstation dimensions are in [robot.md](robot.md).
- Quaternions are ordered `[x, y, z, w]` (the SciPy order). `position` is the body-frame origin, not the centre of mass; the centre-of-mass offset is in `center_of_mass`.
- A body's initial `linear_velocity` is the centre-of-mass linear velocity in the world frame and `angular_velocity` the angular velocity in the world frame. A robot's `joints` may give the two finger positions separately and `joint_velocities` the initial velocity of all eight joints; initialisation does not force independent finger positions to be symmetric.
- A camera's `camera_to_world` is a 4×4 matrix with OpenCV axes: x right, y down, z forward along the optical axis.

| Field | Contents |
|---|---|
| `task`, `level`, `seed`, `split`, `name` | task ID, level 1–3, seed, split (`train`/`test`), task name |
| `config` | level configuration: `tolerance` (`position_m`, `rotation_rad`), `limits` (`timeout_s`, `bonus_s`, `substep_ms`, `max_retry`), `time_mode`, `quality_weight`, `params` (physics and level parameters, see [task-config.md](task-config.md)), `control` (controller settings); levels with a rule or scene objective also carry `goal_mode` |
| `assets` | asset ID → asset: `size`, `color`, `mass`, `pool` (`fixture`, `train` or `test`), `provenance`, `visual` and `collision` part lists; optionally friction (`friction`, `rolling_friction`, `torsional_friction`), `contact_dimension` (MuJoCo condim), `mujoco_solref`, `inertia`, `center_of_mass`, textures and materials |
| `bodies` | bodies: `id`, `asset_id`, `position`, `quaternion`, `static`, `kinematic`, `mass`, `tags`; optionally the initial `linear_velocity`, `angular_velocity`, a `joint` (a `revolute`, `prismatic` or `d6` joint to the world with axis, limits, damping and drive gains), `visible`, `active` |
| `regions` | name → `{center, half_size}`, world-axis-aligned boxes used by the `in_region` predicate; no drop is counted inside a region marked `drop_exempt: true` |
| `goals` | list of goal variants (see the table below) |
| `cameras` | work cameras: `id`, `width`, `height`, `streams`, `camera_to_world`, `intrinsics`; wrist cameras also have `mount_body` and `mount_transform`; optional `response` (fixed white balance and exposure, [rendering.md](rendering.md#working-cameras)). Cameras are not part of the three hashes |
| `robots` | the two arms: `id` (`left`/`right`), `urdf`, base pose, initial `joints`, `joint_velocities`, `gripper_opening`, plus `actuation`, `contact`, `collision_hull_vertices`, `visual_overrides` and so on |
| `mechanisms` | description data of the task mechanisms (e.g. T2 tea-bag meshes and material parameters, T3 cable); the runtime mechanism objects are created separately by the task definition |
| `contact_pairs` | explicit MuJoCo contact pairs; the endpoints `shape0`, `shape1` are `{body, collision}`, where `collision` is a 0-based index into the original collision parts; each pair gives `condim`, five-component `friction`, two-component `solref` and `solreffriction`, five-component `solimp`, `margin` and `gap` in full. Empty by default and omitted from serialisation when empty |
| `metadata` | workstation frame and action-format notes, appearance and offline lighting, descriptive task data |
| `asset_files` | every asset file referenced by the scene → sha256 |
| `selected_goal` | index of the goal variant used in this episode |
| `schema`, `units`, `up_axis` | format identifier, `m`, `Z` |

One goal variant (an element of `goals`):

| Key | Contents |
|---|---|
| `id`, `instruction` | variant name; the English instruction given to the policy |
| `targets` | target poses `{body, asset_id, position, quaternion}`, used by the `at` predicate and quality metrics |
| `reference_objects` | objects drawn in the reference rendering; `targets` are drawn when absent |
| `checkpoints` | checkpoints (`Checkpoint`): `id`, `weight`, `predicate`, `args`, `stage`, `requires`, `strict_order`, `terminal_only` |
| `success_conditions` | predicates that must still hold on the very sample that decides success |
| `failure_conditions` | predicates that end the episode as soon as they hold, optionally with a `reason` |
| `quality` | quality metric `metric` and pass line `pass` (default 1.0); `irreversible` names a key in the quality extras `extra_metrics` that cannot be recovered once it falls below 1 (P2's `peak_force_quality`: the insertion peak force over all blocks, with untouched blocks counted as 1) |
| `views` | reference-rendering cameras, used to produce the images of the table cards (the P3 reference card) and for offline review; they never enter the policy observation. A view with `diagram: true` is a two-dimensional diagram (board, copybook, goal card) exempt from the 30° rule; a view with `image` is pasted as that image directly |
| `rule_objective` | for levels with `goal_mode: rule_objective`, a rule objective in place of target poses (S1 L3) |

## The three hashes

`canonical_hash` is the sha256 of the JSON: keys sorted, compact separators, non-ASCII characters preserved, NaN not allowed. Hence `30` and `30.0` hash differently.

| Hash | Computed over | Reflects changes to |
|---|---|---|
| `scene_hash` | `assets`, `bodies`, `robots`, `regions`, `mechanisms`, `asset_files`, and non-empty `contact_pairs` | the physical scene: bodies, arms, mechanisms, explicit contact laws and the content of the asset files |
| `goal_hash` | the selected goal variant (the whole dict) | instruction, target poses, checkpoints and conditions, quality metric, reference views |
| `config_hash` | `config` (the whole dict) | tolerances, time limits, substep, retry budget, quality weight, physics parameters, control settings |

Rules of `asset_files` (`core/asset_files.py`):

- Every string in `assets`, `bodies`, `robots`, `regions`, `mechanisms`, `goals`, `cameras` and `metadata` that contains `/` and is shorter than 512 characters is scanned; any file under the asset root gets its sha256 recorded. Meshes referenced by a URDF are recorded as well; a URDF that references a missing mesh is an error.
- Files mentioned only inside other files (for example parts listed in a manifest) are covered by that file's own digest, because the asset manifest records the files it lists.
- Entries with the key `source` in `metadata` are provenance records and are not scanned: they only say where copied data came from (the R4 recording used to export the reference workstation `core/real-rig.json` and the verified R2–R9 recordings, and the R2 recording the R1 robot was copied from), and the scene never reads those files at run time. What the scene uses is already hashed where it is used (`robots`, `bodies`, the URDF and its meshes), so publishing a new version of a recording leaves the scene unchanged; if the real robot in a recording changes, the values exported by `export-real-rig.py` change, and the hash changes through those fields.
- The digest of a published release comes straight from `MANIFEST.json`; files in the development tree are hashed on the spot (cached per process by size and modification time). See [assets.md](assets.md).

Things to note:

- `cameras`, `metadata`, `seed` and `split` do not enter any hash directly (the task ID and level are in `config`). Changing only the pose of a work camera does not change the hashes. The authoritative source for the initial physical state, motion and scoring parameters must be `bodies`, `assets`, `mechanisms`, `goals` or `config`; a copy in metadata must not be hashed while the runtime keeps reading an uncovered copy. Paper height, the list of debris items and similar can be derived from hashed entity geometry and tags. Some tasks still read metadata for physics or scoring (S1's position and mate solution, B2's bracket pose, D1's water volume and receiving opening, T2's tea and water, T3's cable); check these separately when changing that data.
- Goal variants of the same seed usually share the initial scene (same `scene_hash`). P1, S1, P2, S2, S4 and D4 add goal-dependent static cues after the variant is selected (the goal card on the table, the underlay text on the paper, the order card), so the variants of these tasks have different `scene_hash` values.
- Scene generation must be machine-independent. Numerical optimisation must fix the thread count: the swap path of M2 L3 is computed by SLSQP, and the rounding of multi-threaded BLAS varies with the machine's thread count, which would give the same scene a different dynamic plan and hash on different machines; this step therefore computes with single-threaded BLAS.

`replay` regenerates the source episode's scene with the current code and compares the three hashes: a different `scene_hash` refuses the replay (see "Replay"). Records written before the `source` rule above carried extra files in `asset_files` that appeared only under `source`, so their stored `scene_hash` differs from the current one although the simulated content did not change; the comparison therefore recomputes the recorded hash under the current definition (`core.scene.recorded_scene_hash`: drop those files, then hash), and any change to bodies, robots, mechanisms or simulated files is still refused.

The `body` of an explicit contact pair uses a scene body ID; robots use `<robot ID>/<original URDF link name>`, for example `{body: right/link7, collision: 0}`. The physics build saves the part indices of the original links before fixed joints are merged and then resolves them to merged Newton shape indices; the world static plane is also addressed by its original scene body. Unknown, non-collision or ambiguous endpoints and duplicate unordered shape pairs are errors; original geom names are used only for asset provenance. Non-empty contact pairs require the MuJoCo native contact pipeline and are written through `solver.runtime.add_mujoco_contact_pairs` as official native pair attributes before the model is finalised, without rewriting per-geom materials or widening collision masks. Explicit pairs take priority over implicit material mixing and geom masks, following MuJoCo semantics; the five-component friction keeps each direction independent, and `solreffriction: [0, 0]` keeps the native inheritance semantics. An empty list does not enter the physics hash, so a scene without declared contact pairs does not change its hash merely because the field was added.

`robots=False` also omits the contact pairs of the declared robots and keeps explicit contacts between bodies; malformed pairs or unknown body endpoints are still errors. A component scene from which bodies were removed by hand must also drop the contact pairs involving them, leaving no dangling references.

## Task registration and scene generation

Each task package exports one `TASK = TaskDefinition(...)`, usually built by `config.definition(CONFIG, build=..., ...)` from `task.yaml` and Python callbacks ([task-config.md](task-config.md)).

| `TaskDefinition` field | Purpose |
|---|---|
| `id`, `name`, `capabilities`, `benchmark` | identity and capability tags; a task with `benchmark: false` (`example`) does not count towards the benchmark |
| `levels` | the L1–L3 `Level`s: `label`, `tolerance_m`, `tolerance_rad`, `timeout_s`, `bonus_s`, `time_mode` (default `static`), `substep_ms` (2.0), `max_retry` (4), `quality_weight` (0.5), `params`, `goal_mode` (`reference_variants`; also `rule_objective`, `scene_objective`) |
| `build(config, seed, split, rng)` | generates the initial scene and all goal variants |
| `mechanisms(scene)` | returns the list of `Mechanism` objects for this episode |
| `predicates`, `metrics` | task predicates and quality metrics, merged with the generic ones |
| `finalize_scene(scene)` | adds goal-dependent static cues after the variant is chosen and before validation |
| `deadline(scene, state)` | optional: the deadline (seconds) from measured state; `None` means timing has not started |

The registry (`tasks/__init__.py`) imports the tasks in the order of `_MODULES` and rejects duplicate IDs and tasks that do not have exactly L1–L3. The steps of `generate_scene(task, level, seed, split="test", variant=None)`:

1. **Level configuration**: `level_config` checks `goal_mode`, `time_mode` (`static`/`dynamic`), tolerances in (0, 1), and that the time limit, bonus time (no longer scored), substep and retry budget are positive, then assembles `config`, in which `control` is a copy of `task-control.json`.
2. **Build**: `build(config, seed, split, numpy.random.default_rng(seed))`. The task may rewrite `config` here, for example the interpolation mode of the controller. Randomised tasks create independent channels through `tasks/common/randomization.stream`; sampled choices are written into config and the full physical dynamic plan into mechanisms, without relying on metadata to rebuild them.
3. **Variant choice**: the given `variant` is used, otherwise `default_rng([seed, 1]).integers(number of variants)`; an out-of-range value raises `UnknownGoalVariant`; `replay` refuses to replay when the recorded variant no longer exists (the level was changed to a single goal).
4. **Finalise**: `finalize_scene(scene)`.
5. **Validate**: `validate_scene(scene)`, see below.
6. **Asset digests**: `scene.asset_files = scene_asset_files(scene)`.

`validate_scene` rejects scenes with:

- fewer than two goal variants at an ordinary level; at a rule-objective level, anything other than exactly one goal with a `rule_objective` and without `targets`; at a scene-objective level, anything other than exactly one goal.
- empty checkpoints, weights that do not sum to 1 (tolerance 1e-9), duplicate IDs, non-positive weights, or a `requires` that references an unknown checkpoint or forms a cycle.
- a non-diagram reference view whose angle to any work camera is not above 30° (both the rotation angle between camera poses and the angle between optical axes are compared).
- a goal that references a nonexistent body.
- two variants with identical `targets`, `checkpoints` and `instruction`.
- a body whose asset pool is neither `fixture` nor the split of this scene (training and test assets mixed).
- body poses with non-finite values, or quaternions that are not normalised (tolerance 1e-6).

`python -m sim_exam scene export` writes, for each task at seed 0, all levels, variants and splits as `scenes/*.yaml` snapshots; a test checks that they are current ([task-config.md](task-config.md#scene-snapshots)).

## Physics

### `PhysicsEnvironment`

`PhysicsEnvironment(scene, device="cuda:0", robots=True, solver=None, mechanisms=None)` (`core/physics.py`) is the only object that holds simulator state. On creation it:

1. takes the task mechanisms (`task.mechanisms(scene)`) and selects the physics backend (next section).
2. `build_model` builds the model with Newton's `ModelBuilder`: it adds a rigid body and collision parts per body (box, sphere, cylinder, convex hull, concave mesh with an `sdf` field, or a triangle mesh with `triangle_mesh: true`; a part's `collision_mode` can restrict it to collide only with rigid bodies or only with fluid), filters collision pairs between static bodies, calls the `build` of each mechanism, and finally adds the two arms from the URDF.
3. sets the substep `dt = substep_ms / 1000` and creates `solver.runtime.RigidSimulation`.
4. creates the per-substep contact-incident and drop records and writes the metadata; calls the mechanisms' `attach` in turn; and, when needed, captures the CUDA graph last, so that the graph uses the material parameters as set by the hooks.

When textures are rendered before the physics graph is built, cyclic garbage of old Warp textures can be destructed exactly during capture and trigger CUDA 900/901 initialisation errors (seen in a full P3 check). `core/graph_capture.py` first collects these objects, pauses automatic cyclic collection only for the duration of the original capture call, and restores the caller's collection state on success or exception; the runtime's own parameters, integration and initial-state restoration keep their original interfaces.

`step(duration=0.1, action=None, action_mode="delta_tcp")` advances the physics:

- With an `action`, the `delta_tcp` mode must last exactly 0.1 s, the `duration` of the `joint` and `tcp` modes must be an integer multiple of the controller period (5 ms), and `joint_sample` only requires whole physics steps (see "Control"). The deadline is the value of the task's `deadline` callback (`None` means not yet timing), or `timeout_s` without a callback; anything beyond the deadline is cut off, and no further advance happens once the deadline has been reached.
- Without an action it can advance any integer multiple of the substep (`scene validate` uses this for passive settling), and the arms keep their joint targets.
- Before every substep: the controller writes the joint targets; the contacts solved in the previous substep are read (before the driven-body update clears the contact buffer, so impact peaks are not missed) and the contact-incident and drop records are updated; each mechanism's `before_substep` is called. After the whole step, contacts are measured once more, each mechanism's `after_step` is called, and `snapshot()` is returned.
- A non-finite contact or deformable-coupling force raises `RuntimeError`, and the episode fails with it.

With the CUDA graph enabled, `core/contact_monitor.py` at the end of the graph reduces, from the measured buffers, the single-point force peak, the sum of force magnitudes of robot contact pairs, the deformable coupling load and a non-finite flag, and returns them in fixed-size pinned-memory copies. The CPU synchronises once before the next substep's mechanism update; contact durations and the protective stop are still judged from per-substep measurements, without lowering the sampling rate. Contact pairs are processed in the order of their first contact point, which preserves the order of simultaneous events.

Drops are pre-screened on the GPU by body height; only when there are candidates are the full contacts and poses read back and the exempt-region, active-state, two-finger-contact and relative-velocity checks run. With no candidates, no poses are downloaded for the drop check. Runs on the CPU or without graphs keep the full measurement path. The in-graph reduction does not advance the physics and does not change forces, thresholds or body state. There is still one CPU wait per substep because the Python mechanisms and the safety judgement need the current measurement; execution is not synchronisation-free.

`snapshot()` is the measured state; scoring and rendering read only it:

| Key | Contents |
|---|---|
| `time`, `physics_frame` | simulation time and frame number |
| `bodies` | every body and arm link (names such as `left/link6`): `position`, `quaternion`, `linear_velocity` (at the centre of mass), `angular_velocity`; scene bodies also have `asset_id`, `active`; those whose centre of mass is not at the origin have `center_of_mass_position` |
| `contacts` | contact pairs: `a`, `b`, `force` (6 components, force and torque), shape names, contact point and normal |
| `grippers` | per arm: the two finger links, the measured opening `opening`, `closed` (commanded opening below 0.065 m), and the position and velocity of the midpoint between the fingers |
| `control` | control diagnostics of the latest action (see "Control") |
| `contact_incidents`, `drop_events` | contact incidents and drops recorded per substep |
| `mechanisms` | mechanism name → `Mechanism.snapshot()` |
| `peak_contact_force`, `metadata` | the largest single-point contact force so far; backend metadata |

`metadata` records the backend, the MuJoCo solver, Newton and Warp versions, the device, whether the CUDA graph is enabled, the substep, contact stiffness and damping, the contact force model, the contact generation method and the list of mechanisms, and, once actions have started, the control settings. It is written unchanged into the episode's `summary.json` (`backend`).

Cameras and observations (`prepare_observations`, `capture_cameras`, `observe`) require CUDA; see [rendering.md](rendering.md). Physics also runs only on CUDA: creating an environment with a MuJoCo-family backend (all benchmark tasks) on the CPU is an error; only the `xpbd` backend used by `example` still runs on the CPU, for tests that need no GPU.

### Backends

| `physics_solver` | Composition | Used by |
|---|---|---|
| `mujoco` | MuJoCo rigid bodies (MuJoCo-Warp) | most tasks |
| `mujoco_sph` | MuJoCo rigid bodies + SPH water | D1 |
| `mujoco_xpbd` | MuJoCo rigid bodies + XPBD soft bodies and cables in the same Newton state | T2 L1–L2, T3 L2 |
| `mujoco_xpbd_sph` | MuJoCo rigid bodies + XPBD soft bodies + SPH water | T2 L3 |
| `xpbd` | Newton XPBD rigid bodies | the default when a task names no backend (only `example`). XPBD has no MuJoCo native joint equality, the V100's following finger `joint8` has no drive and the drive of `joint7` has no damping (it oscillates 15 mm back and forth on XPBD), so each finger uses a generic 3000/150 position PD and the grip stiffness differs from MuJoCo |

Selection order: `params.physics_solver` → the backend required by a mechanism → `xpbd`. A mechanism declares the backend it depends on with `Mechanism.solver` (P3 `snap_fit` and T1 `sweep` require `mujoco`, D1 `water` requires `mujoco_sph`, T2 `tea_water` requires `mujoco_xpbd_sph`, T3 `soft_cable` requires `mujoco_xpbd`); conflicting requirements between mechanisms, or a selected backend that does not match a requirement, are errors. The backend actually used is recorded in `summary.json` as `backend.solver`.

For GPU MuJoCo, the solver adapter implements `implicitfast` with a consistent implicit damping discretisation: the smooth acceleration and the contact constraints are both solved with the effective inertia `H = M - dt · df/dv`, then integrated once. If contacts were solved with the undamped inertia and the actuator damping handled only at integration, a light arm braking sharply could give a contacted body too large an impulse (the D2 cup flying off). This fix changes no action, material, collision geometry or contact force cap, but it does change trajectories; the physics version must therefore be checked against the solver commit and cannot be inferred from an equal `scene_hash`. The CPU reference backend keeps native MuJoCo integration.

The backend determines how the model is built:

| | MuJoCo-family backends | `xpbd` |
|---|---|---|
| Static bodies | welded to the world with a fixed joint (overlapping driven bodies would otherwise produce huge contact forces) | kinematic rigid bodies |
| Arm base | kept as a separate rigid body: MuJoCo's collision exclusion works per body, and merging the base into the world would lose its exclusion with link1 | all fixed joints merged, the base merged into the world |
| Contact force | contact force given by the solver | estimated from XPBD impulses |
| Contact generation | Newton collision pipeline; MuJoCo native contacts when `mujoco_native_contacts: true` | Newton collision pipeline |

Concave contact geometry (threads) is written as a mesh part with an `sdf` field: `build_model` samples a signed distance field in a narrow band with Newton's `Mesh.build_sdf` (`max_resolution` default 256, `narrow_band_m` default 2 mm; a part can set its own contact gap with `contact_gap_m`), and the result is cached in `data/cache/sdf/`, addressed by mesh content. Such parts only work with the Newton collision pipeline: MuJoCo native contacts replace every mesh by its convex hull. The `thread` geometry in `core/assets.py` generates a closed mesh of a threaded stud or hole from pitch, number of starts, thread height, lead-in section and pilot section (B2).

Arm collision bodies are convex hulls of the URDF meshes with at most 48 vertices by default; the two fingers (`link7`, `link8`) use 128 vertices by default, because the finger faces are in the 122-vertex hull and simplifying to 48 vertices would move a finger face by up to 1.7 mm, more than the tightest task clearance. `robots[].collision_hull_vertices` can change the cap per link (4–1024). The arms have self-collision enabled; after fixed joints are merged, the collision filter between parent and child links is applied to all merged shapes, otherwise the gripper rail would collide with its own sliding finger. The collision model and appearance of the arms are in [robot.md](robot.md).

Physics-related keys in `params` and their defaults in code (the values of the `mujoco` profile are in [task-config.md](task-config.md)):

| Key | Code default | Purpose |
|---|---|---|
| `contact_stiffness`, `contact_damping` | 2e5, 100 | Newton `ke`, `kd` of task body shapes; MuJoCo-family backends convert them to solref (see after the table) |
| `contact_gap` | min(0.1 mm, position tolerance/10) | contact gap |
| asset `friction`, `rolling_friction`, `torsional_friction` | 0.7, 0.0001, 0.005 | friction coefficients; a part can set its own `friction`. Non-spherical bodies and fixtures do not get a larger `rolling_friction`; the rolling resistance needed for grasping is written in `robot_contact.finger_rolling_friction` (see "Rolling friction" in "Known physics and contact behaviour") |
| `solver_iterations` | 30 | solver iterations |
| `mujoco_solver`, `mujoco_impratio` | `newton`, 1000 | MuJoCo constraint solver (`newton` is MuJoCo's own Newton method, `cg` is conjugate gradient); impedance ratio of friction to normal constraints |
| `mujoco_native_contacts`, `mujoco_enable_multiccd` | both false | MuJoCo native contacts and multi-point convex contacts |
| `mujoco_nconmax`, `mujoco_njmax` | MuJoCo-family 2048, 8192; otherwise 500, 500 | contact and constraint capacity |
| `cuda_graph_per_substep` | false (true for the `mujoco` profile) | one CUDA graph per substep, returning to the host between substeps to call hooks |
| `joint_linear_relaxation`, `joint_angular_relaxation`, `xpbd_rigid_contact_relaxation`, `xpbd_rigid_contact_con_weighting`, `xpbd_angular_damping` | 0.7, 0.4, 0.8, true, 0.0 | XPBD settings |
| `sph_method`, `sph_dt`, `sph_density`, `sph_viscosity`, `sph_stiffness` | `wcsph`, 5e-5 s, 998, 0.001, 50000 | SPH method (`wcsph` / `iisph` / `dfsph`), fluid step, density, viscosity coefficient (used as kinematic viscosity in m²/s, see the fluid entries), WCSPH pressure stiffness |
| `sph_max_iterations`, `sph_min_iterations`, `sph_density_tolerance`, `sph_relaxation`, `sph_fixed_iterations` | 100, 2, 0.001, 0.5, none | IISPH iteration settings; with a fixed iteration count there is no readback to the host |
| `sph_density_iterations`, `sph_divergence_iterations` | 4, 2 | fixed numbers of DFSPH density and divergence projections; convergence to a given density error is not guaranteed |
| `robot_contact` | — | arm contact stiffness, damping, gap and fingertip friction ([robot.md](robot.md)) |

MuJoCo-family backends use only `ke` and `kd` (and likewise `robot_contact` for the arms) to compute MuJoCo's solref: time constant 2/kd and damping ratio kd/2·√(1/ke); the `mujoco` profile's 2e5 and 1000 give 2 ms and 1.12. They are not force-space N/m and N·s/m: MuJoCo's soft-contact stiffness has acceleration dimensions, the contact force scales with the effective mass of the contact, and the time constant is also clamped to no less than twice the substep (4 ms at a 2 ms substep, k ≈ 5.5×10⁴ s⁻²). Newton interprets them in force space only under the Newton collision pipeline when a shape sets a force-space `solref_mode`, which this project does not use. The consequence is described under "Light bodies pressed into fixtures" in "Known physics and contact behaviour".

The rigid contact capacity is fixed at 16384 and the broad phase uses SAP. Under `mujoco_xpbd_sph`, the particle range of the SPH water is given by the mechanism's `fluid_particle_range` (only one is allowed), and the remaining particles are treated as XPBD soft bodies.

### Task mechanisms (`Mechanism`)

A task's own physics (driven platforms, conveyors, door latches, snap-fits, fluids, soft bodies) is written as a `Mechanism` subclass returned by `TaskDefinition.mechanisms`. A mechanism only simulates the physics of the task itself; it does not move target bodies in place of the robot and does not attach bodies to the gripper or to a target. The only connection established during a run from measured conditions is the P3 snap-fit (see the [P3 README](../sim_exam/tasks/p3/README.md)).

| Hook or attribute | When it is called and what it is for |
|---|---|
| `name` | the key in `snapshot()["mechanisms"]` |
| `solver` | the backend it depends on (see the previous section) |
| `joint_reactions` | set to true when joint reaction forces are needed (no task uses it at present) |
| `fluid_particle_range` | start and count of the SPH water particles (`mujoco_xpbd_sph`) |
| `build(builder, scene, body_ids)` | add constraints, particles or soft bodies while building the model |
| `attach(env)` | at run time, after creation and before the first step |
| `before_substep(env, time)` | before each physics substep: drive or measure bodies |
| `after_step(env, time)` | measure after each 0.1 s step |
| `before_capture(env, renderer)` | refresh visual state (water surface, cable, ink) before the cameras capture; moves no body and advances no time |
| `visual_meshes(env)` | measured meshes of fixed topology (name, parent body, local vertices, triangles, colour) for camera modelling |
| `snapshot()` | the mechanism's measured values; may contain `retry_counts` (checkpoint ID → cumulative count), of which the scorer consumes only the new increments |

The mechanisms of each task (the `snapshot` name in parentheses): S1 `chess`; P2 `sorter_contacts`; P3 `snap_fit`; P4 `puzzle_contacts`; S2 `brush`; D1 `water`; T1 `sweep`; S3 L2–L3 `cabinet`; M1 L2–L3 `inspection`, and L3 also `conveyor`; D2 `carrier_pd`, `pad_support`; D4 `rotating_dining`; M2 `cup_shuffle`; T2 `soft_teabag`, with L2–L3 also `tea_cabinet` and L3 also `tea_water`; T3 `cooperation`, with L2 also `soft_cable`. P1, B2, S4 and D3 have no mechanism.

`PhysicsEnvironment.set_bodies_active` can switch off collision and dynamics of given bodies, and a body's `active: false` takes effect when the environment is created; no task uses this at present.

## Control

`core/control.py` accepts four kinds of 14-D action, left arm first, seven values per arm:

| Mode | Input per arm | Execution |
|---|---|---|
| `delta_tcp` | `[dx, dy, dz, droll, dpitch, dyaw, opening]` | fixed 10 Hz, pre-computes 200 Hz IK nodes |
| `joint` | `[q1, …, q6, opening]` | absolute joint target, clipped to joint limits and rate-limited, interpolated on 200 Hz nodes |
| `tcp` | `[x, y, z, roll, pitch, yaw, opening]` | IK for an absolute end-effector pose, then execution of a joint-target trajectory |
| `joint_sample` | `[q1, …, q6, jaw_ref]` | servo input held for whole physics steps, target velocity zero |

`joint_sample` is written directly into the targets by `ArmController.prepare_joint_sample`, without 200 Hz planning, target interpolation or rate limiting, and the servo reference is not clipped to the geometric travel. The gripper `jaw_ref` may also be negative or exceed the travel, to express a limited target force; the input must still be fourteen finite values representable by the float32 actuator. Physical joint and gripper travel constraints, actuator force limits and contact protection remain in force; the other three modes still check the actual opening range. An effective arm target can transparently encode a velocity feed-forward, for example `q_eff = q_ref + (kd / kp) * v_ref`, while the fourteen recorded values remain the complete action input. This formula is algebraically equivalent only under unsaturated PD; the source's separate position/velocity actuator limits and a merged servo limit are not equivalent, see [real-replay.md](real-replay.md#dynamics-and-result-boundaries).

The flow and notes below are for `delta_tcp`; the details of `joint` and `tcp` are in [robot.md](robot.md#controller), which also covers the Piper joint parameters.

```text
action (14-D, 0.1 s) → ArmController.prepare: each arm pre-computes 20 segments, giving 21 joint-target points at 5 ms
                     → every physics substep apply: linear interpolation between adjacent target points, writing joint position and velocity targets
                     → the joint PD in the physics (the real robot's joint_actuation) tracks these targets
```

- **Creation**: created on the first `step` with an action; the settings come from `scene.config["control"]`, i.e. `task-control.json` plus the task's overrides. The controller forces world-frame deltas, the commanded TCP as reference, 10 Hz actions and 200 Hz interpolation; all other settings must be positive finite numbers.
- **Starting point**: the delta starts from the TCP obtained by forward kinematics of the current joint **command** (not of the measured joint angles). The TCP lies `tcp_offset_m` (0.1358 m; R1–R9 override it to 0.1423 m, see [real-replay.md](real-replay.md#real-rig-calibration)) ahead of link6 along its own z axis. Translation is added along world axes; rotation is `Rotation.from_euler("xyz", [droll, dpitch, dyaw]) * R_command`, with Slerp for intermediate orientations.
- **IK**: `ArmIK` is a copy of the URDF kinematic chain without visuals and collisions. On CUDA it uses cuRobo's fixed-capacity batched IK, and both single-point and whole-step queries keep the same GPU buffer shapes; on CPU it uses the solver's `ChainIK`, LM iterations with an analytic Jacobian on a fixed-base model built by Newton. On CUDA the configured residual weights are squared and converted into cuRobo cost weights so that the original ratio of position to rotation targets is kept; the SDK's default ratio favours rotation near the limits at the expense of position accuracy. cuRobo's limit cost is soft, so candidates (the 4 cuRobo solutions plus the seed itself) are first projected onto the true URDF hard limits (rounded inward in float32), then refined by damped Gauss-Newton continuation on the float64 URDF chain inside the hard limits, to within 0.1 % of the accuracy at the end point and half the accuracy at the 20 nodes ([robot.md](robot.md#controller)); the residual is recomputed with cuRobo's GPU FK, then candidates are filtered and ranked, and solutions that still miss the original accuracy after the correction are still rejected. On CUDA, joint interpolation verified by the original FK is tried first, and, when necessary, the 20 Cartesian nodes are solved as a batch; a solution is always accepted against the original accuracy, joint limits and speed checks.
- **Node pre-computation**: `ArmIK.plan(joints8, delta6, interpolation=...)` is the entry point of the controller. The environment's `controller_kinematics(side)` only computes targets and does not advance physics. The same CUDA action that passed the checks reuses the same nodes at execution time, with the gripper still rate-limited separately.
- **Rejection**: if the IK residual at any sample exceeds 50 µm or 0.001 rad, the solution is outside the joint limits or not finite, or a joint speed exceeds the URDF `velocity` limit (5 rad/s for joints 1–5 and 3 rad/s for joint 6, plus a tolerance of 0.001; Newton's URDF import does not read velocity limits, so the controller reads the URDF directly), that arm keeps its previous joint target for the whole 0.1 s. The gripper executes as usual, and the other arm and the physics time proceed as usual. The reason is written in `snapshot()["control"]["arms"][side]`: `accepted`, `reason` (`joint_limits`, `nonfinite_ik`, `unreachable_pose` or `joint_velocity_limits`), `failed_sample`, the over-speed joints with their requested speeds, the target pose and the residual.
- **No motion**: when the first 6 values of an arm are all 0, no IK is solved and the joint targets stay unchanged.
- **Interpolation**: `interpolation` is `linear` (default) or `minimum_jerk`. All tasks use `linear` (reason in [robot.md](robot.md)). Minimum-jerk interpolation has a peak speed about 1.87 times the mean speed, so the angle that one action can turn joints 1–5 drops from about 0.5 rad to about 0.27 rad (joint 6 from 0.3 rad to about 0.16 rad).
- **Gripper**: the opening approaches the target from the current command at no more than `gripper_speed_m_s` (default 0.10 m/s), continuing across action steps; the two finger joints each take ±opening/2, and the opening must lie within the robot's finger travel (0–0.1 m for the V100). The gripper is also PD-tracked: the V100 drives only `joint7` (kp 2000 N/m, force limit 15 N) and `joint8` follows, at most 7.5 N per finger.
- **Validation**: an action that is not 14 finite values, or an opening outside the physical range, is an error and does not advance the physics.

Imported assets can declare native contact parameters per collision part and `collision_filter: [contype, conaffinity]`. Before the MuJoCo-Warp graph is captured, `core/contact_filters.py` synchronises the native geom masks through the runtime's backend interface and rebuilds the filter candidate cache; it only modifies collision candidates and does not advance state. A composite body can thus keep rules such as "the main mesh does not touch the table, the supporting small spheres do", and graph colouring cannot reopen a pairing the source forbids. Workstation components that are not declared keep their original mutual filtering and can touch imported parts. `limit_solref` and `limit_solimp` in a robot's `joint_dynamics` are mapped to the backend's native limit attributes; initialisation also restores the solref/solimp of existing JOINT coupling constraints from the robot metadata. The URDF mimic relation alone does not guarantee that the source's coupling compliance is also kept, and no object constraint is added here for grasping.

## Contacts, drops and protective stops

Contact incidents are recorded by `core/contacts.py` at every physics substep, so brief impacts between two 10 Hz scoring samples are not missed:

| Rule | Implementation |
|---|---|
| What is counted | contact pairs in which at least one side is an arm link (`left/…`, `right/…`), including arm-to-arm and arm-to-environment; the net coupling force of a soft body or fluid on a link is recorded as a contact between that link and `deformable_material` |
| Contact force | for a pair, the force magnitudes of all contact points are taken point by point and summed (opposing forces on a body squeezed between two links do not cancel) |
| Overload | the contact force of a pair exceeds 50 N for at least 5 ms. Each sample represents the interval since the previous sample, so with coarse sampling (e.g. 0.1 s) a single exceedance counts as overload, while a single-substep solver spike at a 1 ms substep does not. An overload that involves an arm body link (`base_link`–`link5`) triggers an immediate **protective stop** (`cause: collision`); an overload that involves only the hand (`link6`–`link8`) records a `press` segment (gaps shorter than 0.1 s belong to the same segment; the duration and peak force are recorded), and a segment that lasts `OVERLOAD_HOLD_S` (1 s) triggers a **protective stop** (`cause: overload`) (`contacts.ContactIncidents`) |
| Contact incident | a pair that does not involve a finger and stays in contact for more than 0.5 s records one `contact` incident; pairs involving a finger (`link7`, `link8`) are not timed |
| Counting | a pair records only the first incident during one continuous contact, and may record again after separating (`CONTACT_GAP_S` = 0.1 s without contact); a shorter gap is not a separation and the timing of a sustained contact continues. A pair that has already been recorded for sustained contact therefore records nothing more and triggers no collision stop if it exceeds 50 N again without separating |
| Record | `snapshot()["contact_incidents"]`, with the scene hash and time; the scorer's `ContactHistory` checks that it belongs to this scene and uses it after this time, falling back to per-sample contact judgement only when the snapshot has no record |

The contact forces of the XPBD backend are impulse estimates and are judged against the same 50 N.

Drops are checked by `core/drops.py` at every physics substep: a non-static, active body whose origin is below z = −0.08 m (72 mm below the table top, already below the underside of the table plate), which is not held by any hand at that time and is not inside a `drop_exempt` region, records one drop. Each body records at most one drop, and a drop does not end the episode. A fallen body comes to rest on the workstation floor (top surface z = −0.85 m, see [robot.md](robot.md#workbench)) and the episode runs to its own end as usual.

The grasp test `held_by(body, state)`: a hand's commanded opening is below 0.065 m, both fingers have non-zero contact force on the body, and the body's velocity at the midpoint between the fingers differs from the hand's velocity by less than 0.01 m/s.

Consequences:

- A protective stop ends the episode immediately (`termination_reason` is `protective_stop`, SR = 0, checkpoints already achieved are kept).
- Contact incidents and drops are only counted: no deduction and no end of the episode; hand presses are only counted, and a press lasting 1 s is a protective stop. Retries come from the `retry_counts` in the mechanism snapshots. The counting rules are in the next section and in [evaluation.md](evaluation.md).

## Scoring flow

`RewardEvaluator(scene, policy_id=None)` (`core/reward.py`) reads only measured snapshots and has no externally supplied success flag. The available predicates are the generic ones (`held`, `at`, `in_region`, `lifted`, `stable`) plus the task predicates; the quality metrics are the generic `target_pose` plus the task metrics. Each `observe(state)`:

1. ignores a snapshot less than 0.1 s after the previous sample; time must be finite and monotonic.
2. reads `retry_counts` from the mechanism snapshots (integers that can only increase) and calls `retry()` for each increment; when the retry count of one checkpoint reaches `max_retry`, that checkpoint is judged failed.
3. updates the contact-incident and drop records and keeps the last 5 s of samples for `stable`. `stable` requires that a body moves less than 2 mm and rotates less than 2° within the window; with `released=True` it also requires that no arm touches it within the window.
4. checkpoints: a checkpoint is recorded as achieved (at the time of that sample) the first time its predicate holds and all its `requires` are achieved, and is never revoked afterwards; a `strict_order` checkpoint whose predicate holds while its prerequisites are not yet achieved is judged failed; `terminal_only` checkpoints are skipped here.
5. deadline: the task's `deadline` callback (`None` means timing has not started), otherwise `timeout_s`.
6. on timeout, on a protective stop, or when all non-terminal checkpoints are settled (achieved or failed), the `terminal_only` checkpoints are evaluated; after a protective stop they are not evaluated, and their `requires` are not checked.
7. the ending is decided by priority: protective stop → a `failure_conditions` entry that holds → success → timeout. Success means all checkpoints are achieved, `success_conditions` still hold on this sample, and the quality is not below `quality.pass` (default 1.0). After the end, `observe` returns only the same report.

Fields of the report `report()`: `task`, `level`, `seed`, `variant`, `policy_id`, `scene_hash`, `P`, `Q`, `SR`, `penalty`, `standard_s`, `Score`, `counts` (`contact`, `protective_stop`, `press`, `drop`, `retry`), `contact_incidents`, `drop_events`, `extra_metrics`, `stage_scores` (completion fraction summed by checkpoint `stage`), `checkpoints` (each with `achieved_at`, `failed`), `finished`, `termination_reason`.

The score is Score = 100·Pt·((1 − qw) + qw·Q), in the range 0–100, where Pt is the progress with each checkpoint discounted for lateness at its first-achievement time (no discount in the first 80% of the time limit, then a cosine-smooth fall to 0.6 over the last 20%); `penalty` is the score lost to lateness. Contacts, drops and retries are only counted. The meaning of the formula is in [evaluation.md](evaluation.md#scoring).

## Episode directory and replay

### Running

`python -m sim_exam run` (`episodes/run.py`) runs a user policy module (`--policy MODULE`, see [writing-policies.md](writing-policies.md)). Its flow:

1. check the arguments: the level exists for the task (a single-setting task has no levels), `--max-steps` is positive, `--device` is a CUDA device, and the output directory is new or empty.
2. `generate_scene(task, level, seed, split, variant)`; `--camera-size` first rewrites the scene's work cameras.
3. write `provenance.json`, then call `make_policy(task)` of the module.
4. create `PhysicsEnvironment(scene, device)` and run a `PolicyEpisode` (`episodes/policy_episode.py`): `policy(episode.observe())` gives one 14-D command, `episode.act(command)` executes it for `1 / FREQUENCY` simulated seconds in the module's `ACTION_MODE`, until the scorer ends the episode or `--max-steps` commands have been issued.
5. save the result, print one line of JSON (`status`, `error`, `action_count`, `termination_reason`, `wall_time_s`); the exit code is 0 on success and 1 otherwise.

The same recorder is used by `xpolicylab`, `hold` and `teleop`, so all of them write the layout below.

### Directory contents

| File | Written | Contents |
|---|---|---|
| `provenance.json` | before physics initialisation | provenance of the run (see the table below) |
| `scene.json` | when the recorder is created | `Scene.to_dict()`: the full initial scene, `asset_files` and the three hashes |
| `trace.jsonl` | appended per action; flushed at measured samples | the initial state has `action` set to `null`, then one row per action, keeping the float64 original, `time_s`, `stage`, `source` (`policy`, or `wait` while waiting for the policy) and `chunk`. A full measured row also has `bodies` (name → `[x, y, z, qx, qy, qz, qw]`), the eight joints per arm `joints`, scores, openings, task feedback and the control diagnostics `control`; when the sampling rate is independent of the action rate, intermediate action rows can be slim rows and are not measured frames |
| `trajectory.json` | at the end | the sampled measured frames (without actions), `joint_names`, a reference to `scene.json`, and an independent `sample_rate_hz`; the terminal state need not fall on a sample tick. Rendering uses only full measured rows, never slim action rows as pose samples |
| `actions.npz` | at the end | `actions` (N × 14), `policy_hz`, `schema`, `action_mode` and `sample_hz`, plus the arm-gate and table-gate clearances when those gates were enabled; float64 for `joint_sample`, float32 otherwise; no pickle |
| `summary.json` | at the end | `status` (`success`, `failed`, `partial`, `interrupted`), `error`, `backend` (physics metadata), `report` (the scoring report), `action_mode`, `action_hz`, `action_count`, `sample_hz`, `wait_steps`, `clock`, `simulation_time_s`, `wall_time_s` |
| `progress.json`, `progress.jsonl`, `preview/`, `observed/` | during the run | the episode state and per-action curve; when observations are taken, also the previews and one video frame per action from the policy cameras (see "Progress and preview files") |
| `inferences.jsonl` | per request | one row per policy request; only `xpolicylab` (see [xpolicylab.md](xpolicylab.md#episode-loop-and-clock)) |
| `policy_report.json` | after the end | only `xpolicylab`, and only when the server answered `trial_end` with a JSON object: the policy's own record of the episode (for example a submission, model and token usage); not a result ([xpolicylab.md](xpolicylab.md#episode-directory)) |

- `scene.json`, `trajectory.json` and `actions.npz` carry a `schema` format identifier; `replay` checks the action mode, frequency and precision consistency, and `render` and `review quick` check the identifier of the trajectory file.
- The action frequency and the measured-recording frequency are set separately; the recording frequency must divide the action frequency, and the scorer still observes the measured state at the end of every action. `summary.json` records `action_hz`, `sample_hz`, `wait_steps` and the clock `clock`; `events` is empty.
- `xpolicylab` also writes the per-request `inferences.jsonl`; its episode loop is scheduled by `episodes/scheduler.py`, and the policy's time is charged as simulation time. With remote inference (`inference: remote`) the simulation keeps advancing on the main thread while waiting for the answer, and the result is step-by-step identical to the paused wait, see [xpolicylab.md](xpolicylab.md#episode-loop-and-clock). The source capture, 1 kHz input and 25 Hz measured trajectory of `teleop` are in [real-replay.md](real-replay.md).
- All JSON is written atomically (`io.atomic_json`), with file permissions following the umask. `trace.jsonl` is written line by line, so a running or interrupted episode can still be inspected.
- `partial` means truncation by `--max-steps` and `interrupted` a keyboard interrupt; neither is a success.
- Some review plugins use data that only some runs write (S2 ink frames, D1 water frames and states, T2 water, top-camera images); the review plugins depend on these files ([rendering.md](rendering.md)).

Fields of `provenance.json`:

| Field | Contents |
|---|---|
| `kind` | the command that wrote it: `run`, `xpolicylab`, `hold`, `teleop` or `replay` |
| `scene` | task, level, seed, variant, split |
| `policy` | `module`: the policy module that was run; a policy outside the repository also records its file path and sha256. `run`, `xpolicylab`, `hold` and `teleop` also record the action frequency `action_hz`; `xpolicylab` also records the commit and dirty flag of the XPolicyLab checkout (`xpolicylab`), the server address `server`, `action_type`, the clock settings `clock` (including the inference location `inference`) and `additional_info` |
| `code`, `solver` | commit of the repository and of the `solver` submodule, and whether they have uncommitted changes |
| `assets` | asset version (empty for a development tree) and the asset root |
| `image` | the actual path of the container image the run is in (resolved through symlinks); `null` when not running in an image |
| `device`, `solver_override`, `versions` | the device, the physics backend override, versions of the main dependencies |
| `command`, `created_utc` | the command line and the start time |

### Progress and preview files

`PolicyEpisode` additionally writes the files below while the episode runs, so that a person can see how far it has got. They are previews, not results: the result of an episode is read only from `summary.json`.

| File | Contents | Written |
|---|---|---|
| `progress.json` | `schema` (`sim_exam.progress.v1`), `task`, `level`, `seed`, `variant`, `policy_id`, `instruction`, `time_s`, `timeout_s`, `action_count`, `action_hz`, `P`, `Q`, `Score`, `counts`, `finished`, `termination_reason`, `started_utc`, `updated_utc`, `wall_s` (wall-clock seconds used by the episode), `inference_count` (number of policy requests written to `inferences.jsonl`: a row is written only when its action chunk is replaced, so it is one fewer than the actual count while a chunk is executing), `latency_median_s` (median wall-clock latency of the requests in those rows other than the first, `null` when there are none), `wait_steps` (number of steps spent waiting for the policy), `preview_count` | atomically rewritten: once when the recorder is created (action count 0), then at most once every 2 s of wall time, once when the scorer ends the episode, and a last time when the result is saved |
| `progress.jsonl` | one row per action `{"t", "P", "Q", "S", "wait"}`: simulation time, P, Q, Score, and whether this step was waiting for the policy (a `wait` step) | appended line by line; committed to storage before each rewrite of `progress.json` |
| `preview/NNNNNN.jpg` | a mosaic of the top, left-wrist and right-wrist camera images of one observation, each scaled to 256 pixels wide; `NNNNNN` is the number of actions already executed when this observation was taken | the first observation after each integer multiple of `preview_period_s` (default 2 s) of simulation time, including t = 0; with period 0 nothing is written to `preview/` |
| `preview/index.jsonl` | one row per mosaic `{"file", "t", "step"}` | appended after the image is written |
| `observed/top.mp4`, `left.mp4`, `right.mp4` | from the policy's first observation on, one frame of the state at the start of each action: RGB at the native resolution of the three cameras, played at the action frequency (real time), H.264 (CRF 23, yuv420p), fragmented MP4 | when the policy observes a state, or when the state has no frame yet before the next action is executed; the encoder commits a fragment after each keyframe interval (x264 default 250 frames, 10 s at 25 fps), so finished fragments are playable during the run and after the process is killed; closed when the result is saved |
| `observed/index.jsonl` | one row per frame `{"frame", "step", "t", "observed"}`: a frame with `observed` false was not received by the policy | appended after the frame is sent to the encoder |

- `hold` takes no action chunks, so `inference_count` and `wait_steps` are 0 and `latency_median_s` is `null`.
- A mosaic is a reduced copy of the frame the policy actually received; it is not rendered separately and not interpolated. `hold` takes no observations, so it has no `preview/` and no `observed/`.
- `observed/` uses the policy's work cameras, so S2 ink, D1/T2 water surfaces, T2 tea bags and T3 cables are in it; it is the way to review policy episodes whose offline rendering cannot draw these (there is no ink or water record). From the policy's first observation on, there is one frame of the state at the start of every action (the final state of the episode starts no action and has no frame), so the video is one-to-one with simulation time. For a state the policy observed, the frame is what it received (`observed` true), and observing the same state several times records one frame only; for a state the policy did not receive (the robot's `wait` steps while waiting for the policy, and, when asynchronous, the steps while the policy was busy computing the next chunk), the same set of cameras captures an extra frame before the next action is executed (`observed` false), which is written to the video, not sent to the policy and not counted in the policy's clock. This frame is not only a preview: each work camera has its own temporal accumulation (DLSS) and motion history, so an extra frame changes what the policy receives next. From the policy's first observation on, the cameras therefore capture a frame at the start of every action, the same as on the paused clock (where the policy observes every step), and still capture when the video cannot be written; what the policy sees thus does not vary with its inference latency. Without this, videos of wall-clock evaluations stutter: moving bodies jump a long way after each inference, while a pause of the arm is hardly visible; the camera history spans the whole wait, and the first frame after a wait differs from the one with a frame at every step, with a median PSNR of only about 35 dB on the right wrist camera, comparable to the loss of H.264 compression. The extra frames cost wall-clock time in episodes with waits: on an RTX 4090 about 30 ms per frame (rendering the three 640×360 cameras plus encoding; measured 29–32 ms on D2, P2 and P1, about 50 ms on T2 with its water surface and tea bag), against about 55–80 ms for an action itself (about 245 ms on T2). A wall-clock evaluation of one D2 episode (904 of its 1375 actions were wait steps) went from 174 s to 202 s. A stopped video is just no longer written; the cameras keep capturing.
- `finished` only says whether the scorer ended the episode: when an episode stops because of an error or interruption, the last `progress.json` still has `finished` false. How an episode ended is in `status` and `error` of `summary.json`.
- The reader needs no cooperation: they are ordinary files, whole files are replaced atomically, line files only grow by whole lines, and an image mentioned in an index is already there. Reading late, slowly or not at all does not affect the episode.
- An `OSError` while writing these files (disk full, quota, a stale file-system handle, or ffmpeg exiting midway) does not end the episode: it is reported once on standard error, and that output is not written again; a stopped video only closes its encoder when the result is saved. `scene.json`, `trace.jsonl`, `inferences.jsonl`, `trajectory.json`, `actions.npz` and `summary.json` are the episode itself, and failure to write them is still an error.

### Replay

```bash
python -m sim_exam replay SOURCE --output DIR [--action-source trace|npz] [--device cuda:0] [--hold-s 2.5]
```

- All four 14-D action modes are supported, and the inputs of a failed episode can be replayed as well. The output directory must differ from the source and be empty.
- By default the float64 actions issued in `trace.jsonl` are read, and checked to be exactly equal to `actions.npz` after conversion to the NPZ's actual dtype, otherwise it is an error; `--action-source npz` uses the NPZ values directly. The actions must be finite and of shape N × 14; `delta_tcp` is fixed at 10 Hz, and the others keep the source's `policy_hz` and `action_mode` and are executed under the physics-step or control-period constraint of each mode.
- The scene of the source episode (task, level, seed, split, variant) is regenerated with the current code, and its `scene_hash` must equal the one recorded in the source's `scene.json`, otherwise the replay is refused: the physical scene has changed, the recorded actions belong to another scene, and the policy has to be run again. A new physics environment is created from this scene, no pose is set, and only the recorded actions are input; the level configuration (physics parameters, control, tolerances, time limit), goals, mechanisms, predicates, metrics and deadline all come from the current code, so the replay runs with the current settings and is judged by the current scoring, and the written `scene.json` is the current one.
- After the source actions are done, the last gripper command is held and the scene is allowed to settle for `--hold-s` seconds (at most 2.5 s).
- The output is a complete episode directory recorded by `PolicyEpisode`. `summary.json` additionally has `execution_mode: physical_action_replay`, `source_provenance`, `source_action_count`, `replayed_source_action_count` and `settling_action_count`; `provenance.json` records the source file digests, the action source, the precision check, and `source_changed_hashes` for the hashes that changed (`goal_hash`, `config_hash`; empty when nothing changed).

Notes:

- The replay builds the model with the `physics_solver` of the current level configuration.
- GPU physics is not bit-reproducible across processes, and results near a judgement threshold can flip (see "Known physics and contact behaviour").
- The replay writes no ink or water records and no camera images, so the review plugins of S2, D1 and T2 cannot render replay directories.

## Command-line overview

`python -m sim_exam <command> -h` shows the full options of each command.

| Command | Purpose |
|---|---|
| `tasks [--json]` | list the tasks, levels and settings |
| `scene show TASK [--level --seed --variant --split]` | print the YAML view of a scene without writing files; `--variant` defaults to 0 |
| `scene export [TASK …] [--check]` | rewrite the `scenes/*.yaml` snapshots; `--check` only reports stale files |
| `scene init TASK --output DIR [--level --seed --variant --split --references]` | write `scene.json`; `--references` also renders all goal reference views (for review); without `--variant` the seed picks the variant |
| `scene validate SCENE_JSON --output FILE [--device --duration]` | advance the physics without actions (default 0.1 s) and write the backend metadata and the scoring report |
| `scene observe SCENE_JSON --output DIR [--physics-device --camera-device --wrench]` | export one policy observation: PNGs of each camera, the top depth as NPY, and `observation.json` (with the instruction and proprioception) |
| `run TASK --policy MODULE --output DIR [--level --seed --variant --split --device --max-steps --camera-size]` | run a user policy module ([writing-policies.md](writing-policies.md)); `--variant` defaults to 0; `--device` defaults to `cuda:0` and must be a CUDA device |
| `xpolicylab TASK --policy-name NAME --port PORT --output DIR […]` | evaluate a policy served by XPolicyLab ([xpolicylab.md](xpolicylab.md)) |
| `hold TASK --output DIR [--level --seed --variant --split --device --frequency]` | zero-action baseline: both arms hold the scene's initial command until the scorer ends the episode ([batch-evaluation.md](batch-evaluation.md#zero-action-baseline-hold)) |
| `teleop R1…R9 --output DIR […]` | replay the real recording of an R task open loop ([real-replay.md](real-replay.md)) |
| `replay SOURCE --output DIR […]` | replay, see the previous section |
| `render EPISODE […]` | offline-rendered still frames and videos ([rendering.md](rendering.md)) |
| `review t2\|measured\|quick\|teleop\|webp EPISODE …` | the T2 review plugin, measured review, quick replay, teleop comparison and WebP previews ([rendering.md](rendering.md)) |
| `review webp SOURCE […]` | convert a video or a frame directory into a size-limited WebP preview ([rendering.md](rendering.md#videos-and-webp)) |
| `assets …` | link, verify, development tree and publishing of asset releases ([assets.md](assets.md); use outside a cluster in [environment.md](environment.md)) |
| `docs [--check]` | refresh the generated blocks in documents (levels and goals in task READMEs, and the task index of [tasks.md](tasks.md)) |

Batch evaluation is not a `sim_exam` subcommand: the seed table, workers, Slurm submission and reports are `python -m scripts.eval.plan`, `worker`, `submit` and `report` ([batch-evaluation.md](batch-evaluation.md#commands)).

## Known physics and contact behaviour

The following are behaviours measured and still true of the current code. Each entry is written as "phenomenon → cause → what to do (source task)".

**Reproducibility**

- **GPU physics is not bit-reproducible across processes**: replaying or rerunning the same scene and actions in another process gives small differences in poses, larger in dynamic, many-contact tasks, and results near a judgement threshold flip → contact generation and solving on the GPU use parallel accumulation with no fixed floating-point order; this project does not aim for bit-reproducibility, `PhysicsEnvironment` does not enable deterministic contact ordering (`deterministic_contacts`), and the local MuJoCo-Warp stepping has no deterministic mode → rely on `summary.json`, and remember that one success is not a success rate, so state the number of seeds and successes; when a replay no longer succeeds, run the policy again instead of loosening the judgement; steel-ball rolling (D3) and bricks slipping in the gripper (P3) amplify the differences until an open-loop replay cannot reproduce the original run (P1, P3, D2, D3, D4).
- **The scene hash changes after the same asset is published from the development tree**: the model path contained `v2/../v1` while the release manifest listed only canonical paths, so the digest lookup missed the file → paths are normalised before the manifest is queried, and the digest record keeps the original reference key of the scene, so the development tree and the release cover the same file (S4).
- **The scene hash varies between machines**: the same scene gets a different `config_hash` on different machines → the rounding of multi-threaded BLAS varies with the thread count, and with it the path and time limit found by SLSQP → numerical optimisation in scene generation is fixed to a single thread (`threadpoolctl`) (M2).
- **Substep jitter of a resting body**: after the P1 roof rests for 3 s its position error is only 0.02 mm, yet the instantaneous velocity cycles with a period of 4 substeps between −7.7 and +3.1 mm/s, and sampling every 0.1 s always falls on the same phase (3.08 mm/s) → the contact solve of MuJoCo-Warp on the GPU leaves a limit cycle of about ±4 µm on resting contacts, with or without the CUDA graph → judge whether a body is at rest by its displacement over a period of time (mean velocity), not by its velocity at one instant; a block that fell into a P2 chamber likewise reads instantaneous velocities of a few to about 20 mm/s (P1, P2).

**Contact force and protective stops**

- **Force spike in a single substep**: with a net gripper force of only about 5 N, the sum of point-by-point contact forces in one substep exceeds 50 N; the angular velocity of a single substep also spikes → the solver's instantaneous impact is spread over many contact points and amplified by point-by-point summation → the protective stop requires the exceedance to last 5 ms; do not treat the value of one substep as lasting a whole sampling interval (M1, S4).
- **Light bodies pressed into fixtures**: a finger pushing down at about 0.04 m/s on an 18 g chess piece presses it 5–12 mm into the board; the finger-mean force over each 0.15 s is only 7–20 N, only isolated single 2 ms substeps exceed 50 N, and there is no stop; after the finger slides off the edge of the tilted piece, the piece pops up at about 1 m/s and rolls off the table → arm position control always reaches the commanded depth (here 9 mm below the contact surface), so how deep the penetration goes is decided by the command, and the contact stiffness only determines how large the force is; MuJoCo soft-contact stiffness has acceleration dimensions (see "Backends"), a light body clamped between the arm and a fixture only experiences a force of about m·k·r (about 1–2 N/mm for 18 g); once the finger leaves, the penetration recovers with the same time constant and ejects the body; the contact force jitters between adjacent substeps, interrupting "5 ms continuously above 50 N". Comparisons replaying the same action stream on frozen code: a convex-hull collider (multi-point contact) only lowers the resting penetration from 0.26 mm to 0.02 mm, raising solimp's dmax from 0.95 to 0.99 does not change the force under pressing, and switching off MuJoCo's refsafe diverges; a 1 ms substep increases the force about 4 times and triggers the stop; at a 0.5 ms substep 827 substeps exceed 50 N yet never 5 ms continuously because of the jitter → a fix needs both a higher contact stiffness of light bodies (a smaller substep) and a stop criterion immune to jitter, both of which change task physics or judgement and are not yet implemented; a body that flies off after being pressed down by a finger is treated as a physics artefact (S1, X-VLA episode).
- **Resting contact repeatedly counted as a penalty**: in a pi0.5 B2 episode, the left arm base touched a seat plate that no longer moved with a contact force below 2 N, yet recorded a `contact` about every 1 s, 25 times in all, using up the penalty; a bottle lightly brushing the wrist during a T3 handover also recorded 4 extra → a contact pair absent in one 1 ms substep was treated as "separated and touched again", resetting both the timing and the "already recorded" state → only 0.1 s without contact counts as separation (`CONTACT_GAP_S`), and the segmentation of hand presses uses the same gap (B2, T3).

**Grasping and slipping**

- **Rolling friction lets a body stand tilted on an edge**: after release, the arch-shaped brick of P1 L3 landed on one edge of a leg end with its long axis 26° off vertical and stayed for 80 s, with its centre of mass only about 0.2 mm from that edge; rerun from the same pose, rolling friction of 6 mm and 0.6 mm did not move it, and 0.1 mm let it fall back to its flat end face within 0.5 s → MuJoCo's rolling friction is a length: the contact resists an overturning moment up to "rolling friction × normal force", and when the centre of mass lies less than this length beyond the supporting edge, gravity cannot topple the body; a pair takes the larger friction coefficient and the larger condim of the two geoms, so a value set for a body also acts between it and the table, shelves and other bodies. The bricks of P1 (up to 6 mm, with leg ends only 9.9 mm wide), the bricks and base plate of P3, the dustpan, broom and debris of T1, the shelf boards and menus of S4, the toys of D2, the bowls of D4, the cups of M2 and the tea-bag labels of T2 were originally set to 2–6 mm to keep bodies from rotating in the gripper → non-spherical bodies and fixtures keep the default 0.1 mm; the rolling resistance needed for grasping is written in the task's `robot_contact.finger_rolling_friction` (P1 6 mm, P3 2 mm, T1, D2, M2 3 mm; S2, D4, T2 already had it) and acts only between finger pads and bodies (body condim 6, pad condim 4, 6 is taken). Spheres (D3, M2, T3) have no edge and keep their own values, representing the rolling resistance of a soft ball. The stud layer part (`studs`) of the P3 bricks keeps 2 mm: the collider has no structure of studs snapping into the underside of the brick above, so when pressed the brick sinks about 1.4 mm into the stud layer and the contact pushes it out on release; with only 0.1 mm the push flips the brick 90°, and the following press hits the lower brick and triggers a protective stop (P3 L3: 3 of 5 seeds succeeded before the change and 1 when only the parts other than the stud layer were given 0.1 mm); the brick body stays at 0.1 mm and bricks do not stand tilted on the table. R1–R9 use imported explicit contact pairs, which are condim 3 or 4 except between finger pad and plate in R5, so rolling friction has no effect (P1; P3, T1, S4, D2, D4, M2, T2).
- **Dynamic slip**: with a grip force of about 7.5 N, one carry plus rotation makes the body slide 15–37 mm between the fingers and turn 6–20°; a static hold does not slip, so a static test alone gives the wrong conclusion → MuJoCo soft contact allows small elastic slip that accumulates step by step under dynamic loads → when investigating, compare the pose of link6 relative to the body (T1).
- **Ratcheting slip-out of a hanging load**: lifting a kettle of about 0.4 kg by pinching the crossbar from above, the bar crept out 11 mm along the finger pad over a 7 cm lift → under the default soft contact, the swinging load makes the fingers open and close slightly and slip step by step → the crossbar uses a hard contact reference `mujoco_solref: [0.005, 1]` (`mujoco_solref_mode: raw`), friction 1.0 and torsional friction 0.02 (T2).
- **Rotation about the pad normal**: during pouring the kettle's tilt lagged the tool by about 10°; a side handle with a long lever arm cannot be poured with one hand → the pouring moment acts about the pad normal, and the torsional friction moment a pad can provide is limited → the contact is given a finite torsional friction (T2).
- **Single-point contact of analytic cylinders**: chess pieces and pen shafts spin about the grip axis; cylindrical goods standing on a shelf board rock back and forth and slowly yaw → the contact of an analytic cylinder has only one point (condim 3 has no torsional friction), and the multi-point convex contact of MuJoCo-Warp handles only boxes and meshes, even with `mujoco_enable_multiccd` on → when torsion resistance is needed, set the asset's `contact_dimension` to 4 (adds torsional friction) or 6 (adds rolling friction) and give a finite `torsional_friction`; a cylinder standing upright uses a collider made of a group of convex hulls generated from the visual mesh, and the shelf board gets a 3 mm rolling-friction length (S1, S4).
- **Grip jitter**: a thin square plate held upright across a 15 mm thickness jitters between the fingers at about 20 rad/s; a tea-bag tag jitters at tens of rad/s under the combination of the `cg` solver, impratio 1 and raw `solref`. Neither is ever judged held → the contact solve between thin parts and finger pads is unstable, and the relative velocity exceeds the 0.01 m/s threshold of `held_by` → the tag uses the `newton` solver, 40 iterations and impratio 1000 (P1, T2).
- **Flickering grasp judgement**: while rotating, stick-slipping or when a brush pushes debris, `held_by` fails briefly → the relative-velocity threshold is only 0.01 m/s, and ordinary contact jitter crosses it → judging "released" requires the grip pressure to disappear for a sustained time, not in a single frame (P4, T1).

**Solver and contact generation**

- **Resting bounce under MuJoCo native contacts**: cups and bowls nobody touches keep bouncing 7–170 mm at certain table positions (x ≈ 0.36 m) and are still when moved 2 cm; raising `nconmax` does not help → MuJoCo's native box-versus-convex-hull contact is unstable at these positions → use the Newton collision pipeline (`mujoco_native_contacts: false`) (M1).
- **Broad-phase candidate capacity insufficient**: `ncollision` of a complex contact scene exceeds the candidate buffer capacity → the current kernel truncates at capacity, and candidates beyond it are dropped, which more solver iterations cannot recover → leave margin in `mujoco_nconmax` from the measured peak, at most 16384 (the size of Newton's contact buffer `rigid_contact_max`); when investigating, compare `d.ncollision` with `d.naconmax` after the broad phase, and keep the actual inputs from just before and after the capacity shortfall (D1, M2).
- **Resting drift under the `cg` solver**: with a tool held in both hands, untouched light debris slowly drifts several centimetres; 30 iterations are worse → the `cg` solver does not converge sufficiently under this load → use `mujoco_solver: newton` with 100 iterations (T1).
- **Soft-body substep too large**: a soft tea bag produced non-finite contact forces at a 2 ms substep → the coupling of XPBD soft bodies and rigid bodies is unstable at large steps → T2 uses a 0.5 ms substep; with non-finite contact forces the environment raises an error rather than continuing with a wrong state (T2).
- **Concave mesh filled in by its convex hull**: a stud stops at the mouth of the threaded hole, with contact points where the hole should be empty → the `mujoco` profile turns on `mujoco_native_contacts` by default, and MuJoCo native contacts replace mesh parts with convex hulls, plugging the hole; the same model under the Newton collision pipeline lets the stud enter the hole → tasks that need concave contact set `mujoco_native_contacts` and `mujoco_enable_multiccd` to `null` in `task.yaml` and give the part an `sdf` field (B2).
- **A position-controlled arm cannot press "lightly"**: when a stud is clamped and pressed while being turned, it is pushed crooked and squeezed out from between the fingers, while the stud-to-seat contact force read at 10 Hz is close to 0 most of the time → the arm stiffness is high, so 0.1 mm more descent of the tool raises the pressure to the limit of the grip friction (about 10 N), the contact jitters between stick and slip, an instantaneous reading does not represent the mean pressure, and force control based on it would keep pushing down → a small, steady axial force cannot be obtained from arm position control; the contact reading is not a usable force signal at this stiffness (B2).

**Fluids**

- **Fluid contact buffer overflow**: after pouring, water leaks through the container wall, and only when the receiving cup already holds water; the leaked samples are always the batch with the largest indices → the soft-contact buffer of the collision pipeline that only fluids take part in silently overflows: Newton's default 10 mm contact margin produces about 17 contacts per sample in a teacup made of 251 convex hulls, and overflowing contacts are dropped in thread order → the Solver sets the margin to one sample size and the capacity to max(16384, 16 × number of samples) (`fluid_contact_settings`); when water leaks, first look at the `peak` and `capacity` of `fluid_diagnostics.contacts` in the mechanism snapshot (there is a warning on overflow) and at `shell_crossings_stopped`, before suspecting the pouring logic; in tests, let the receiving container already hold water (T2).
- **Samples pass through a zero-thickness water shell**: when sloshing water presses into the kettle's bottom corner, or when the kettle is put back on the table, samples one by one pass through the zero-thickness water shell and fall outside the kettle → within a single fluid step the path of a sample crosses the shell surface before contact can stop it → the Solver's `SphRigidCoupler.resolve_crossings` ray-casts the path of every sample after each fluid step, stops the crossing samples on their original side and returns the impulse to the container, with the count in `shell_crossings_stopped` (T2).
- **Water samples jitter against the wall and gain kinetic energy**: in a resting D1 conical flask the RMS velocity of the wall-adjacent samples stays at 1.6 cm/s, the kinetic energy grows slowly, and some samples are always at the velocity cap → the spring-damper between sample and wall (100 N/m, 0.02 N·s/m) is integrated explicitly: for a 2 mm sample of 8 mg and a 0.5 ms fluid step k·dt²/m = 3.1 and c·dt/m = 1.2, so a resting single sample is amplified about 2.5 times per step and held only by clamping → the Solver solves the same spring-damper with backward Euler, keeping stiffness, damping and the impulse cap; a single resting sample settles within 0.2 s, the resting RMS of D1 drops to 1.2 cm/s and the kinetic energy no longer grows (D1, T2).
- **The layer of water at the wall still flows slowly along it**: with the T2 kettle at rest the RMS is about 5 mm/s, and 99% of the kinetic energy is within one sample of the water shell, along the wall → the pressure solve has no wall samples, so the density near the wall is low → not fixed; adding Coulomb friction to the water shell does not remove it and reduces the outflow of a 40° pour of 3 s from the T2 kettle by a third (μ = 0.1) to six tenths (μ = 0.3), so the water shell stays frictionless (T2, D1).
- **Spilled water keeps sliding on the table**: water spilled from a tipped conical flask still slides at 0.35 m/s after 4 s and spreads over 1 m, looking like loose sand → the friction of fluid contact was fixed at 0, and single-layer water samples have no neighbours, so SPH viscosity has no effect → fluid contact now uses each shape's own friction coefficient (`SphRigidCouplingParams(friction=None)`): the water shell declares 0 and pouring is unchanged; the table and mats follow their materials, and spilled water is at 0.02 m/s after 2 s and stays within 0.1 m (D1, T2).
- **The viscosity coefficient is used as kinematic viscosity**: `sph_viscosity` is multiplied by m_j/ρ_j in the Monaghan viscosity term and has units of m²/s, so 0.001 is about 1000 times that of water (1e-6 m²/s for water); the sloshing in the T2 kettle decays by about six tenths every half period (damping ratio about 0.3, against about 0.01 for real water), so the water's sloshing is overdamped, not underdamped → this coefficient also carries the numerical viscosity needed by 2–3 mm samples, and changing it would change every pour, so it was not changed (D1, T2).
- **The walls of imported glassware are not closed**: a textured mesh duplicates vertices along UV seams, and signed mesh queries see an open wall → vertices at the same position were not welded → the `triangle_mesh` part used as a water collision shell welds vertices by position when the model is built, leaving the textured appearance unchanged (D1).
- **SPH method and step size**: WCSPH needs a 0.05 ms fluid step to hold the density; IISPH keeps the density error within 0.1 % at a 0.5 ms step → the implicit pressure solve of IISPH allows large steps → D1 uses DFSPH (0.5 ms, a fixed 4 density projections and 2 divergence projections; the fixed budget does not guarantee density convergence) and keeps 2 mm water samples; T2 L3 uses IISPH (0.5 ms, a fixed 6 iterations so that it fits into the CUDA graph) (D1, T2).

**Performance**

- **Sparse PCG gets slower after clustering**: the non-zero fraction of the Hessian is very low, yet the number of linear iterations still grows markedly with grasping and debris clustering → a preconditioner blocked per independent mechanism tree misses strong contact coupling, and a sparse matrix does not guarantee a good condition number → with the outer Newton iteration, physics step and judgement unchanged, an experimental adapter in the solver preconditions with strongly coupled tree pairs, checking the true residual and the number of fallbacks; compare the full trajectory time with the actions and controller nodes fixed. Whether to adopt it still needs multi-seed validation, and the speed-up of a single linear system cannot be used to infer the gain over a whole task (T1).
- **Kernel launch overhead per substep**: at a 1 ms substep the kernel launch overhead of MuJoCo-Warp dominates; the XPBD tea bag launches about 600 kernels per 0.5 ms substep → every substep launches kernels one by one from the host → the `mujoco` profile (and T2, which uses no profile) sets `cuda_graph_per_substep: true`, replaying one CUDA graph per substep and returning to the host between substeps to call the mechanism hooks. Warp's hash grid is not rebuilt correctly during graph replay, so the SPH grid is rebuilt by the host before each replay; the snap-fit updates its weld and filter arrays in place, and replay remains valid (P3, T2, P1, S1, P2, D1).
- **A policy episode fails with a CUDA graph error before the first action**: in XPolicyLab evaluation every T2 L3 episode reported `Graph creation error: Warp CUDA error 1: invalid argument` (`wp_cuda_graph_create_exec`) at 0 s, while `hold` ran; the same scene also ran when actions were executed without taking observations → the graph is recorded when the environment is built and Warp instantiates it only at the first replay; in between, the policy observes first, and after the first camera render (Vulkan interop) has used the device, `cudaGraphInstantiateWithFlags` returns `cudaErrorInvalidValue` → the solver instantiates the graph immediately after recording it (`NewtonWorld.capture_cuda_graph`), after which rendering and replay can alternate freely (T2).

**Drops**

- **A body that falls off the table makes the episode error**: a chess piece fell off the table at 7.45 s and free-fell for 44 s to z ≈ −9.4 km at 430 m/s, and at 51.2 s the solver raised `SimulationDivergedError` (angular velocity out of range); `summary.json` carried the error, and batch evaluation recorded the attempt as an error and retried it, although the drop had been judged at 7.45 s and the result should have been a valid failure → the scene has no floor, so the solver's divergence bounds (position 1e4 m, velocity 1e3 m/s, angular velocity 1e3 rad/s) are sooner or later crossed; 7 tasks with a room background have a floor, the other 11 do not → the shared workstation gets a collision-only ground that cameras cannot see ([robot.md](robot.md#workbench)), coinciding with the floor of the room background (S1).

**Sampling**

- **10 Hz sampling misses fast events**: a ball passing an exit happens between two samples, and a single-frame judgement misses it → scoring samples every 0.1 s → the predicate uses a swept-crossing test between two adjacent samples (D3); contact incidents and drops are recorded per substep anyway.

**Time limits**

- **Non-integer time limits**: when a dynamic time limit is not an integer multiple of the substep, the physics may have no complete substep left to advance while the scorer still waits for the original deadline → stepping and scoring used rounded and raw times respectively, and scoring ignored a final observation shorter than 0.1 s → both ends share the same floored count of remaining substeps and evaluate the last permitted physical state; the time limit is not extended and the success criteria are unchanged (M2).
