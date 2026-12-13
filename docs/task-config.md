# Task configuration: task.yaml and scene snapshots

Each task directory `sim_exam/tasks/<id>/` consists of three parts:

| File | Nature | Contents |
|---|---|---|
| `task.yaml` | hand-written | level table, physics settings, layout parameters: the data that describes what the task "is" |
| `*.py` | hand-written | `build()` scene generation, randomisation, geometry, mechanisms, predicates and scoring |
| `scenes/*.yaml` | generated, read-only | expanded initial-scene snapshots at seed 0, covering every valid setting × goal variant × train/test |

`task.yaml` is read and validated by `sim_exam/tasks/config.py`. `example/` is the smallest complete example and the template for new tasks.

## task.yaml fields

```yaml
id: P3
source_id: B3          # optional: the ID before renumbering, used only for random streams and published asset names (see below)
name: Snap-Fit Assembly
capabilities: [precision, long_horizon]
benchmark: false          # optional; only example sets false (not counted in the benchmark)

physics: {...}            # physics settings shared by all levels (see below)
params: {...}             # remaining level parameters shared by all levels
layout: {...}             # layout parameters shared by all levels

levels:
  1:
    label: Duplo · two bricks stacked
    tolerance_m: 0.004    # position tolerance
    tolerance_deg: 5      # orientation tolerance; tolerance_rad may be written instead, but not both
    timeout_s: 60
    bonus_s: 30.0
    time_mode: static     # optional: static (default) | dynamic
    substep_ms: 1.0       # optional, default 2.0
    max_retry: 4          # optional, default 4
    quality_weight: 0.5   # optional, default 0.5
    goal_mode: rule_objective  # optional: reference_variants (default) | rule_objective | scene_objective
    physics: {...}        # optional, overrides the task-level physics
    params: {...}         # optional, remaining level parameters, e.g. snap_force_n of P3
    layout: {...}         # optional, merged with the task-level layout
```

A task must choose exactly one of `levels` and `setting`. A graded task defines the integer keys `1`, `2`, `3` of `levels` completely; a task without levels uses one named setting:

```yaml
setting:
  name: Random tabletop layout
  tolerance_m: 0.003
  tolerance_deg: 2
  timeout_s: 150
  bonus_s: 75.0
  params: {...}          # optional, merged with the task-level params
  layout: {...}          # optional, merged with the task-level layout
```

`setting` uses a non-empty `name`, and its other fields are the same as for a single level; it cannot contain `label` or nest `levels`. Dropping levels does not change tolerances, scoring or the time budget, which the setting still declares explicitly. R1–R9 use this single-setting form; the earlier fixed real-robot initial state with command replay is not offered as an option in the current tasks.

- The level fields correspond to `sim_exam.tasks.Level` and are written into `Scene.config` when the scene is generated, where `tolerance`, `limits`, `params` and so on enter `config_hash`. A single setting uses the sole key `1` inside the generic scene interface and carries `single_setting: true`; this is a storage and calling convention, and task listings, documents and batch episode names do not show it as L1. Requesting level 2 or 3 of such a task is rejected.
- `tolerance_deg` is converted to radians with `numpy.deg2rad`.
- Validation rejects the presence of both modes, unknown fields, a missing level or setting name, conflicting tolerance notations, and numbers that YAML treats as text (see "Number notation" below).

## Physics: profile plus overrides

`sim_exam/core/physics_profiles.yaml` defines the shared profiles; at present there is only `rigid`:

```yaml
rigid:
  physics_solver: rigid
  contact_damping: 1000
  enable_multiccd: true
  rigid_native_contacts: true
  cuda_graph_per_substep: true
```

The parameters of a setting are layered in this order: profile → task-level `physics` → the setting's `physics` → task-level `params` → the setting's `params` → values derived in code. `levels` and `setting` use the same merge. Derived values are computed by `config.definition(..., derive=...)`; for example P3 computes `clutch_preload_n` from `hold_force_n`.

- Nested mappings are merged level by level, other values are replaced directly, and writing `null` deletes the key. For example P3 turns off the profile's native contacts with `rigid_native_contacts: null`.
- The merged result is `Scene.config["params"]`, which `core/physics.py` reads. `robot_contact` is copied onto both arms by `core/station.py`; the joint drives (gains, torque limits) belong to the real-robot record `real-rig.json` and tasks cannot change them.
- A task whose settings differ too much from the shared profile (such as T2 with `rigid_xpbd`) may omit `profile` and list all keys directly.

Commonly used keys:

| Key | Purpose |
|---|---|
| `physics_solver` | backend: `rigid`, `rigid_sph` (adds fluid), `rigid_xpbd` (adds soft bodies), `rigid_xpbd_sph`, `xpbd` |
| `contact_damping`, `contact_stiffness` | contact damping and stiffness parameters of task body shapes; rigid-family backends convert them to solref, so they are not N·s/m and N/m ([architecture.md](architecture.md#backends)) |
| `constraint_solver`, `solver_iterations`, `impratio`, `njmax` | rigid-body constraint solver settings |
| `enable_multiccd`, `rigid_native_contacts` | rigid-body collision-detection mode |
| `cuda_graph_per_substep` | execute each substep with a CUDA graph (already on in the `rigid` profile) |
| `robot_contact` | arm contact stiffness, damping and gap, and the sliding, rolling and torsional friction of the fingertips; `finger_priority` gives the fingertip shapes a higher contact priority so that contact uses only the fingertip's friction rather than the larger of the two (R1–R9, see [real-replay.md](real-replay.md#fingertip-friction)) |
| `sph_*` | fluid parameters (density, viscosity, time step, solver method and so on) |

Changing a profile changes the physics of every task that uses it, so all of those tasks have to be re-evaluated. Change a profile only when all tasks really should change; otherwise write the change in the task's own overrides.

## Layout parameters

The content of `layout` is defined by the task; `build()` reads it through `config.level_layout(CONFIG, level)`, which returns the task-level layout merged with the current setting (the internal key of a single setting is `1`). The principles:

- **Put in layout**: positions of bodies and fixtures, sizes chosen by design, counts, colours and categories, build templates, placements, randomisation ranges, speeds, rotation rates and times of mechanisms, instruction text templates (with `{placeholders}`), and the camera positions of reference images.
- **Keep in Python**: the geometry of real objects and asset handling, asset file paths and versions, appearance materials, algorithms, internal thresholds of predicates and scoring, values derived from the configuration, and pure implementation details (tiny quantities, iteration counts).

Key names carry a unit suffix: `_m`, `_mm`, `_deg`, `_rad`, `_s`, `_ms`, `_n`, `_kg`, `_rpm`, `_mps`.

The instruction template of an R task can use `{side[body]}` to refer to a body by its starting position: for two or three bodies, ordered left to right by the column of the bounding-box centre in the top camera image, it is replaced by `left`, (`middle`,) `right` in turn. The three cups of R4 look the same and are scattered, so the instruction reads `Stack the {side[cup_right]} cup into the {side[cup_center]} cup, …`. This changes only the instruction, not the layout, the `scene_hash` or the judgement.

The `layout.initialization.groups` of an R task can declare source assembly groups, for example `[{anchor: peg1, members: [blue, red, black]}]` to keep the complete source tower of the Tower of Hanoi. The anchor of a group is sampled randomly, and the members follow it with the complete relative transform of the imported source scene; real supporting contact inside a group is not subject to the minimum gap between groups. Each member must still pass the full table-boundary, original-camera, arm and base-plate checks, and the groups keep the configured gap. A task without `groups` keeps independent sampling and its random stream is unchanged. The initialisation transform is used only when the scene is built; rewriting body poses from it at run time is forbidden.

`layout.initialization.row` arranges all sampling units (group anchors and bodies not in a group) in a row, for example R8's `{order: [peg1, peg2, peg3], centre_xy_m: [[0.16, 0.02], [0.24, 0.11]], gap_m: [0.12, 0.16], heading_deg: [-15.0, 15.0], image_gap_px: 0.0}`: `order` is the left-to-right order in the top camera image, and heading 0 is the direction of the image x axis on the table; each draw takes the row centre (the midpoint of the two end units), the heading, the gap of each adjacent pair and each unit's own `yaw_deg`, and the projections of the full bounding boxes of adjacent units along the image x axis are at least `image_gap_px` apart. The other checks are the same as for independent sampling, and the drawn row is recorded in `config.randomization.initialization_row`.

The goal of an R task can also carry `recorded_relative_to`: the relative pose is taken from the pose relative to this body in the recorded end state, and the judgement stays in the frame of `relative_to`; the CADs of the two must be identical. R8 uses it to judge the operator's final tower, stacked on the middle peg, as if on the right peg.

Several more keys make a goal require only what is visible in the image ([real-replay.md](real-replay.md#scoring)):

- `point_m`: judge this point in the body's own frame instead of the origin; the `within_m` box and the position tolerance both apply to this point. R2 uses the midpoint of the cylinder axis `[0, 0, 0.0152]`.
- `reference_turns: n`: when the reference body looks the same after turning 360/n degrees about its own z axis, the recorded relative pose counts after any integer multiple of that turn, and the one with the least error is taken; requires `relative_to`. R1 and R3 use 2.
- `region_center_m`: the centre of the `within_m` box in the reference body's frame, used only for the judgement; unlike `center_m`, it does not also change the recorded position. R2 uses it to put the cylinder's box at the centre of the arch's top face.
- `axial_m`: when the body lies on the reference body's own z axis, split the position tolerance: the level's position tolerance governs only the horizontal distance to this axis, and `axial_m` governs the depth deviation along the axis; requires `relative_to` and cannot be used together with `within_m`. R4 uses 0.02, since a few millimetres of depth difference are not visible in stacked cups.
- `rim_m: [radius, height]`: judge the lowest point, in the reference body's frame, of the circle on the body's own z axis (at the given height and radius in the body frame) instead of the origin: for a disc standing on its edge, the point resting on the support; cannot be used together with `point_m`; the `within_m` box and the position tolerance both apply to this point. R5 uses the plate's rolled rim `[0.095, 0.0217]`.
- `rotation: upright`: constrain only the angle by which the body's own axis deviates from the reference's vertical, not which way it leans or how far it is turned about its own axis; the limit is `upright_deg`, and the level's orientation tolerance is used when it is not given. R5 uses 20°.

An R task with independent sampling can also narrow the range of an individual body with `layout.initialization.bodies`, for example R5's `{rack: {centre_xy_m: [[0.26, 0.14], [0.36, 0.30]], yaw_deg: [-30.0, 10.0]}}`: `centre_xy_m` is the XY box of the body origin (the full projection must still lie inside `workspace_xy_m`), and `yaw_deg` replaces the shared heading range. Bodies without an entry keep the shared range, and the random numbers drawn are the same as without this key; it cannot be combined with `groups` or `row`.

## Number notation

- The task reader follows YAML 1.1 and reads `5e-05` (without a decimal point) as a string; it must be written `5.0e-05`. This is checked on load and reported as an error; the task reader's own number-parsing rules are not affected by third-party libraries such as cuRobo changing the global YAML reader.
- `30` and `30.0` differ in JSON and change the hashes. Write integers as integers and floats as floats, consistent with their meaning in code.
- Changing a random range or a candidate set changes the scenes in that dimension. Layout, appearance, goals and dynamic processes each use an independent random stream, so that sampling one colour does not shift body positions.

## Reproducible sampling

All 18 graded benchmark tasks use `stream(seed, task, level, channel)` from `tasks/common/randomization.py` to build separate random streams for layout, appearance, goal and dynamic process: the task name, level and channel name are encoded with SHA256 and initialise a NumPy random stream together with the seed; Python's per-process random hash is not used. The task name is the `source_id` of `task.yaml` (or `id` when there is none): the 17 tasks renumbered after RS-Exam record their earlier ID here, and the published asset directory (`tasks/<earlier ID>/`) and the goal-card file names of P1 use it too, so the renumbering changed no scene (`scene_hash`); `config_hash` changes only through `config.id`. The same code and asset version, seed, setting, split and goal variant always give the same problem. Design conventions for graded tasks: L2 keeps at least the L1 spatial domain of the same width and the swap of left and right roles; the left/right roles are written into the configuration, and cards, goals, brackets, the initial cable state and the full dynamic plan are updated together with the layout; failed constrained sampling is an explicit error. The independent random initialisation of the single settings of R1–R9 is described in [real-replay.md](real-replay.md).

Candidate positions, perturbation ranges, templates and problem-bank parameters are written in the task configuration. Lightweight layouts and lists are sampled online, while heavier mazes, defect models, glyphs and photo sources of cards are prepared in advance by generators in the development tree. Constrained sampling has an attempt limit and reports an explicit error when the checks fail, never falling back to a fixed old scene. A task saves the sampling result in `config.randomization`; positions are also written into bodies, goals into `goals`, and the full dynamic plan that affects physics into `mechanisms`, so each is covered by one of the existing three hashes.

Image-card recipes are stored in the scene dictionary. Text, icons and geometric primitives come from the current goal, and table cards and reference images use the same content; the CPU drawing and caching interface is in [rendering.md](rendering.md#dynamic-image-cards). The scene snapshot lists the randomisation choices, for easy review of the default problem at seed 0.

## Scene snapshots

```bash
python -m sim_exam scene show P3 --level 1 --variant 0 --split test
```

```bash
python -m sim_exam scene export P3
```

```bash
python -m sim_exam scene export --check
```

- `show` prints the scene for any level, variant, seed and split, and writes no file.
- A single setting needs no `--level`, for example `python -m sim_exam scene show R8 --seed 7`. Its snapshots are named `scene-v0-test.yaml` and so on; graded tasks keep `L1-v0-test.yaml` and so on. READMEs use the generated blocks `generated:setting` and `generated:levels` respectively.
- `export` rewrites `scenes/*.yaml`, processing all tasks when given no argument; with `--check` it only reports stale files.
- `tests/architecture/test_architecture.py` checks that the snapshots are current, so any change to a task shows up as a snapshot diff in a PR.

A snapshot contains: the instruction, time limit, tolerances, level parameters and control settings; the arms (URDF is the collision model, initial joints, gains and contacts); the cameras; the task bodies (asset, pose xyz + rpy°, mass, tags and asset highlights); regions; mechanisms; the goal of the current variant (target poses, checkpoints and weights, success conditions, quality); and the three hashes. The workstation and the room background are identical for all tasks, so the snapshot records only their counts. Numbers use 4 decimals and orientations 2.

## The three hashes

| Hash | Covers |
|---|---|
| `scene_hash` | asset definitions, bodies, arms, regions, mechanisms, and `asset_files`: the sha256 of every asset file the scene references (including meshes referenced by the URDF) |
| `goal_hash` | the selected goal: target poses, checkpoints, success conditions and instruction |
| `config_hash` | the level configuration: tolerances, time limits, physics parameters and control settings |

The sha256 of a published asset release comes directly from the release's `MANIFEST.json`, while files in the development tree are hashed on the spot. `replay` uses `scene_hash` to decide whether an old episode can still be replayed with the current code. The full rules are in [architecture.md](architecture.md#the-three-hashes).

## Modifying a task

1. Edit `task.yaml` (or the code).
2. Run `python -m sim_exam scene export <ID>` and review the diff of `scenes/*.yaml` to confirm that the changes are as expected and nothing unexpected happened.
3. Run the tests of the task.
4. For levels whose `scene_hash` changed, old episodes can no longer be replayed: rerun the evaluation with several seeds on a GPU and compare the success rate with that before the change.
5. If an asset has to change, change it in the development tree first, then publish a new version (`python -m sim_exam assets dev`, `python -m sim_exam assets publish`).

To add a task, copy `example/`, rewrite its `task.yaml` and `build()`, and add the module name to `_MODULES` in `sim_exam/tasks/__init__.py`.
