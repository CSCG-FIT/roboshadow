# R4 Real replay: Stack Cups

A simulation task rebuilt from one teleoperation recording on the real dual-Piper workstation (`stack_cups`, 51.2 s): three identical cups stand in a row. The operator puts the right cup into the middle cup, then stacks the left cup on top. The task is not part of the benchmark (`benchmark: false`); its only capability tag is `real_replay`.

## Overview

- R1–R9 share one import, coordinate alignment, scene construction, scoring and recorded-command replay. The principles and known differences are in [docs/real-replay.md](../../../docs/real-replay.md); this page covers only what is specific to R4.
- There is one randomised setting. The three cups are scattered independently in the region in front of the two arms around the recorded row of cups, with horizontal yaw covering 360°. The recorded initial state and its full replay are stored separately as a real2sim alignment baseline and are not part of the task difficulty.
- The goal is the arrangement the operator had reached when the recording ended, judged by the relative positions of the objects (stacking, insertion, placing into a container); see "Goals and scoring".

## Scene and objects

| Object | Bounding box | Mass | Collision bodies | Source |
|---|---|---|---|---|
| `cup_left` | 74 × 74 × 93 mm | 71.9 g | 449 | object of the same name in `scene_cups_v3.xml` |
| `cup_center` | 74 × 74 × 93 mm | 71.9 g | 449 | object of the same name in `scene_cups_v3.xml` |
| `cup_right` | 74 × 74 × 93 mm | 71.9 g | 449 | object of the same name in `scene_cups_v3.xml` |

- The objects, initial poses, arm bases and recorded joint commands come from the asset `tasks/r4/real-replay-v1/` (provided by the published asset release).
- The collision bodies correspond one-to-one to the model reconstructed from the source recording: meshes use their convex hulls, boxes, spheres, cylinders and capsules keep their analytic shapes; mass, centre of mass, inertia and each collision body's friction coefficients are copied as they are.
- Table: only one wooden table, with the top surface at the height reconstructed from the recording; no support plate is stacked on it. The arms, cameras and objects keep the package's relative calibration.
- Arms: the arm bases, calibrated joint frames and limits, V100 housing and per-part collision geometry are all exported from the final MJCF into `tasks/r4/real-replay-v1/robot/`. The older gripper model that only extended the travel is not used.
- Initial state: the source arm joint positions, bases and camera calibration are kept; arm and object velocities are zeroed. Object XY and yaw are sampled independently, and the resting height is computed from the full collision geometry. The exact recorded dynamic initial state is stored in a separate baseline archive.

## Setting

<!-- generated:setting begin -->
| Setting | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|
| Random tabletop layout | 10 mm | 10° | 150 s | 120 s | static | 1 ms | 0.5 |

One goal, set by the scene itself; there are no variants.
<!-- generated:setting end -->

Each seed produces one scattered layout, and relative goals follow their reference objects. The single setting uses the strictest earlier judgement of 10 mm / 10°; the original container regions and checkpoints are kept, and the time limit is described in [real-replay.md](../../../docs/real-replay.md#time-limits). Results of the earlier graded levels are not success rates of the current task.

## Goals and scoring

<!-- generated:goals begin -->
**Random tabletop layout**: 1 goal variant (seed 0, test split)

- Variant 0 (`recorded`): Nest the three identical cups into one upright stack, naming them left, middle and right as the top camera sees them at the start: put the right cup into the left cup, then the middle cup into the right one on top, each sunk into the cup below with its opening up and within 10 mm of the stack's axis, and let go.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `place_cup_right` | 0.5 | `real_placed` | — | — |
| `place_cup_left` | 0.5 | `real_placed` | — | — |

Additional success conditions: `real_all_placed`; quality metric: `real_targets`.
<!-- generated:goals end -->

Each checkpoint `place_<object>` uses the task predicate `real_placed` (`sim_exam/tasks/common/real_replay.py`):

| Target | Criterion |
|---|---|
| cup_right | Nested into `cup_center`, opening up |
| cup_left | Nested into `cup_right` (on top of the stack), opening up |

The "left, middle, right" in the instruction is the left-to-right order of the three cups in the top-camera image at the start (placeholders such as `{side[cup_right]}`, see [task-config](../../../docs/task-config.md#layout-parameters)), not the object names. When `cup_right` starts at the far left of the image, the instruction says "put the left cup into ...". The left side of the top-camera image is the left-arm side. The criterion is still per object, as in the table above.

- Position: the cup's position in the frame of the cup it is nested into is compared with the relative position in the recorded final state (`axial_m`): its horizontal distance from that cup's axis must not exceed the level position tolerance of 10 mm, and its depth along the axis may differ from the recording by at most 20 mm.
- Orientation: `tilt` compares only which face points up and ignores rotation about the vertical axis; `pose` compares the full orientation; `none` does not compare.
- The objects must have been released. Success also requires all targets to be satisfied at once (success condition `real_all_placed`); the quality metric `real_targets` is the tolerance-kernel mean of the normalised errors of the targets.

## Randomisation and splits

- The seed determines the independent XY / yaw of every object, see `layout.initialization`. The centre of each cup is sampled in X=0.15–0.45 m, Y=−0.30–0.35 m (`bodies.*.centre_xy_m`; in the recording the three cups stand at X≈0.25 m, Y=−0.14–0.26 m). The full projected boundary must still lie inside the workspace X=0.04–0.60 m, Y=−0.45–0.50 m, objects keep a 3 mm gap from each other, and they avoid the initial arms and the base plate. Each object rests on its own stable face; interpenetration and hovering are not allowed. The horizontal distance from the centre to at least one arm base is at most 0.58 m, and the full bounding boundary must fall inside the calibrated top-camera image (1920 × 1080, with distortion) at least 12 px from its edge. These conditions only screen the workspace; full grasp poses and paths are not guaranteed. Sampling is bounded and fails with an error; the result is recorded in `config.randomization.initial_objects`.
- There is no difference between train and test: all objects are in the `fixture` asset pool, so both splits give the same scene.

## Design notes

- **Naming the cups.** An instruction that says "right cup into middle cup" using the recorded object names does not match the image: the three cups look identical and are scattered independently, so names are unrelated to positions, and only a small fraction of random layouts happen to put the cups in name order from left to right. The instruction therefore names the cups by their left-to-right order in the image at the start; layout and criterion are unchanged (R4).
- **Axial tolerance and depth.** The instruction only asks for the cup to be "within 10 mm of the stack's axis". A criterion that compared the full 3-D distance with 10 mm, with the top cup referenced to `cup_center`, was too strict: a cup released about 1.5 mm off axis catches on the inner lip of the cup below and rests about 7.7 mm higher than fully seated; when both layers sit high, the top cup differs from `cup_center` by 15.2 mm, so a stack with all three cups nested, less than 5 mm off axis, opening up and released could still be judged a failure. The top cup is therefore referenced to the cup it is nested into (`cup_right`), so the lower layer's depth is not counted twice; 10 mm covers only the off-axis distance, and the depth gets its own 20 mm tolerance (`axial_m`, still well inside the cup below), and the instruction adds "sunk into the cup below" (R4).
- **Cup region.** When the cups are scattered over the whole table, there are layouts where the cups are far apart (more than about 0.56 m), close to the bases (X < 0.15 m) or far out (X > 0.45 m), where few reachable grasp poses and placement paths exist. The centre of each cup is therefore sampled in the box X=0.15–0.45 m, Y=−0.30–0.35 m; criterion and time limit are unchanged (R4).

The workstation, the V100 contact model, relative goals and the source input clock are shared, see the [real2sim notes](../../../docs/real-replay.md#scene). The lower surface of the base plate is textured like wood; the extent of the wooden table and the approximate boundary of the unmeasured rig are described there.

```bash
python -m sim_exam teleop R4 --device cuda:0 --output data/runs/r4-teleop
```

`teleop` replays the recorded commands open loop; differences between that replay and policy evaluation are described in [Replay and comparison](../../../docs/real-replay.md#replay-and-comparison).

## Assets and regeneration

```bash
python -m sim_exam assets dev --writable tasks/r4/real-replay-v1
# The R2-R9 base assets ship with the published asset release (tasks/r*/real-replay-v1/)
```

`PACKAGE` is the read-only unpacked replay-package directory (containing `tasks.json`) and `CAPTURES` is a separate output directory for the source captures. Each recording is captured in a fresh process, for example as a cluster job; the import reads only verified captures. After changes, publish a new version as described in [assets.md](../../../docs/assets.md).
