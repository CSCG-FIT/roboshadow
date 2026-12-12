# R3 Real replay: Three-Block Build

A simulation task rebuilt from one teleoperation recording on the real dual-Piper workstation (`build_both`, 54.4 s): a flat bar, an arch and a triangular block. The operator first straightens the bar, then puts the arch on the bar, and finally puts the triangle on top of the arch. The task is not part of the benchmark (`benchmark: false`); its only capability tag is `real_replay`.

## Overview

- R1–R9 share one import, coordinate alignment, scene construction, scoring and recorded-command replay. The principles and known differences are in [docs/real-replay.md](../../../docs/real-replay.md); this page covers only what is specific to R3.
- There is one randomised setting. Each object is scattered independently over the tabletop workspace, with horizontal yaw covering 360°. The recorded initial state and its full replay are stored separately as a real2sim alignment baseline and are not part of the task difficulty.
- The goal is the arrangement the operator had reached when the recording ended, judged by the relative positions of the objects (stacking, insertion, placing into a container); see "Goals and scoring".

## Scene and objects

| Object | Bounding box | Mass | Collision bodies | Source |
|---|---|---|---|---|
| `triangle` | 60 × 30 × 30 mm | 16.2 g | 1 | object of the same name in `scene_locked.xml` |
| `arch` | 60 × 30 × 30 mm | 21.1 g | 8 | object of the same name in `scene_locked.xml` |
| `bar` | 60 × 30 × 15 mm | 16.1 g | 1 | object of the same name in `scene_locked.xml` |

- The objects, initial poses, arm bases and recorded joint commands come from the asset `tasks/r3/real-replay-v1/` (provided by the published asset release).
- The collision bodies correspond one-to-one to the model reconstructed from the source recording: meshes use their convex hulls, boxes, spheres, cylinders and capsules keep their analytic shapes; mass, centre of mass, inertia and each collision body's friction coefficients are copied as they are.
- Table: only one wooden table, with the top surface at the height reconstructed from the recording; no support plate is stacked on it. The arms, cameras and objects keep the package's relative calibration.
- Arms: the arm bases, calibrated joint frames and limits, V100 housing and per-part collision geometry are all exported from the final MJCF into `tasks/r3/real-replay-v1/robot/`. The older gripper model that only extended the travel is not used.
- Initial state: the source arm joint positions, bases and camera calibration are kept; arm and object velocities are zeroed. Object XY and yaw are sampled independently, and the resting height is computed from the full collision geometry. The exact recorded dynamic initial state is stored in a separate baseline archive.

## Setting

<!-- generated:setting begin -->
| Setting | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|
| Random tabletop layout | 10 mm | 10° | 160 s | 128 s | static | 1 ms | 0.5 |

One goal, set by the scene itself; there are no variants.
<!-- generated:setting end -->

Each seed produces one scattered layout, and relative goals follow their reference objects. The single setting uses the strictest earlier judgement of 10 mm / 10°; the original container regions and checkpoints are kept, and the time limit is described in [real-replay.md](../../../docs/real-replay.md#time-limits). Results of the earlier graded levels are not success rates of the current task.

## Goals and scoring

<!-- generated:goals begin -->
**Random tabletop layout**: 1 goal variant (seed 0, test split)

- Variant 0 (`recorded`): Build the tower: put the arch on the middle of the flat bar, opening down, and the triangle on the middle of the arch, ridge up, each within 10 mm of its place, and let go.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `place_arch` | 0.5 | `real_placed` | — | — |
| `place_triangle` | 0.5 | `real_placed` | — | — |

Additional success conditions: `real_all_placed`; quality metric: `real_targets`.
<!-- generated:goals end -->

Each checkpoint `place_<object>` uses the task predicate `real_placed` (`sim_exam/tasks/common/real_replay.py`):

| Target | Criterion |
|---|---|
| arch | On `bar` (frame of `bar`), top face up. The recording is 8.8 mm off the centre of the bar; the bar looks the same after a half turn, so both sides count (`reference_turns: 2`), and placing it dead centre is also within 10 mm |
| triangle | On top of `arch` (frame of `arch`), top face up. The recording is 6.8 mm off the centre; both sides count |

- Position: when a reference object is given, the object's position in the reference frame is compared with the relative position in the recorded final state; the error must not exceed the level position tolerance (or the `within_m` box).
- Orientation: `tilt` compares only which face points up and ignores rotation about the vertical axis; `pose` compares the full orientation; `none` does not compare.
- The objects must have been released. Success also requires all targets to be satisfied at once (success condition `real_all_placed`); the quality metric `real_targets` is the tolerance-kernel mean of the normalised errors of the targets.

## Randomisation and splits

- The seed determines the independent XY / yaw of every object, see `layout.initialization`. The workspace is X=0.04–0.60 m, Y=−0.45–0.50 m. The full projected boundary must lie inside it, objects keep a 3 mm gap from each other, and they avoid the initial arms and the base plate. Each object rests on its own stable face; interpenetration and hovering are not allowed. The horizontal distance from the centre to at least one arm base is at most 0.58 m, and the full bounding boundary must fall inside the calibrated top-camera image (1920 × 1080, with distortion) at least 12 px from its edge. These conditions only screen the workspace; full grasp poses and paths are not guaranteed. Sampling is bounded and fails with an error; the result is recorded in `config.randomization.initial_objects`.
- There is no difference between train and test: all objects are in the `fixture` asset pool, so both splits give the same scene.

## Design notes

The workstation, the V100 contact model, relative goals and the source input clock are shared, see the [real2sim notes](../../../docs/real-replay.md#scene). The lower surface of the base plate is textured like wood; the extent of the wooden table and the approximate boundary of the unmeasured rig are described there.

```bash
python -m sim_exam teleop R3 --device cuda:0 --output data/runs/r3-teleop
```

`teleop` replays the recorded commands open loop; differences between that replay and policy evaluation are described in [Replay and comparison](../../../docs/real-replay.md#replay-and-comparison).

## Assets and regeneration

```bash
python -m sim_exam assets dev --writable tasks/r3/real-replay-v1
# The R2-R9 base assets ship with the published asset release (tasks/r*/real-replay-v1/)
```

`PACKAGE` is the read-only unpacked replay-package directory (containing `tasks.json`) and `CAPTURES` is a separate output directory for the source captures. Each recording is captured in a fresh process, for example as a cluster job; the import reads only verified captures. After changes, publish a new version as described in [assets.md](../../../docs/assets.md).
