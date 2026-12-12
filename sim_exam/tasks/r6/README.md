# R6 Real replay: Blocks into the Basket

A simulated task rebuilt from a teleoperation recording (`clean_table`, 82.2 s) made on the real dual-Piper bench: four flat 30 x 30 x 15 mm square blocks lie scattered on both sides of a plastic basket. The operator puts all four into the basket with both hands. It does not count towards the benchmark (`benchmark: false`); the only capability tag is `real_replay`.

## Overview

- R1-R9 share one import pipeline, coordinate alignment, scene construction, scoring and recorded-input replay; the principles and known differences are in [docs/real-replay.md](../../../docs/real-replay.md). This page covers only what is specific to this task.
- There is a single randomised setting; every object is scattered independently over the tabletop workspace with its horizontal heading covering 360 degrees. The recorded initial state and the full replay are kept separately as a real2sim alignment baseline and are not part of the task difficulty.
- The goal is the arrangement the operator left at the end of the recording, judged by the relative positions of the objects (stacked, inserted, placed in a container); see "Goals and scoring".

## Scene and objects

| Object | Bounding box | Mass | Collision bodies | Source |
|---|---|---|---|---|
| `teal` | 30 x 30 x 15 mm | 7.7 g | 1 | object of the same name in `scene_clean.xml` |
| `red` | 30 x 30 x 15 mm | 7.7 g | 1 | object of the same name in `scene_clean.xml` |
| `orange_near` | 30 x 30 x 15 mm | 7.7 g | 1 | object of the same name in `scene_clean.xml` |
| `orange_far` | 30 x 30 x 15 mm | 7.7 g | 1 | object of the same name in `scene_clean.xml` |
| `basket` | 251 x 167 x 64 mm | 150.0 g | 121 | object of the same name in `scene_clean.xml` |

- Objects, initial poses, the two arm bases and the recorded joint commands come from the asset `tasks/r6/real-replay-v1/` (provided by the published asset release).
- Collision bodies correspond one-to-one to the model reconstructed from the source recording: meshes use their convex hulls, while boxes, spheres, cylinders and capsules keep their analytic shapes. Mass, centre of mass, inertia and the friction coefficient of every collision body are copied.
- Table: a single wooden table whose top uses the height reconstructed from the recording; no support plate is stacked on it. The arms, cameras and objects keep the package's relative calibration.
- Arms: the two arm bases, calibrated joint frames and limits, the V100 housing and per-part collision geometry are all exported from the final MJCF to `tasks/r6/real-replay-v1/robot/`; the old gripper model with only an extended stroke is not used.
- Initial state: the source arm joint positions, bases and camera calibration are kept; arm and object velocities are zeroed. Object XY and heading are sampled independently and the resting height is computed from the full collision geometry; the exact recorded dynamic initial state is stored in a separate baseline archive.

## Setting

<!-- generated:setting begin -->
| Setting | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|
| Random tabletop layout | 10 mm | 10° | 240 s | 192 s | static | 1 ms | 0.5 |

One goal, set by the scene itself; there are no variants.
<!-- generated:setting end -->

Each seed generates one scattered layout, and the relative targets follow their reference objects. The single setting ("Random tabletop layout") uses the strictest earlier judgement, 10 mm / 10 degrees; the original container regions and checkpoints are kept, and the time limit is set in [real-replay.md](../../../docs/real-replay.md#time-limits). Results from the earlier graded levels are not success rates of the current task.

## Goals and scoring

<!-- generated:goals begin -->
**Random tabletop layout**: 1 goal variant (seed 0, test split)

- Variant 0 (`recorded`): Clear the table: put all four flat square blocks, the teal one, the red one and both orange ones, inside the basket, and let go of them so they rest in it.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `place_teal` | 0.25 | `real_placed` | — | — |
| `place_red` | 0.25 | `real_placed` | — | — |
| `place_orange_near` | 0.25 | `real_placed` | — | — |
| `place_orange_far` | 0.25 | `real_placed` | — | — |

Additional success conditions: `real_all_placed`; quality metric: `real_targets`.
<!-- generated:goals end -->

Each checkpoint `place_<object>` uses the task predicate `real_placed` (`sim_exam/tasks/common/real_replay.py`):

| Target | Criterion |
|---|---|
| teal / red / orange_near / orange_far | Inside the inner cavity of `basket`: a box centred 2 cm above the centre of the basket bottom face with half-widths 105 x 65 x 30 mm (`within_m`); no particular position or orientation is required |

- Position: when a reference object is given, the object's position in the reference frame is compared with its relative position in the recorded final state; the placement counts if the error does not exceed the level's position tolerance (or the `within_m` box).
- Orientation: `tilt` only compares which face is up, ignoring rotation about the vertical axis; `pose` compares the full orientation; `none` does not compare.
- The object must have been released. Success also requires all targets to be satisfied at once (success condition `real_all_placed`); the quality metric `real_targets` is the tolerance-kernel mean of the normalised errors of the targets.

## Randomisation and splits

- The seed determines independent XY / yaw for all objects (`layout.initialization`). The workspace is X = 0.04-0.60 m, Y = -0.45-0.50 m; the full projected boundary must lie inside it, objects keep a 3 mm gap and avoid the initial arms and the base plate. Objects rest on their stable faces, with no interpenetration or floating. The centre is within 0.58 m horizontal distance of at least one arm base; the full bounding boundary must fall inside the calibrated top-camera image (1920 x 1080, with distortion) at least 12 px from the image edge. These conditions are workspace filters only. Sampling is bounded and fails with an error; the result is recorded in `config.randomization.initial_objects`.
- Train and test do not differ: all objects are in the `fixture` asset pool and the two splits have the same scene.

## Design notes

The bench, the V100 contact model, relative targets and the source input clock are shared with the other R tasks; see the [real2sim notes](../../../docs/real-replay.md#scene). The lower surface of the base plate sits flush with the wooden surface; the coverage of the wooden table and the approximate boundary of the unmeasured bench are described there once.

With a thin block next to the basket wall, the V100 fingers and gripper base occupy more space than the block, so a descent or lift can still be blocked by the basket corners and upper rim; blocks should not be assumed to be easy to reach just because they are small.

## Open-loop replay

`python -m sim_exam teleop R6 --device cuda:0 --output data/runs/r6-teleop` replays the recorded joint commands open loop from the reconstructed scene. Only physical contact moves the objects; every command goes through the 14-D `env.step`. Because the blocks and basket are scattered at random, the replay is a real-to-sim alignment check rather than a solution to the randomised layout. The historical real-replay baseline, the complete baseline setting and how to read it are described in the [real2sim baseline archive](../../../docs/real-replay.md).

## Assets and regeneration

```bash
python -m sim_exam assets dev --writable tasks/r6/real-replay-v1
# The R2-R9 base assets ship with the published asset release (tasks/r*/real-replay-v1/)
python scripts/assets/prepare-r6-basket-visual.py
```

`PACKAGE` is the read-only unpacked delivery directory (containing `tasks.json`), and `CAPTURES` is a separate source-capture output directory. The visual mesh of the basket does not come from the delivery package; `prepare-r6-basket-visual.py` generates it on the imported collision bodies ([appearance](../../../docs/real-replay.md#appearance-profile-and-asset-publishing)). Captures run as a cluster job with a fresh process per recording; the import reads only verified captures. After a change, publish a new version as described in [assets.md](../../../docs/assets.md).

The white basket on the real bench was about 338 x 230 x 86 mm (fitted to the top image, silhouette IoU 0.94), about 1.38 times the basket of the recording (247 x 163 x 64 mm), and has a different number of bottom holes: it is another basket of the same series. The simulation still models the basket of the recording.
