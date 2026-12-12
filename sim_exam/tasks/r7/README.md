# R7 Real replay: Toothbrush into the Cup, Close the Lid

A simulated task rebuilt from a teleoperation recording (`tooth_brush`, 123.0 s) made on the real dual-Piper bench: the lower half of a toothbrush cup (the cup) and its upper half (the lid) lie on their sides on the table, and a toothbrush lies flat. The operator stands the cup up, puts the toothbrush into it head up, then places the lid on top mouth down. It does not count towards the benchmark (`benchmark: false`); the only capability tag is `real_replay`.

## Overview

- R1-R9 share one import pipeline, coordinate alignment, scene construction, scoring and recorded-input replay; the principles and known differences are in [docs/real-replay.md](../../../docs/real-replay.md). This page covers only what is specific to this task.
- There is a single randomised setting; every object is scattered independently over the tabletop workspace with its horizontal heading covering 360 degrees. The recorded initial state and the full replay are kept separately as a real2sim alignment baseline and are not part of the task difficulty.
- The goal is the arrangement the operator left at the end of the recording, judged by the relative positions of the objects (stacked, inserted, placed in a container); see "Goals and scoring".

## Scene and objects

| Object | Bounding box | Mass | Collision bodies | Source |
|---|---|---|---|---|
| `lower_cup` | 72 x 56 x 116 mm | 80.0 g | 309 | object of the same name in `scene_locked.xml` |
| `upper_cup` | 72 x 56 x 100 mm | 42.8 g | 225 | object of the same name in `scene_locked.xml` |
| `toothbrush` | 180 x 13 x 17 mm | 10.3 g | 11 | object of the same name in `scene_locked.xml` |

- Objects, initial poses, the two arm bases and the recorded joint commands come from the asset `tasks/r7/real-replay-v1/` (provided by the published asset release).
- Collision bodies correspond one-to-one to the model reconstructed from the source recording: meshes use their convex hulls, while boxes, spheres, cylinders and capsules keep their analytic shapes. Mass, centre of mass, inertia and the friction coefficient of every collision body are copied.
- Table: a single wooden table whose top uses the height reconstructed from the recording; no support plate is stacked on it. The arms, cameras and objects keep the package's relative calibration.
- Arms: the two arm bases, calibrated joint frames and limits, the V100 housing and per-part collision geometry are all exported from the final MJCF to `tasks/r7/real-replay-v1/robot/`; the old gripper model with only an extended stroke is not used.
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

- Variant 0 (`recorded`): Stand the green toothbrush cup upright, opening up, in the middle of the table midway between the two arms; put the wooden toothbrush into it head up; close the cup with the translucent lid, turned mouth down onto the cup's rim and lined up with it; then let go.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `place_lower_cup` | 0.333 | `real_placed` | — | — |
| `place_toothbrush` | 0.333 | `real_placed` | — | — |
| `place_upper_cup` | 0.333 | `real_placed` | — | — |

Additional success conditions: `real_all_placed`; quality metric: `real_targets`.
<!-- generated:goals end -->

Each checkpoint `place_<object>` uses the task predicate `real_placed` (`sim_exam/tasks/common/real_replay.py`):

| Target | Criterion |
|---|---|
| lower_cup | Upright (`tilt`) in the middle of the table, midway between the two arms: a box of half-widths 100 x 150 x 20 mm around the recorded final position (0.194, 0.105) m in bench world coordinates; the midline of the two bases (y = 0.037 m) is still 82 mm from the box edge |
| toothbrush | Standing head up in `lower_cup`: the tail end (`point_m`; the object origin is at the head end, the tail is 0.18 m along its own x axis) lies in a box low inside the cup (`lower_cup` frame, centre (0, 0, 15) mm, half-widths 34 x 26 x 15 mm, i.e. 0-30 mm above the cup floor); orientation and lean are not compared (`none`) |
| upper_cup | Inverted on `lower_cup` (in the `lower_cup` frame), with matching orientation |

- Position: when a reference object is given, the object's position in the reference frame is compared with its relative position in the recorded final state; the placement counts if the error does not exceed the level's position tolerance (or the `within_m` box).
- Orientation: `tilt` only compares which face is up, ignoring rotation about the vertical axis; `pose` compares the full orientation; `none` does not compare.
- The object must have been released. Success also requires all targets to be satisfied at once (success condition `real_all_placed`); the quality metric `real_targets` is the tolerance-kernel mean of the normalised errors of the targets.
- **A toothbrush leaning on the rim of the open cup must score.** An earlier criterion required the head end to lie in a box in the upper part of the cup (centre (0, 0, 178) mm, half-widths 34 x 26 x 30 mm), accepting only an almost vertical brush (lean within roughly 17-22 degrees). A brush released into an open cup always ends with its tail on the cup floor and leaning about 30 degrees against the rim, with the head sticking out over the wall 55-60 mm from the cup axis; it was only scored if the frame in which it fell vertically happened to pass through the box. The criterion now judges the tail end: with the tail inside the cup and within 30 mm of the floor, a 180 mm brush necessarily stands head up in the cup, whether vertical or leaning on the rim. The criteria for the cup and the lid are unchanged.
- **The toothbrush orientation is not compared.** In the recorded final state the bristles face sideways. This rotation about the brush's long axis is only stable when the head is wedged in the narrow end of the lid's ellipse: a brush leaning on the cup rim always rolls to bristles-down (measured 85-97 degrees when dropped in the cup) and rolls back after being turned upright (8.6 to 43 degrees), and a V100 hand steadying it from above blocks the mouth of the lid. Comparing the full "which face is up" would on its own be off by about 25 degrees, beyond the 10 degree tolerance, and it is not part of the task "put the brush in the cup and close the lid". So the brush only has to stand head up in the cup (tail in the box low inside the cup), without comparing lean or heading; the lid is still judged at 10 mm / 10 degrees, and the cup by the box above and a 10 degree tilt.
- **The cup target is a fixed bench position.** The cup is scattered randomly, while the recorded end point is in bench world coordinates. An older instruction said "within 10 mm of the spot shown", but the image shows no such spot and the box is +-100 mm, not 10 mm. The instruction now reads "in the middle of the table, midway between the two arms", and the box is widened along y to +-150 mm so that both sides of the midline have margin.

## Randomisation and splits

- The seed determines independent XY / yaw for all objects (`layout.initialization`). The workspace is X = 0.04-0.60 m, Y = -0.45-0.50 m; the full projected boundary must lie inside it, objects keep a 3 mm gap and avoid the initial arms and the base plate. Objects rest on their stable faces, with no interpenetration or floating. The centre is within 0.45 m horizontal distance of at least one arm base (R1-R9 otherwise use 0.58 m; see the reach note below); the full bounding boundary must fall inside the calibrated top-camera image (1920 x 1080, with distortion) at least 12 px from the image edge. These conditions are workspace filters only. Sampling is bounded and fails with an error; the result is recorded in `config.randomization.initial_objects`.
- **Why the radius is 0.45 m.** The shared 0.58 m limit is a workspace filter on the object origin, not a reachability proof. Gripping from above at table height, joint 5 reaches its limit first, so an arm only reaches about 0.48 m from its base; and the toothbrush origin is at the head end while the grip point (the belly) is 0.14 m further out. With 0.58 m, 17 of 40 training seeds had an object neither arm could grip from above (10 the toothbrush belly, 4 the cup lying on its side, 3 the lid); with `arm_workspace_radius_m` narrowed to 0.45 m only 2 of the same 40 remain. Narrowing changed every scene and `scene_hash`.
- Train and test do not differ: all objects are in the `fixture` asset pool and the two splits have the same scene.

## Design notes

The bench, the V100 contact model, relative targets and the source input clock are shared with the other R tasks; see the [real2sim notes](../../../docs/real-replay.md#scene). The lower surface of the base plate sits flush with the wooden surface; the coverage of the wooden table and the approximate boundary of the unmeasured bench are described there once.

## Open-loop replay

`python -m sim_exam teleop R7 --device cuda:0 --output data/runs/r7-teleop` replays the recorded joint commands open loop from the reconstructed scene, with the cup, lid and toothbrush at the recorded initial state. Only physical contact moves the objects; every command goes through the 14-D `env.step`.

## Assets and regeneration

```bash
python -m sim_exam assets dev --writable tasks/r7/real-replay-v1
# The R2-R9 base assets ship with the published asset release (tasks/r*/real-replay-v1/)
python scripts/assets/prepare-r7-lid-visual.py
```

`PACKAGE` is the read-only unpacked delivery directory (containing `tasks.json`), and `CAPTURES` is a separate source-capture output directory. The lid material is rewritten on the fitted appearance by `prepare-r7-lid-visual.py`, which must run after `import-real-replay-calibration.py` has written `appearance-calibrated/upper_cup.glb` ([appearance](../../../docs/real-replay.md#appearance-profile-and-asset-publishing)). Captures run as a cluster job with a fresh process per recording; the import reads only verified captures. After a change, publish a new version as described in [assets.md](../../../docs/assets.md).
