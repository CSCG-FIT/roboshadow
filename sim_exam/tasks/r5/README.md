# R5 Real replay: Plates into the Dish Rack

A simulated task rebuilt from a teleoperation recording (`put_plate`, 46.9 s) made on the real dual-Piper bench: a 190 mm plate lies flat on the table next to a dish rack. The operator picks the plate up, stands it on edge and inserts it into a slot of the rack. It does not count towards the benchmark (`benchmark: false`); the only capability tag is `real_replay`.

## Overview

- R1-R9 share one import pipeline, coordinate alignment, scene construction, scoring and recorded-input replay; the principles and known differences are in [docs/real-replay.md](../../../docs/real-replay.md). This page covers only what is specific to this task.
- There is a single randomised setting: the rack is on the +y side and the plate on the -y side close to the two arms, on the same sides as in the teleoperation recording, each sampled independently in a narrowed range (see "Randomisation and splits"). The recorded initial state and the full replay are kept separately as a real2sim alignment baseline and are not part of the task difficulty.
- The goal is the arrangement the operator left at the end of the recording, judged by the relative positions of the objects (stacked, inserted, placed in a container); see "Goals and scoring".

## Scene and objects

| Object | Bounding box | Mass | Collision bodies | Source |
|---|---|---|---|---|
| `rack` | 401 x 296 x 98 mm | 590.7 g | 482 | object of the same name in `scene_locked.xml` |
| `plate` | 190 x 190 x 23 mm | 123.6 g | 769 | object of the same name in `scene_locked.xml` |

- Objects, initial poses, the two arm bases and the recorded joint commands come from the asset `tasks/r5/real-replay-v1/` (provided by the published asset release).
- Collision bodies correspond one-to-one to the model reconstructed from the source recording: meshes use their convex hulls, while boxes, spheres, cylinders and capsules keep their analytic shapes. Mass, centre of mass, inertia and the friction coefficient of every collision body are copied.
- Table: a single wooden table whose top uses the height reconstructed from the recording; no support plate is stacked on it. The arms, cameras and objects keep the package's relative calibration.
- Arms: the two arm bases, calibrated joint frames and limits, the V100 housing and per-part collision geometry are all exported from the final MJCF to `tasks/r5/real-replay-v1/robot/`; the old gripper model with only an extended stroke is not used.
- Initial state: the source arm joint positions, bases and camera calibration are kept; arm and object velocities are zeroed. Object XY and heading are sampled independently and the resting height is computed from the full collision geometry; the exact recorded dynamic initial state is stored in a separate baseline archive.

## Setting

<!-- generated:setting begin -->
| Setting | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|
| Random tabletop layout | 10 mm | 10° | 100 s | 80 s | static | 1 ms | 0.5 |

One goal, set by the scene itself; there are no variants.
<!-- generated:setting end -->

Each seed generates one scattered layout, and the relative targets follow their reference objects. The single setting ("Random tabletop layout") uses the strictest earlier judgement, 10 mm / 10 degrees; the original container regions and checkpoints are kept, and the time limit is set in [real-replay.md](../../../docs/real-replay.md#time-limits). Results from the earlier graded levels are not success rates of the current task.

## Goals and scoring

<!-- generated:goals begin -->
**Random tabletop layout**: 1 goal variant (seed 0, test split)

- Variant 0 (`recorded`): Pick up the white plate and stand it upright on its rim in the rightmost slot of the black wire dish rack, as the top camera sees it, pushed down into that slot within 10 mm of its place, and let go so it stays standing in the rack.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `place_plate` | 1 | `real_placed` | — | — |

Additional success conditions: `real_all_placed`; quality metric: `real_targets`.
<!-- generated:goals end -->

Each checkpoint `place_<object>` uses the task predicate `real_placed` (`sim_exam/tasks/common/real_replay.py`):

| Target | Criterion |
|---|---|
| plate | Standing in the slot recorded in the `rack` frame: the slot at one end of the divider row, the rightmost slot in the top-camera image. Position compares the lowest point of the plate rim (`rim_m`: the rolled-edge circle of radius 95 mm, 21.7 mm above the plate bottom, the point that rests on the slot floor when the plate stands), within 20 mm along the slot (`rack` x) and 10 mm each across the slot (y, slot pitch 27.3 mm) and in height (`within_m`). Orientation only limits how far the plate face deviates from vertical (`rotation: upright`), to 20 degrees; which way the face points and how far the plate has turned about its own axis do not matter |

- Position: when a reference object is given, the object's position in the reference frame is compared with its relative position in the recorded final state; the placement counts if the error does not exceed the level's position tolerance (or the `within_m` box).
- Orientation: `tilt` only compares which face is up, ignoring rotation about the vertical axis; `pose` compares the full orientation; `upright` only limits the deviation of the object's xy plane from vertical (`upright_deg`); `none` does not compare.
- The object must have been released. Success also requires all targets to be satisfied at once (success condition `real_all_placed`); the quality metric `real_targets` is the tolerance-kernel mean of the normalised errors of the targets.
- **The instruction names the slot.** The rack has nine wavy divider wires 27.3 mm apart (y from -109 to 110 mm in the `rack` frame), and the recording used only the slot at one end of the row (`rack` -y). An instruction such as "the slot of the dish rack shown" does not say which one, and the image does not mark it. The rack heading is limited to -30 to 10 degrees, so this slot is always the rightmost one in the top-camera image (60 train and 60 test seeds, at least 39 px from the next slot). The instruction therefore reads "the rightmost slot of the dish rack, as the top camera sees it"; the criterion is unchanged.
- **A plate inserted in the right slot that leans after release must not fail.** The plate centre sits about 9 cm above the rim, so 1 degree of extra lean in the slot moves it by about 1.6 mm. In the recording the plate leans 6 degrees; from that pose it must rotate about its rim to 14 degrees before touching the next wire, and after release it can rest near 18 degrees. Neither the instruction nor the image conveys this lean, yet comparing the plate centre would spend the 10 mm tolerance on it (in one policy evaluation the centre differed by 18.0 mm, Q 0.196, while the rim point differed by only 7.3 mm in the same slot at a 17.5 degree lean). Position therefore compares the lowest rim point (`rim_m`), and the lean is limited separately to 20 degrees from vertical (`rotation: upright`, `upright_deg`); rotation about the plate's own axis is ignored.
- **The rim point is in the right slot but 11 mm off along the slot.** A policy has no target image, and the image does not show which stretch of the slot the operator used; plates released in the same slot come to rest 6-12 mm from the recorded position and 3-5 mm high. The `within_m` box therefore allows 20 mm along the slot, and 10 mm across it and in height. The instruction is unchanged.

## Randomisation and splits

- The seed determines independent XY / yaw for the two objects (`layout.initialization`). The rack origin is at X = 0.26-0.36 m, Y = 0.14-0.30 m with heading -30 to 10 degrees; the plate origin is at X = 0.17-0.24 m, Y = -0.30 to -0.08 m with unrestricted heading (the plate is rotationally symmetric). In the recording the rack is at (0.25, 0.20) m with heading 1.6 degrees and the plate at (0.25, -0.14) m.
- **Why the ranges are narrowed.** The plate must be reachable where it lies: one arm has to press it and the other to grip it, and the gripping arm must then be able to insert the standing plate into the slot. With the objects scattered over the whole table at any heading, only about 14% of seeds had a feasible arrangement in place. The ranges were chosen from a planning grid of 3107 arrangements, with the rack on the recorded +y side: with the plate at X above about 0.25 m the left arm cannot reach the raised far cone wall (6 of 32 arrangements feasible at 0.28 m, none at 0.33 m); with the rack heading at +30 degrees half and at +60 degrees all of the arrangements are infeasible; racks turned to the back (150-180 degrees) are mostly feasible too, but the heading range is kept to a span around the recording.
- The remaining filters are unchanged: the workspace is X = 0.04-0.60 m, Y = -0.45-0.50 m; the full projected boundary must lie inside it, objects keep a 3 mm gap and avoid the initial arms and the base plate. Objects rest on their stable faces, with no interpenetration or floating. The centre is within 0.58 m horizontal distance of at least one arm base; the full bounding boundary must fall inside the calibrated top-camera image (1920 x 1080, with distortion) at least 12 px from the image edge. These conditions are workspace filters only. Sampling is bounded and fails with an error; the result is recorded in `config.randomization.initial_objects`.
- Train and test do not differ: all objects are in the `fixture` asset pool and the two splits have the same scene.

## Design notes

The bench, the V100 contact model, relative targets and the source input clock are shared with the other R tasks; see the [real2sim notes](../../../docs/real-replay.md#scene). The lower surface of the base plate sits flush with the wooden surface; the coverage of the wooden table and the approximate boundary of the unmeasured bench are described there once.

## Open-loop replay

`python -m sim_exam teleop R5 --device cuda:0 --output data/runs/r5-teleop` replays the recorded joint commands open loop from the reconstructed scene, with the plate and rack at the recorded initial state. Only physical contact moves the objects; every command goes through the 14-D `env.step`.

- **The calibrated URDF allows 0.1 rad more per joint than the real limits**, and the real robot clips joint commands at its limits during replay (R5-L1-s9-v0: while moving to the pressing pose the right arm's J5 was clipped by 3.2 degrees and J6 by 1.1 degrees). Poses of the recorded motion beyond the real limits therefore do not reproduce exactly on hardware.

## Assets and regeneration

```bash
python -m sim_exam assets dev --writable tasks/r5/real-replay-v1
# The R2-R9 base assets ship with the published asset release (tasks/r*/real-replay-v1/)
```

`PACKAGE` is the read-only unpacked delivery directory (containing `tasks.json`), and `CAPTURES` is a separate source-capture output directory. Captures run as a cluster job with a fresh process per recording; the import reads only verified captures. After a change, publish a new version as described in [assets.md](../../../docs/assets.md).
