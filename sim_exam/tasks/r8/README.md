# R8 Real replay: Tower of Hanoi

A simulated task rebuilt from a teleoperation recording (`hannuo`, 139.5 s) made on the real dual-Piper bench: three pegs stand in a row from left to right, and three hexagonal rings are stacked by size on the left peg. The task is to move the whole tower to the right peg, using the middle peg as a helper, one ring at a time and never a larger ring on a smaller one. It does not count towards the benchmark (`benchmark: false`); the only capability tag is `real_replay`.

**Left and right convention.** Left, middle and right are as seen in the top camera (`cam_head`, `top` in the scene). The image x axis is roughly world -y on the table, so the left peg `peg1` is on the +y side (left arm), the right peg `peg3` on the -y side (right arm), and the middle peg is `peg2`.

**Relation to the recording.** In the recording the three pegs are in the same row, and left, middle and right are exactly `peg1`, `peg2` and `peg3`, but the operator moved the tower to the middle peg `peg2`. The recording therefore provides only the objects, the source tower, the order and spacing of the pegs, and the relative pose of the final tower on a peg; its final state and recorded commands are not a solution to this task. When `python -m sim_exam teleop R8` replays the recording, the tower ends on the middle peg and does not satisfy the goal.

## Overview

- R1-R9 share one import pipeline, coordinate alignment, scene construction, scoring and recorded-input replay; the principles and known differences are in [docs/real-replay.md](../../../docs/real-replay.md). This page covers only what is specific to this task.
- There is a single randomised setting; the three pegs stand in a row from left to right, with the row centre, heading and the two peg spacings random, and the left-to-right order always unambiguous in the top camera (see "Randomisation and splits"). `peg1` together with the blue (large), red (medium) and black (small) rings always keeps the complete source tower, with the relative poses inside the tower of the recorded initial state. The recorded initial state and the full replay are kept separately as a real2sim alignment baseline.
- The goal is the arrangement the operator left at the end of the recording, judged by the relative positions of the objects (stacked, inserted, placed in a container); see "Goals and scoring".

## Scene and objects

| Object | Bounding box | Mass | Collision bodies | Source |
|---|---|---|---|---|
| `peg1` | 64 x 64 x 70 mm | 14.4 g | 2 | object of the same name in `scene_locked.xml`, height set to the measurement |
| `peg2` | 64 x 64 x 70 mm | 14.4 g | 2 | object of the same name in `scene_locked.xml`, height set to the measurement |
| `peg3` | 64 x 64 x 70 mm | 14.4 g | 2 | object of the same name in `scene_locked.xml`, height set to the measurement |
| `blue` | 53 x 46 x 18.5 mm | 16.8 g | 6 | object of the same name in `scene_locked.xml`, size set to the measurement |
| `black` | 43 x 38 x 18.5 mm | 9.8 g | 6 | object of the same name in `scene_locked.xml`, size set to the measurement |
| `red` | 48 x 42 x 18.5 mm | 13.1 g | 6 | object of the same name in `scene_locked.xml` (orange on the real bench), size set to the measurement |

- **Measured dimensions.** The three rings are hexagonal rings with a hexagonal hole and look hexagonal in the real top-camera image. Measured across flats, the black, orange (`red`) and blue rings are 37.6, 41.6 and 45.6 mm wide outside with wall thicknesses of 8, 10 and 12 mm (the inner hole is 21.6 mm for all three) and all are 18.5 mm high; a peg is 70 mm from the table to its top. The delivered model has rings 36.5, 37.2 and 46.5 mm wide with wall thicknesses of 7.9, 7.6 and 14.0 mm and heights of 15.9, 20.0 and 15.8 mm (the orange ring is only 0.7 mm wider than the black one), and a peg height of 79.6 mm. `scripts/assets/prepare-r8-hanoi-measured.py` rewrites the imported asset according to `scripts/assets/r8-hanoi-measured.json`: the inner and outer faces of each ring wall move along their normals to the measured positions and the top face rises to the measured height, while the 0.4 mm chamfer, the facets and the contact law stay unchanged; the peg shaft is shortened to 70 mm with the base and the 6.3 mm shaft diameter unchanged; mass, centre of mass and inertia are recomputed from the new solids and the delivered densities (rings 0.65 g/cm3, pegs 1.2 g/cm3). The visual meshes (including the fitted appearance) use the same vertex mapping with triangles, normals, UVs and textures unchanged, the textures stretching with the walls. In the recorded initial state and the reference trajectory, stacked rings are raised by the height change of the ring below (orange +2.7 mm, black +1.2 mm), the gap between layers unchanged. The inputs, output digests and before/after dimensions of this change are recorded in `tasks/r8/real-replay-v1/measured-geometry.json`.

- Objects, initial poses, the two arm bases and the recorded joint commands come from the asset `tasks/r8/real-replay-v1/`, generated by `scripts/assets/import-real-replays.py` from the delivery package (recording version in the package: final, with the seven-transfer trajectory verified).
- Collision bodies correspond one-to-one to the package's MuJoCo model: meshes use their convex hulls (MuJoCo collides convex hulls anyway), while boxes, spheres, cylinders and capsules keep their analytic shapes. The friction coefficient of every collision body is copied; ring and peg sizes, masses, centres of mass and inertias are rewritten according to the measurements above.
- Table: a single wooden table whose top uses the height reconstructed from the recording; no support plate is stacked on it. The arms, cameras and objects keep the package's relative calibration.
- Arms: the two arm bases, calibrated joint frames and limits, the V100 housing and per-part collision geometry are all exported from the final MJCF to `tasks/r8/real-replay-v1/robot/`; the old gripper model with only an extended stroke is not used.
- Initial state: the source arm joint positions, bases and camera calibration are kept; arm and object velocities are zeroed. `peg1` and the three rings form one rigid layout unit that is translated and yawed together with `peg2` and `peg3` by the row layout, and the whole group is lowered onto the table by its lowest collision geometry; this defines only the initial state and creates no physical attachment. The exact recorded dynamic initial state is stored in a separate baseline archive.

## Setting

<!-- generated:setting begin -->
| Setting | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|
| Random tabletop layout | 10 mm | 10° | 300 s | 240 s | static | 1 ms | 0.5 |

One goal, set by the scene itself; there are no variants.
<!-- generated:setting end -->

Each seed generates a new layout of the three pegs; the initial tower is always on the left peg `peg1`, the target peg is always the right peg `peg3`, and the helper peg is the middle peg `peg2`. The single setting ("Random tabletop layout") uses 10 mm / 10 degrees and 300 s; success requires both legal Tower of Hanoi moves and the final stack of three rings. Earlier results for scattered-ring collection, moving the pegs to stack rings, and moving the tower to the middle peg `peg2` do not belong to the current Hanoi task and are not mixed with it.

## Goals and scoring

<!-- generated:goals begin -->
**Random tabletop layout**: 1 goal variant (seed 0, test split)

- Variant 0 (`recorded`): Solve the Tower of Hanoi. Three pegs stand in a row, left, middle and right as the top camera sees them; the left peg holds a tower of three rings, the blue one (largest) at the bottom, the red one in the middle and the black one (smallest) on top. Move the whole tower to the right peg, using the middle peg as a helper: move one ring at a time, only ever the top ring of a peg, and put it straight onto another peg, never on the table and never on a smaller ring. Leave the pegs where they stand. This takes at least seven moves. Finish with blue, red and black stacked flat on the right peg in that order from the bottom, each within 10 mm of its place, and let go.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `place_blue` | 0.333 | `hanoi_placed` | — | — |
| `place_red` | 0.333 | `hanoi_placed` | — | — |
| `place_black` | 0.333 | `hanoi_placed` | — | — |

Additional success conditions: `hanoi_complete`; quality metric: `hanoi_targets`.
<!-- generated:goals end -->

The target checks use `hanoi_placed`; success also requires `hanoi_complete`, which checks the legal moves and the complete final state:

| Target | Criterion |
|---|---|
| blue / red / black | Stacked on the right peg `peg3` (in the `peg3` frame) at the relative pose they had on the middle peg `peg2` in the recorded final state, lying flat |

- Position: when a reference object is given, the object's position in the reference frame is compared with its relative position in the recorded final state; the placement counts if the error does not exceed the level's position tolerance (or the `within_m` box).
- Orientation: `tilt` only compares which face is up, ignoring rotation about the vertical axis; `pose` compares the full orientation; `none` does not compare.
- Only the top ring of a peg may be moved at a time, and a larger ring may not be put on a smaller one. The three pegs must stay where they are: a peg counts as moved when the bottom of its shaft (the peg foot) moves more than `hanoi_rules.column_tolerance_m` (10 mm) from its initial position (pushed away, lifted or knocked over). The peg rocking about its foot with its top a few millimetres off while a ring is threaded on does not count, nor does the peg spinning about its own axis. A ring leaving its supported pose is observed with the tolerance `hanoi_rules.movement_tolerance_m` (2 mm). The rules record illegal moves, so the task cannot be passed merely by finally stacking the three rings at the target.
- The target is written `{relative_to: peg3, recorded_relative_to: peg2}`: the relative pose is taken from the ring pose relative to `peg2` in the recorded final state and evaluated in the `peg3` frame. The CAD of the three pegs (bounding box, collision bodies, mass) is identical, which is checked when the scene is built, so the same final tower remains valid on a different peg.
- The rings must have been released and be at rest, with the three targets satisfied at the same time. Moving three rings from `peg1` to `peg3` takes at least seven legal moves; intermediate targets are constructed from the current peg seat and the height of the ring below, and the final three rings keep the original recorded relative targets.

## Randomisation and splits

- `layout.initialization.groups` declares `{anchor: peg1, members: [blue, red, black]}`. This unit keeps the full transform of each ring relative to `peg1` from the source configuration and moves with `peg1` as a whole. The real stacking and peg-threading relations inside the group are kept.
- `layout.initialization.row` arranges the three units in a row from left to right in `order: [peg1, peg2, peg3]`. Each sample draws: the row centre (midpoint of the two end pegs) in a box X = 0.16-0.24 m, Y = 0.02-0.11 m; the row heading within +-15 degrees of the top-image x axis; the left-middle and middle-right peg spacings (centre distances) each in 120-160 mm; and the heading of each peg (with its tower) about its own axis in -180 to 180 degrees (the peg is round, so the heading only changes the ring orientation and appearance). The centre box covers the midline of the two arm bases (Y about 0.037 m), the top-image centre (Y about 0.076 m) and the recorded row (Y about 0.106 m). The spacings are wider than the recorded 109 mm and 127 mm: the base diameter is 63.5 mm, and with the recorded spacing only 4.6-6.4 cm is left between bases, so the three pegs crowd together; with the widened range 5.7-9.7 cm remains between bases.
- The order is unambiguous: the projections of the full bounding boxes of adjacent pegs onto the top-image x axis do not overlap (`image_gap_px: 0`; it can be increased for a stricter requirement), and a sample that fails is redrawn. The bounding boxes are wider than the cylinders, so the actual peg surfaces still have a gap in the image; all 300 seeds succeeded at the first draw, with the nearest pair of bounding boxes 36 px apart and a median of 70 px.
- The workspace is X = 0.04-0.60 m, Y = -0.45-0.50 m; the full projection of every member must lie inside it, the tower keeps the original 3 mm gap from the other pegs, and avoids the initial arms and the base plate. The support between layers inside the group is exempt from the 3 mm separation condition. The centre of each object is within 0.58 m horizontal distance of at least one arm base; the full bounding boundary of each member must fall inside the calibrated top-camera image (1920 x 1080, with distortion) at least 12 px from the image edge.
- Sampling is bounded and raises an error when exhausted; the layout, the group relations and the drawn row (centre, heading, two spacings) are recorded in `config.randomization.initial_objects`, `initialization_groups` and `initialization_row` respectively.
- Train and test do not differ: all objects are in the `fixture` asset pool and the two splits have the same scene.

## Design notes

The bench, the V100 contact model, relative targets and the source input clock are shared with the other R tasks; see the [real2sim notes](../../../docs/real-replay.md#scene). The lower surface of the base plate sits flush with the wooden surface; the coverage of the wooden table and the approximate boundary of the unmeasured bench are described there once.

## Open-loop replay

`python -m sim_exam teleop R8 --device cuda:0 --output data/runs/r8-teleop` replays the recorded joint commands open loop from the reconstructed scene. Only physical contact moves the objects; every command goes through the 14-D `env.step`. Because the recorded tower ends on the middle peg, the replay does not satisfy this task's goal (see above).

## Assets and regeneration

```bash
python -m sim_exam assets dev --writable tasks/r8/real-replay-v1 tasks/r8/appearance-calibrated
python scripts/assets/capture_real_replay.py PACKAGE --recording hannuo --output CAPTURES/hannuo
python scripts/assets/import-real-replays.py PACKAGE --captures CAPTURES --tasks R8
python scripts/assets/prepare-real-replay-appearance.py PACKAGE --recordings RBX_ROOT --tasks R8
python scripts/assets/prepare-r8-hanoi-measured.py
```

`PACKAGE` is the read-only unpacked delivery directory (containing `tasks.json`), and `CAPTURES` is a separate source-capture output directory. The measured ring and peg dimensions are written last by `prepare-r8-hanoi-measured.py`, which must run after the import, the finite pad surfaces (`apply_finger_pads`) and `import-real-replay-calibration.py` have written `appearance-calibrated/`; the recipe pins all 22 inputs by digest, so after regenerating upstream the digests in the recipe must be updated first. Captures run as a cluster job with a fresh process per recording; the import reads only verified captures. After a change, publish a new version as described in [assets.md](../../../docs/assets.md).
