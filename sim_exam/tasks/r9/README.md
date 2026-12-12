# R9 Real replay: Shape Sorter

A simulated task rebuilt from a teleoperation recording (`holes`, 222.8 s) made on the real dual-Piper bench: a sorting box with six shaped holes in its top, and six shaped blocks beside it (square, diamond, triangle, circle, rectangle, crescent moon), each to be dropped into the box through the hole of its own shape. The sorting box is a newly printed box (see "Sorting box"): it has no star hole, and each hole is looser than the block. In the recording the operator also dropped a seventh, star-shaped block; neither the task nor the asset has a star block any more. It does not count towards the benchmark (`benchmark: false`); the only capability tag is `real_replay`.

## Overview

- R1-R9 share one import pipeline, coordinate alignment, scene construction, scoring and recorded-input replay; the principles and known differences are in [docs/real-replay.md](../../../docs/real-replay.md). This page covers only what is specific to this task.
- There is a single randomised setting; every object is scattered independently over the tabletop workspace with its horizontal heading covering 360 degrees. The recorded initial state and the full replay are kept separately as a real2sim alignment baseline and are not part of the task difficulty.
- The goal is the arrangement the operator left at the end of the recording, judged by the relative positions of the objects (stacked, inserted, placed in a container); see "Goals and scoring".

## Scene and objects

| Object | Bounding box | Mass | Collision bodies | Source |
|---|---|---|---|---|
| `box` | 210 x 150 x 45 mm | 139.6 g | 227 | the newly printed sorting box (see "Sorting box") |
| `square` | 32 x 32 x 22 mm | 22.4 g | 33 | object of the same name in `scene_locked.xml` |
| `diamond` | 37 x 44 x 22 mm | 19.1 g | 33 | object of the same name in `scene_locked.xml` |
| `triangle` | 41 x 36 x 22 mm | 18.2 g | 33 | object of the same name in `scene_locked.xml` |
| `circle` | 34 x 34 x 22 mm | 19.9 g | 33 | object of the same name in `scene_locked.xml` |
| `rectangle` | 48 x 28 x 22 mm | 29.5 g | 33 | object of the same name in `scene_locked.xml` |
| `moon` | 28 x 44 x 22 mm | 15.1 g | 58 | object of the same name in `scene_locked.xml` |

- Objects, initial poses, the two arm bases and the recorded joint commands come from the asset `tasks/r9/real-replay-v1/` (provided by the published asset release).
- The block collision bodies correspond one-to-one to the model reconstructed from the source recording: meshes use their convex hulls, while boxes, spheres, cylinders and capsules keep their analytic shapes. Mass, centre of mass, inertia and the friction coefficient of every collision body are copied. The sorting box was replaced by the new box, described in the next section.
- Table: a single wooden table whose top uses the height reconstructed from the recording; no support plate is stacked on it. The arms, cameras and objects keep the package's relative calibration.
- Arms: the two arm bases, calibrated joint frames and limits, the V100 housing and per-part collision geometry are all exported from the final MJCF to `tasks/r9/real-replay-v1/robot/`; the old gripper model with only an extended stroke is not used.
- Initial state: the source arm joint positions, bases and camera calibration are kept; arm and object velocities are zeroed. Object XY and heading are sampled independently and the resting height is computed from the full collision geometry; the exact recorded dynamic initial state is stored in a separate baseline archive.

### Sorting box

A reprinted sorting box with the star hole removed; each of the other six holes is the block outline offset outwards by 3 mm (the delivered box used 1 mm), arranged 2 x 3. The outer form is the same as the delivered box: 210 x 150 x 45 mm, 2.4 mm walls, 3 mm top plate, rounded top edges and hole rims, open bottom. The source is an STL in millimetres in the print orientation with the top plate facing down (`sources/tasks/r9/sorter-box-v2/box_PRINT_UPSIDE_DOWN.stl`), and `scripts/assets/prepare-r9-sorter-box.py` generates the asset according to `scripts/assets/r9-sorter-box.json`:

- **Alignment**: a half turn about the x axis and a lift of 45 mm put the outline centred with the bottom face at z = 0, in the same frame as the delivered box; the outer bounding boxes are identical, and the outer outline of the top plate, the outer walls and the inner walls differ from the cross-sections of the delivered box's collision bodies by <= 0.05 mm (simplification error). The rectangle, diamond and moon holes stay near their old positions (offset 1.0-1.9 mm); the square, circle and triangle holes changed places (a half turn about y is just the same box turned 180 degrees, which makes no difference under a random heading).
- **Collision bodies**: the top plate (42-45 mm) and the four walls (0-42 mm) are each simplified to within 0.05 mm of the print's own cross-section and cut into convex polygons (constrained triangulation, then Hertel-Mehlhorn merging); each piece takes the convex hull of its intersection with the print's cross-sections at every vertex height in that band, keeping the rounding, and no piece extends beyond its own cell; neighbouring pieces use the same points on their shared vertical face, so no gaps appear in the cross-section. In total there are 176 + 47 convex pieces plus the four table-support capsules of the delivered box, 227 pieces (the delivered box had 279); the convex pieces use the contact material of the delivered box's convex pieces, and the explicit contact pairs between each finger shape and the box are rebuilt under the new numbering. The total convex volume is 0.08 % smaller than the print; at 200,000 sample points on the print surface the convex pieces miss at most 0.047 mm of material and add at most 0.095 mm (the excess only at the rounded top edges, otherwise <= 0.047 mm); at every vertex height of the print the number of holes in the convex cross-section matches the print.
- **Mass**: the mass, centre of mass and inertia of the delivered box are exactly those of its visual solid at 1000 kg/m3; the new box is computed from the print at the same density, 139.6 g (delivered box 141.6 g).
- **Appearance**: the visual mesh is the surface of the print, keeping the box-projection UVs, 35 degree smoothing and textures from the import; `appearance-calibrated/box.glb` carries the previously fitted textures and materials.
- The star block, with its collision bodies, appearance, contact pairs and reference trajectory, is removed from the imported asset; the record (input and output digests, alignment, section errors, hole margins) is written to `tasks/r9/real-replay-v1/sorter-box.json`.

The largest uniform clearance of each block in its own hole (on the section 1.5 mm below the top of the collision body, maximised over translation and yaw):

| Block | Delivered box hole centre (mm) | Clearance | New box hole centre (mm) | Clearance |
|---|---|---|---|---|
| `square` | (75.0, 35.0) | 0.98 mm | (60.0, 33.0) | 2.98 mm |
| `diamond` | (61.0, -32.0) | 0.98 mm | (60.0, -33.0) | 2.97 mm |
| `triangle` | (25.0, 29.6) | 0.98 mm | (0.0, 27.6) | 2.97 mm |
| `circle` | (-25.0, 35.0) | 0.98 mm | (-60.0, 33.0) | 2.97 mm |
| `rectangle` | (0.0, -32.0) | 0.98 mm | (0.0, -33.0) | 2.97 mm |
| `moon` | (-62.3, -32.0) | 0.97 mm | (-60.7, -33.0) | 2.95 mm |
| `star` | (-75.0, 33.1) | 0.98 mm | — | — |

The print itself has a clearance of 3.00 mm (moon 2.98 mm); the collision simplification makes the holes 0.02-0.05 mm smaller.

## Setting

<!-- generated:setting begin -->
| Setting | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|
| Random tabletop layout | 10 mm | 10° | 520 s | 416 s | static | 1 ms | 0.5 |

One goal, set by the scene itself; there are no variants.
<!-- generated:setting end -->

Each seed generates one scattered layout, and the relative targets follow their reference objects. The single setting ("Random tabletop layout") uses the strictest earlier judgement, 10 mm / 10 degrees; the original container regions and checkpoints are kept, and the time limit is set in [real-replay.md](../../../docs/real-replay.md#time-limits). Results from the earlier graded levels are not success rates of the current task.

## Goals and scoring

<!-- generated:goals begin -->
**Random tabletop layout**: 1 goal variant (seed 0, test split)

- Variant 0 (`recorded`): Sort the shapes: drop each of the six blue blocks, the square, the circle, the triangle, the diamond, the rectangle and the crescent moon, into the black sorting box through the hole of the same shape in its lid, until all six are inside the box.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `place_square` | 0.167 | `real_placed` | — | — |
| `place_diamond` | 0.167 | `real_placed` | — | — |
| `place_triangle` | 0.167 | `real_placed` | — | — |
| `place_circle` | 0.167 | `real_placed` | — | — |
| `place_rectangle` | 0.167 | `real_placed` | — | — |
| `place_moon` | 0.167 | `real_placed` | — | — |

Additional success conditions: `real_all_placed`; quality metric: `real_targets`.
<!-- generated:goals end -->

Each checkpoint `place_<object>` uses the task predicate `real_placed` (`sim_exam/tasks/common/real_replay.py`):

| Target | Criterion |
|---|---|
| the six shapes | Inside the cavity of `box`: a box centred on the centre of the box bottom face with half-widths 90 x 60 x 15 mm; no particular position or orientation is required |

- Position: when a reference object is given, the object's position in the reference frame is compared with its relative position in the recorded final state; the placement counts if the error does not exceed the level's position tolerance (or the `within_m` box).
- Orientation: `tilt` only compares which face is up, ignoring rotation about the vertical axis; `pose` compares the full orientation; `none` does not compare.
- The object must have been released. Success also requires all targets to be satisfied at once (success condition `real_all_placed`); the quality metric `real_targets` is the tolerance-kernel mean of the normalised errors of the targets.
- The `within_m` boxes of the six targets only describe the accepted region inside the box; they carry no hole positions. A block must physically pass through the hole of its own shape, since the top plate blocks every other way in.

## Randomisation and splits

- The seed determines independent XY / yaw for all objects (`layout.initialization`). The workspace is X = 0.04-0.60 m, Y = -0.45-0.50 m; the full projected boundary must lie inside it, objects keep a 3 mm gap and avoid the initial arms and the base plate. Objects rest on their stable faces, with no interpenetration or floating. The centre is within 0.58 m horizontal distance of at least one arm base; the full bounding boundary must fall inside the calibrated top-camera image (1920 x 1080, with distortion) at least 12 px from the image edge. These conditions are workspace filters only. Sampling is bounded and fails with an error; the result is recorded in `config.randomization.initial_objects`.
- Train and test do not differ: all objects are in the `fixture` asset pool and the two splits have the same scene.

## Design notes

The bench, the V100 contact model, relative targets and the source input clock are shared with the other R tasks; see the [real2sim notes](../../../docs/real-replay.md#scene). The lower surface of the base plate sits flush with the wooden surface; the coverage of the wooden table and the approximate boundary of the unmeasured bench are described there once.

## Open-loop replay

`python -m sim_exam teleop R9 --device cuda:0 --output data/runs/r9-teleop` replays the recorded joint commands open loop from the reconstructed scene. Only physical contact moves the objects; every command goes through the 14-D `env.step`. The recording was made with the old sorting box, so with the new box and the random layout the replay is a real-to-sim alignment check, not a solution.

## Assets and regeneration

```bash
python -m sim_exam assets dev --writable tasks/r9/real-replay-v1 tasks/r9/appearance-calibrated
# The R2-R9 base assets ship with the published asset release (tasks/r*/real-replay-v1/)
python scripts/assets/prepare-r9-sorter-box.py
```

`PACKAGE` is the read-only unpacked delivery directory (containing `tasks.json`), and `CAPTURES` is a separate source-capture output directory. Captures run as a cluster job with a fresh process per recording; the import reads only verified captures. The new sorting box is written last by `prepare-r9-sorter-box.py`, which must run after the import, the finite pad surfaces (`apply_finger_pads`) and `import-real-replay-calibration.py` have written `appearance-calibrated/`; the recipe pins the print and all 10 inputs by digest, so after regenerating upstream the digests in the recipe must be updated first. When only the sorting box changes, running the last command on the currently published development tree is enough. After a change, publish a new version as described in [assets.md](../../../docs/assets.md).
