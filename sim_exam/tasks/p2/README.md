# P2 Shape Sorter

The arms drop triangular, square, round, star and hexagonal wooden blocks through the matching shaped holes of a sorting box. Abilities tested: vision and precision.

## Overview

- The sorting box is a row of independent cavities along the y direction at x = 0.30 m; each cavity's lid has one shaped hole with a chamfered rim. The shape blocks lie on the table in front of and beside the box.
- Each block must go through the hole of its own shape and stay in the matching cavity after release. A block dropped through another hole falls into another cavity and cannot be retrieved.
- The three levels shrink the blocks and clearance step by step: block width 54 → 36 → 25.2 mm, clearance 6 → 3 → 1.5 mm. From L2 the block orientation is random and must be aligned about the vertical axis; all three levels must be dropped in the random order shown on the tabletop order card; L3 also requires recognising two distractors that are 20% wider and leaving them on the table.
- Goal hint: behind the box there is always an order card of the chosen goal (texture 1500 x 1050, only coloured shapes and arrows). The English instruction of L1/L2 also states the drop order; in L3 the order is only on the card. The policy observation contains no reference image. The instruction also gives the level's contact-force limit `force_ref`, and L3 states the number of oversized pieces and how much wider they are.
- The quality metric penalises forcing: if the peak contact force of a block against the lid or the dividers, while a robot is in contact with that block, exceeds `force_ref`, the episode cannot succeed. Contacts the block makes with the hole rim or dividers on its own after release do not count.

## Scene and objects

| Object | Description |
|---|---|
| `block_<shape>` | straight prism with a regular-polygon cross-section; outline width and height are both `block_width_m`; triangle red, square blue, circle yellow, star green, hexagon purple |
| `oversized_<shape>` (L3) | oversized square and star: width x1.20, height unchanged, same colour as the correct piece |
| `sorter_<shape>_lid_<i>` | 6 mm thick lid; the hole is a same-shape outline of width `block_width_m + hole_gap_m`, with a `hole_chamfer_m` chamfer widening the rim |
| `sorter_base`, `sorter_panel_*` | 6 mm base plate and dividers, one independent cavity under each hole |
| `goal_card_<i>` | 480 x 340 mm order card behind the box at (0.50, 0), printing only the chosen goal |

- Box: L1 3 cells, 82 x 246 mm; L2 5 cells, 60 x 300 mm; L3 5 cells, 54 x 270 mm (each cell edge is `2 x max(27 mm, width/2 + gap/2 + chamfer + 9 mm)`); lid top 75 / 57 / 46 mm above the table. Seen from the robot the cavities run left to right (+y to −y) in shape-catalogue order.
- Geometry: the star's collision body is 5 pointed triangles plus a central pentagon; the three tips of the triangle are cut with small flats 4.5% of the width so fingers are not pinching a zero-area tip; the round block is a cylinder and only its axis needs aligning. Wood density 580 kg/m^3.
- Staging: five positions (0.17, 0.14), (0.17, −0.14), (0.14, 0), (0.29, 0.23), (0.29, −0.23) are assigned randomly to the shapes (L1 uses only the first three), the block bottom 0.5 mm above the table; in L3 the oversized square is at (0.16, −0.27) and the oversized star at (0.16, 0.27).
- The three working cameras use the real-rig calibration of the shared workbench; the task does not reposition the top camera. The wrist cameras can look at the order card actively.
- The order card's far edge fell outside the image under the calibrated camera pose (the old layout depended on a task-specific raised and advanced top camera), so the card stays 480 x 340 mm and its centre moved from x = 0.57 m to x = 0.50 m so that all four corners stay in the calibrated field of view; box, blocks, clearance and scoring are unchanged.
- Physics: `mujoco` tier (arm contact settings not overridden), substeps 1 ms for L1/L2 and 0.5 ms for L3; control interpolation `linear`; both arms use `robot/piper/piper.urdf` (see [robot.md](../../../docs/robot.md)).
- Layout parameters are in [task.yaml](task.yaml); the expanded initial scenes are in [scenes/](scenes/).

## Levels

<!-- generated:levels begin -->
| Level | Name | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|---|
| L1 | 54 mm · pre-aligned | 6 mm | 15° | 230 s | 184 s | static | 1 ms | 0.5 |
| L2 | 36 mm · turn to align | 3 mm | 5° | 410 s | 328 s | static | 1 ms | 0.5 |
| L3 | 25 mm · order and size discrimination | 1.5 mm | 3° | 380 s | 304 s | static | 0.5 ms | 0.5 |
<!-- generated:levels end -->

Difficulty ladder: L1 has three large 54 mm blocks, already aligned with their holes and only needing translation; L2 adds the star and hexagon, shrinks the blocks to 36 mm with 3 mm clearance, and randomises the initial yaw within ±180 degrees so the block must be aligned precisely about the vertical axis; L3 shrinks the blocks to 25.2 mm with 1.5 mm clearance, reduces the substep to 0.5 ms, requires dropping in the order of the order card, and requires recognising and leaving two oversized pieces; the order is printed only on the tabletop card and is not in the instruction. The hole chamfers are 2 / 1.5 / 1 mm, and the lateral capture range (half the clearance plus the chamfer) is 5 / 3 / 1.75 mm.

The position and pose tolerances in the table are not used by the P2 judgement: entering the cavity is judged geometrically (see below).

## Goals and scoring

<!-- generated:goals begin -->
**L1**: 2 goal variants (seed 0, test split)

- Variant 0 (`sequence_0`, All shapes · order 1): Put every wooden shape block into the hole of the same shape on the light wooden sorter box in front of you, one block at a time in this order: red triangle, then yellow circle, then blue square. The same sequence is drawn from left to right, joined by arrows, on the card lying flat on the table beyond the sorter. Pick up each block, turn it about its vertical axis until it lines up with its hole, lower it in without pressing on the lid or walls (keep every contact force under 20 N) and release it so it drops into its compartment and comes to rest. A block in a wrong hole cannot be taken out.
- Variant 1 (`sequence_1`, All shapes · order 2): Put every wooden shape block into the hole of the same shape on the light wooden sorter box in front of you, one block at a time in this order: yellow circle, then blue square, then red triangle. The same sequence is drawn from left to right, joined by arrows, on the card lying flat on the table beyond the sorter. Pick up each block, turn it about its vertical axis until it lines up with its hole, lower it in without pressing on the lid or walls (keep every contact force under 20 N) and release it so it drops into its compartment and comes to rest. A block in a wrong hole cannot be taken out.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `grasp_triangle` | 0.133 | `held` | — | Grasp the triangle |
| `insert_triangle` | 0.2 | `in_cavity` | `grasp_triangle` | Insert the triangle into its hole; strict order |
| `grasp_circle` | 0.133 | `held` | `insert_triangle` | Grasp the circle |
| `insert_circle` | 0.2 | `in_cavity` | `grasp_circle`, `insert_triangle` | Insert the circle into its hole; strict order |
| `grasp_square` | 0.133 | `held` | `insert_circle` | Grasp the square |
| `insert_square` | 0.2 | `in_cavity` | `grasp_square`, `insert_circle` | Insert the square into its hole; strict order |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `grasp_circle` | 0.133 | `held` | — | Grasp the circle |
| `insert_circle` | 0.2 | `in_cavity` | `grasp_circle` | Insert the circle into its hole; strict order |
| `grasp_square` | 0.133 | `held` | `insert_circle` | Grasp the square |
| `insert_square` | 0.2 | `in_cavity` | `grasp_square`, `insert_circle` | Insert the square into its hole; strict order |
| `grasp_triangle` | 0.133 | `held` | `insert_square` | Grasp the triangle |
| `insert_triangle` | 0.2 | `in_cavity` | `grasp_triangle`, `insert_square` | Insert the triangle into its hole; strict order |

Additional success conditions: `sorter_complete`; quality metric: `insertion_force`.

**L2**: 2 goal variants (seed 0, test split)

- Variant 0 (`sequence_0`, All shapes · order 1): Put every wooden shape block into the hole of the same shape on the light wooden sorter box in front of you, one block at a time in this order: blue square, then yellow circle, then red triangle, then green five-pointed star, then purple hexagon. The same sequence is drawn from left to right, joined by arrows, on the card lying flat on the table beyond the sorter. Pick up each block, turn it about its vertical axis until it lines up with its hole, lower it in without pressing on the lid or walls (keep every contact force under 15 N) and release it so it drops into its compartment and comes to rest. A block in a wrong hole cannot be taken out.
- Variant 1 (`sequence_1`, All shapes · order 2): Put every wooden shape block into the hole of the same shape on the light wooden sorter box in front of you, one block at a time in this order: purple hexagon, then green five-pointed star, then blue square, then yellow circle, then red triangle. The same sequence is drawn from left to right, joined by arrows, on the card lying flat on the table beyond the sorter. Pick up each block, turn it about its vertical axis until it lines up with its hole, lower it in without pressing on the lid or walls (keep every contact force under 15 N) and release it so it drops into its compartment and comes to rest. A block in a wrong hole cannot be taken out.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `grasp_square` | 0.08 | `held` | — | Grasp the square |
| `insert_square` | 0.12 | `in_cavity` | `grasp_square` | Insert the square into its hole; strict order |
| `grasp_circle` | 0.08 | `held` | `insert_square` | Grasp the circle |
| `insert_circle` | 0.12 | `in_cavity` | `grasp_circle`, `insert_square` | Insert the circle into its hole; strict order |
| `grasp_triangle` | 0.08 | `held` | `insert_circle` | Grasp the triangle |
| `insert_triangle` | 0.12 | `in_cavity` | `grasp_triangle`, `insert_circle` | Insert the triangle into its hole; strict order |
| `grasp_star` | 0.08 | `held` | `insert_triangle` | Grasp the five-pointed star |
| `insert_star` | 0.12 | `in_cavity` | `grasp_star`, `insert_triangle` | Insert the five-pointed star into its hole; strict order |
| `grasp_hexagon` | 0.08 | `held` | `insert_star` | Grasp the hexagon |
| `insert_hexagon` | 0.12 | `in_cavity` | `grasp_hexagon`, `insert_star` | Insert the hexagon into its hole; strict order |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `grasp_hexagon` | 0.08 | `held` | — | Grasp the hexagon |
| `insert_hexagon` | 0.12 | `in_cavity` | `grasp_hexagon` | Insert the hexagon into its hole; strict order |
| `grasp_star` | 0.08 | `held` | `insert_hexagon` | Grasp the five-pointed star |
| `insert_star` | 0.12 | `in_cavity` | `grasp_star`, `insert_hexagon` | Insert the five-pointed star into its hole; strict order |
| `grasp_square` | 0.08 | `held` | `insert_star` | Grasp the square |
| `insert_square` | 0.12 | `in_cavity` | `grasp_square`, `insert_star` | Insert the square into its hole; strict order |
| `grasp_circle` | 0.08 | `held` | `insert_square` | Grasp the circle |
| `insert_circle` | 0.12 | `in_cavity` | `grasp_circle`, `insert_square` | Insert the circle into its hole; strict order |
| `grasp_triangle` | 0.08 | `held` | `insert_circle` | Grasp the triangle |
| `insert_triangle` | 0.12 | `in_cavity` | `grasp_triangle`, `insert_circle` | Insert the triangle into its hole; strict order |

Additional success conditions: `sorter_complete`; quality metric: `insertion_force`.

**L3**: 2 goal variants (seed 0, test split)

- Variant 0 (`sequence_0`, Order 1): Put 5 of the wooden shape blocks into the holes of the same shape on the light wooden sorter box in front of you, one at a time, in the order drawn from left to right, joined by arrows, on the card lying flat on the table beyond the sorter. The other 2 blocks are oversized copies, 20 percent wider, that do not fit: leave them lying on the table and never let them touch the sorter. Pick up each block, turn it to line it up with its hole, lower it in without pressing on the lid or walls (keep every contact force under 10 N) and release it so it comes to rest inside its compartment.
- Variant 1 (`sequence_1`, Order 2): Put 5 of the wooden shape blocks into the holes of the same shape on the light wooden sorter box in front of you, one at a time, in the order drawn from left to right, joined by arrows, on the card lying flat on the table beyond the sorter. The other 2 blocks are oversized copies, 20 percent wider, that do not fit: leave them lying on the table and never let them touch the sorter. Pick up each block, turn it to line it up with its hole, lower it in without pressing on the lid or walls (keep every contact force under 10 N) and release it so it comes to rest inside its compartment.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `grasp_triangle` | 0.08 | `held` | — | Grasp the triangle |
| `insert_triangle` | 0.1 | `in_cavity` | `grasp_triangle` | Insert the triangle into its hole; strict order |
| `grasp_square` | 0.08 | `held` | `insert_triangle` | Grasp the square |
| `insert_square` | 0.1 | `in_cavity` | `grasp_square`, `insert_triangle` | Insert the square into its hole; strict order |
| `grasp_star` | 0.08 | `held` | `insert_square` | Grasp the five-pointed star |
| `insert_star` | 0.1 | `in_cavity` | `grasp_star`, `insert_square` | Insert the five-pointed star into its hole; strict order |
| `grasp_hexagon` | 0.08 | `held` | `insert_star` | Grasp the hexagon |
| `insert_hexagon` | 0.1 | `in_cavity` | `grasp_hexagon`, `insert_star` | Insert the hexagon into its hole; strict order |
| `grasp_circle` | 0.08 | `held` | `insert_hexagon` | Grasp the circle |
| `insert_circle` | 0.1 | `in_cavity` | `grasp_circle`, `insert_hexagon` | Insert the circle into its hole; strict order |
| `skip_oversized` | 0.1 | `oversized_left` | `insert_triangle` | Leave the oversized distractors; judged at the end only |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `grasp_circle` | 0.08 | `held` | — | Grasp the circle |
| `insert_circle` | 0.1 | `in_cavity` | `grasp_circle` | Insert the circle into its hole; strict order |
| `grasp_star` | 0.08 | `held` | `insert_circle` | Grasp the five-pointed star |
| `insert_star` | 0.1 | `in_cavity` | `grasp_star`, `insert_circle` | Insert the five-pointed star into its hole; strict order |
| `grasp_triangle` | 0.08 | `held` | `insert_star` | Grasp the triangle |
| `insert_triangle` | 0.1 | `in_cavity` | `grasp_triangle`, `insert_star` | Insert the triangle into its hole; strict order |
| `grasp_hexagon` | 0.08 | `held` | `insert_triangle` | Grasp the hexagon |
| `insert_hexagon` | 0.1 | `in_cavity` | `grasp_hexagon`, `insert_triangle` | Insert the hexagon into its hole; strict order |
| `grasp_square` | 0.08 | `held` | `insert_hexagon` | Grasp the square |
| `insert_square` | 0.1 | `in_cavity` | `grasp_square`, `insert_hexagon` | Insert the square into its hole; strict order |
| `skip_oversized` | 0.1 | `oversized_left` | `insert_circle` | Leave the oversized distractors; judged at the end only |

Additional success conditions: `sorter_complete`; quality metric: `insertion_force`.
<!-- generated:goals end -->

- Each shape has two checkpoints: `grasp_<shape>` (`held`, a stable grasp) and `insert_<shape>` (`in_cavity`, requiring that the block was grasped first). Grasps total 0.4 and insertions 0.6; in L3 insertions total 0.5, plus `skip_oversized` at 0.1.
- Grasps are also credited in order: the prerequisite of `grasp_<shape>` is the previous block's `insert_*` in the order, and only grasping the block that is currently due counts (it does not cause failure; grasping after the previous block is inserted is credited). In L3 the prerequisite of `skip_oversized` is the first block's `insert_*`: the oversized pieces are on the table from the start, so these 0.1 are not awarded when no block has been inserted.
- Predicate `in_cavity`: the block is not held, all vertices of its collision body are inside the box-shaped region of the matching cavity (cell half-width minus 4 mm, from the base plate to the underside of the lid, leaving only 0.15 mm margin, so passing through a wall cannot satisfy it), and it has been at rest for 0.3 s. The centre of mass crossing the hole does not count.
- Wrong hole: each time a block enters a cavity that does not match it, its own `insert_<shape>` gets one retry (1-point penalty); the checkpoint fails after 4 retries, and a wrongly dropped block cannot be taken out.
- All three levels require the order: `insert_*` requires the previous shape to be inserted already and is marked `strict_order`; entering the correct cavity early also fails that checkpoint. The two goal variants draw different permutations per seed; the card, instruction and checkpoint dependency chain come from the same data.
- Predicate `oversized_left` (L3, judged after all other checkpoints are complete or failed): the two oversized pieces were never touched with more than 0.01 N force against any part of the box, are not held, have been at rest for 0.3 s, their lowest point is no more than 2 mm above the table, and they are still within the tabletop.
- Extra success condition `sorter_complete`: all correct-size blocks are in their cavities and `oversized_left` holds.
- Quality metric `insertion_force`: only in physics substeps in which some robot part (link or finger) exerts contact force on the block, take the peak of the summed contact force between the block and the lid and dividers, form the tolerance kernel against `force_ref` (20 N for L1, 15 N for L2, 10 N for L3), and average over the blocks that achieved `insert_*`; Q = 0 when no block was inserted. Collisions of the block with the hole rim and dividers while it falls after release are not counted; the impact of landing at the bottom of the cavity is reported separately as `cavity_landing_peak_forces_n` and likewise does not count towards quality. Success requires Q = 1, i.e. every block's peak is within `force_ref`; the peak only grows, so one exceedance makes success impossible. The additional quantity `peak_force_quality` averages over all blocks (untouched blocks count as 1). All three levels also report the measured insertion order and the order accuracy. `sorter_contact_peaks` reports all contact forces: separated by part (`lid`, `panel` divider, `base` base plate) and by whether a robot was in contact with the block at the time (`robot`/`free`), with the peak and the time of each; only the `robot` parts of `lid` and `panel` enter the quality.
- The total-score formula, retries and the meaning of `strict_order` are in [evaluation.md](../../../docs/evaluation.md).

Block already in the cavity but still failed on quality → quality originally counted the contact force of the block against lid and dividers over the whole episode, and after release the falling block grazing the hole wall already produced 20.5-22.5 N; per-part diagnosis showed that nearly all exceedances of `force_ref` were on the lid, about half of them with no robot in contact with the block, and impacts on the dividers after release stayed under 20 N → quality counts only contact force while a robot is in contact with the block; `force_ref` and the in-cavity predicate are unchanged; a robot pressing a block down on the hole rim while holding it (measured 20-115 N) still fails.

## Randomisation and splits

- Position, orientation and goal order use independent random streams; the seed determines the staging-slot permutation and a ±8 mm position perturbation. L2/L3 yaw is random within ±180 degrees, L1 stays pre-aligned; in L3 each oversized piece swaps staging position with the same-shape correct piece with probability one half.
- The two goal variants share the initial physical layout and draw different drop permutations; all three levels score by order. The order card is a CPU drawing recipe stored in the scene and rebuilt from the current permutation, so losing the cache does not affect replay.
- train/test: geometry, colours and layout distribution are the same; the wood-grain textures come from different crops of the same photographed wood (`common/wood-pbr/<split>/`), as in P1.

## Design notes

- **Independent cavities**: one cavity under each hole, so a wrong hole is measured directly (which cavity the block fell into); the in-cavity judgement looks at the whole geometry, not at the centre of mass crossing a plane.
- **Clearance and chamfer**: `hole_gap_m` is the total clearance on the outline width, and the star's points also have this clearance; the chamfer widens the rim and gives a capture range for alignment error.
- **Insertion force counts only robot pressure**: forcing is a robot pressing a block against the rim or side wall; with no robot part touching the block, the robot cannot load the box through it. After a normal release the impact of the free-falling block at the bottom of the cavity already exceeds `force_ref`, and grazing the hole wall while falling may too; those collisions either leave the block stuck on the rim (the in-cavity checkpoint then does not hold anyway) or do not impede entering the cavity, so they are only reported separately and do not count towards quality.
- **Oversized pieces**: 20% wider (30.24 mm in L3 against a 26.7 mm hole) so they cannot go in; each seed swaps them with the same-shape correct piece with probability one half, so the position does not reveal which one is to be left. The correct piece's staging position is assigned randomly with the other blocks, so the two are not necessarily on the same side.
- **One card**: each scene has only the card of the chosen goal (1500 x 1050 pixels, only coloured shapes and arrows, no text), viewed from the top camera with arrows pointing left to right. All three levels draw the chosen goal's random order.
- **Small blocks**: the blocks to be inserted in L3 are all lighter than 10 g, so soft-contact penetration of small pieces matters; the grip-force settings in `task.yaml` (`grasp_preload_n`) keep the grasp of such pieces stable.

## Assets and regeneration

| Asset | Generator |
|---|---|
| `common/wood-pbr/<split>/paint/<colour>.png` (shape blocks, satin painted wood), `common/wood-pbr/<split>/wood/cream.png` (sorting box, varnished raw wood), each with normal and metallic/roughness maps; shared with P1 and P4 | `scripts/assets/prepare-wood-materials.py` |
| per-episode order-card recipe (stored in the scene, raster image written to the cache) | `sim_exam/tasks/p2/cards.py` |

- The appearance changes only the visuals (`appearance.py`): the visual mesh is the collision body, wood grain is applied by metric box projection (`sim_exam.tasks.common.wood_appearance`, the same as the P1 bricks), and mass, friction and collision geometry are unchanged. The grain comes from Poly Haven's `wood_table_001` (CC0).
- The lid segments, dividers and base plate of the sorting box are separate rigid bodies; the texture offset is anchored in world coordinates and the grain runs along the box's long edge (y), so the lid tops read as one continuous plank.
- The shape blocks used to have a dedicated GLB (512 px grain, 0.42 m tiling, weak texture gain) that looked nearly flat in close-ups → the shared wood textures have higher resolution and stronger grain → the blocks now use P1's shared painted-wood material, and no P2-specific appearance asset is needed.
- The order card is determined by the drawing recipe in the scene and the digest of the font source; at run time only the cache is written, never published assets.
