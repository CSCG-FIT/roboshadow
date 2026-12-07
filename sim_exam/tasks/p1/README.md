# P1 Block Building

Looking at a picture card, the arms pick the blocks of the right shape, size and colour out of a pile of measured wooden bricks and build a small model: a house, a giraffe, a two-tower castle. Abilities tested: vision, precision and long horizon.

## Overview

- The build area is centred at (0.25, 0) m on a 1 mm thick printed paper base mat; the brick pile is spread over staging slots in front of and beside the build area.
- Each level has one brick pile and two hand-designed builds (goal variants). Both builds share exactly the same physical initial state; a build does not necessarily use the whole pile, and L2/L3 add distractors of the wrong colour or size.
- The bricks are the seven geometries of the real brick set (`brick_000`-`brick_006`) plus four procedurally generated wooden blocks (hexagonal prism, trapezoid prism, inverted-T block, L block). Colours are specified by the build and swapped as a whole set per seed (`color_schemes`). In L1/L2 some bricks of the build change shape per seed (the `shapes` groups of `task.yaml`), and every seed adds one procedurally generated shape that is not in the pile as a distractor.
- The goal is printed on the table only: one picture card of the chosen build (the policy observation contains no reference image). The English instruction describes where the card lies and its viewpoint (the finished build seen from the robot's front-right and above), the bottom-layer outline and front arrow printed on the mat, and the level tolerance and settle time.
- Judging is per brick: the right shape, size and pose relative to the reference brick earns half of its score, the right colour the other half; the bottom layer must sit on the printed outline on the mat; finally the build is released and must stand still for 2 s.
- Flipping, grasping, carrying and placing are all done through physical contact.

## Scene and objects

| Kind (`kind`) | Measured brick | Size (1.0x, mm) | Use in the builds |
|---|---|---|---|
| `cube` cube | `brick_006` | 29.6 x 29.6 x 29.8 | walls, tree trunk, neck, cab, boiler, bridge piers |
| `rect_plate` rectangular slab | `brick_002` | 59.9 x 15.0 x 30.0 | laid flat as eaves, tree crown, body, chassis, curtain wall, balcony, bridge deck |
| `square_plate` square slab | `brick_001` | 29.7 x 14.7 x 29.7 | stood on edge as tail, chimney, flagpole, lamp post, centre post |
| `triangle` triangular prism | `brick_004` | 42.0 x 30.0 x 20.9 | roof, tree crown, cowcatcher, counterweight, bridge end |
| `half_cylinder` half cylinder | `brick_000` | 36.2 x 29.7 x 18.1 | head, cab roof, gate-tower dome |
| `arch` arch | `brick_003` | 59.6 x 29.9 x 29.9, opening radius 19.9 | legs, wheels, archway, bridge arch |
| `cylinder` cylinder | `brick_005` | dia. 30.4 x 59.6 | tower |
| `hex_prism` hexagonal prism | procedural | across flats 29.6 x across corners 34.2 x 29.8 | L1 wall/trunk, L2 neck/cab/boiler (replaces the cube); shape distractor |
| `trapezoid` trapezoid prism | procedural | base 42 / top 16 x 30 x 20.9 | L1 roof/crown, L2 cowcatcher (replaces the triangle); shape distractor |
| `t_block` inverted-T block | procedural | base plate 42 x 10, stem width 14, height 20, thickness 30 | L1 roof/crown (replaces the triangle); shape distractor |
| `l_block` L block | procedural | base plate 42 x 10, stem at one end width 12, height 20, thickness 30 | L1 roof/crown (replaces the triangle); shape distractor |

- Measured bricks look like their STL meshes; their collision bodies are analytic shapes fitted to the same bounding box: boxes, cylinders, straight prisms with triangular or half-round cross-section, and the arch built from two boxes plus eight vertical strips (the opening stays empty). Procedural blocks are generated from the `procedural_bricks` sizes in `task.yaml` as convex prisms or two boxes; their appearance is the collision body itself, so no asset file is needed. L1 scales all bricks by 1.5. Wood density is 580 kg/m^3.
- `base_mat`: a static 1 mm paper covering the union of the two builds' bottom-layer outlines, expanded by 30 mm; it prints only the contact outlines of the chosen build's bottom bricks (an arch prints only its two feet), with a small arrow on the robot side marking the build's front.
- `goal_card_<i>`: a static 320 x 240 mm picture card, centred behind the build area at (0.54, 0) and rotated -90 degrees so the picture reads upright from the robot's side; all four corners lie inside the calibrated top-camera image. Only the card of the chosen build is placed; its top-left corner prints the level, variant number and build ID (e.g. `L3 · 1 · CASTLE`).
- There are 19 staging slots: three rows at x = 0.17 / 0.29 / 0.41 m, each with y = ±0.24 / ±0.43 / +0.60 m (no -0.60 m on the right side, which is outside the top-camera image), plus (0.17, ±0.16) and (0.33, ±0.13) beside the build for square slabs that must end up high on the build. Every brick on any slot lies completely inside the calibrated top-camera image. A pile entry can pin its slot with `lane`; the rest fill free slots in order, distractors last.
- Physics: `mujoco` tier, arm contact stiffness 200000, damping 1000, 1 ms substeps; control interpolation `linear`; both arms use `robot/piper/piper.urdf` (see [robot.md](../../../docs/robot.md)).
- All layout parameters and build templates are in [task.yaml](task.yaml); the expanded initial scenes are in [scenes/](scenes/).

## Levels

<!-- generated:levels begin -->
| Level | Name | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|---|
| L1 | Basic pick and place: small house / small tree | 15 mm | 15° | 240 s | 192 s | static | 1 ms | 0.5 |
| L2 | Turning over and telling colours apart: giraffe / small train | 8 mm | 10° | 600 s | 480 s | static | 1 ms | 0.5 |
| L3 | Support order and counterweights: twin-tower castle / arch bridge | 8 mm | 10° | 1130 s | 904 s | static | 1 ms | 0.5 |
<!-- generated:levels end -->

Difficulty ladder: L1 scales the bricks by 1.5; the two wall/trunk bricks are, per seed, both cubes or both hexagonal prisms, the roof/crown is a triangle, trapezoid, inverted-T or L block (8 combinations per build); the bricks start in the orientation used in the build and only need to be translated; tolerance 15 mm / 15 degrees; one shape distractor (the same green as the roof, placed on an outer staging slot at y = ±0.43 m). L2 returns to the original size and tightens the tolerance to 8 mm / 10 degrees; the arch, rectangular slabs and half cylinder start in a different orientation from the build and must be turned upright on the table first; the two cubes are, per seed, both cubes or both hexagonal prisms, the cowcatcher is a triangle or trapezoid (4 combinations); there are 3 wrong-colour distractors (the triangle among them in a similar red) and 1 shape distractor in the same yellow as the neck. L3 adds the build order imposed by arches, spans and overhanging counterweights: of the 14-brick pile, 5 must be flipped, and the distractors are 2 similar-colour bricks and 2 bricks scaled by 1.12.

| Level | Brick pile | Build 0 | Build 1 |
|---|---|---|---|
| L1 | cube or hexagonal prism x2, rectangular slab, one of triangle/trapezoid/T/L block | House: two cube walls with a door gap, a rectangular slab laid flat as eaves, a triangle as roof | Tree: two cubes stacked as trunk, a rectangular slab and a triangle as two crown layers |
| L2 | arch, rectangular slab, cube or hexagonal prism x2, half cylinder, square slab, triangle or trapezoid | Giraffe (6 bricks): the arch is the four legs, the rectangular slab the body, two cubes the neck, the half cylinder the head, the square slab the tail | Train (7 bricks): the arch is the wheels, the rectangular slab the chassis, cubes the cab and boiler, the half cylinder the cab roof, the square slab the chimney, the triangle the cowcatcher |
| L3 | arch, cylinder x2, cube x2, rectangular slab x3, triangle x2, square slab x3, half cylinder | Two-tower castle (11 bricks): two round towers flank an archway, a curtain wall over the gate carries a half-round dome; each tower top has a balcony slab projecting outward, a triangular counterweight on its inner end and a flagpole on its outer end | Arch bridge (10 bricks): two bridge-deck spans each rest on a pier and the arch, a centre post stands on the arch crown, two lamp posts on the decks, a triangular bridge end at each end |

## Goals and scoring

<!-- generated:goals begin -->
**L1**: 2 goal variants (seed 0, test split)

- Variant 0 (`house`): Build the house shown on the picture card lying flat on the table beyond the paper mat, centred in front of you; the card shows the finished build from your front-right and above. Use blocks of the same shape, size and colour as in the picture; not every block on the table is needed. Stand the bottom blocks on the outlines printed on the paper mat, with the build's front facing you where the small arrow on the mat's near edge points. Every block must end within 15 mm and 15 degrees of its place in the picture. Then release the build and keep the grippers off it while it stands still for 2 s.
- Variant 1 (`tree`): Build the tree shown on the picture card lying flat on the table beyond the paper mat, centred in front of you; the card shows the finished build from your front-right and above. Use blocks of the same shape, size and colour as in the picture; not every block on the table is needed. Stand the bottom blocks on the outlines printed on the paper mat, with the build's front facing you where the small arrow on the mat's near edge points. Every block must end within 15 mm and 15 degrees of its place in the picture. Then release the build and keep the grippers off it while it stands still for 2 s.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `cube_a_geometry` | 0.15 | `construction_placed` | — | Wall 1 · shape and position |
| `cube_a_color` | 0.15 | `construction_placed` | — | Wall 1 · colour |
| `cube_b_geometry` | 0.15 | `construction_placed` | — | Wall 2 · shape and position |
| `cube_b_color` | 0.15 | `construction_placed` | — | Wall 2 · colour |
| `slab_geometry` | 0.075 | `construction_placed` | `cube_a_geometry`, `cube_b_geometry` | Eaves 3 · shape and position |
| `slab_color` | 0.075 | `construction_placed` | `cube_a_geometry`, `cube_b_geometry` | Eaves 3 · colour |
| `roof_geometry` | 0.05 | `construction_placed` | `slab_geometry` | Roof 4 · shape and position |
| `roof_color` | 0.05 | `construction_placed` | `slab_geometry` | Roof 4 · colour |
| `final_stable` | 0.15 | `construction_stable` | `cube_a_geometry`, `cube_a_color`, `cube_b_geometry`, `cube_b_color`, `slab_geometry`, `slab_color`, `roof_geometry`, `roof_color` | Finished build stable |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `cube_a_geometry` | 0.204 | `construction_placed` | — | Trunk 1 · shape and position |
| `cube_a_color` | 0.204 | `construction_placed` | — | Trunk 1 · colour |
| `cube_b_geometry` | 0.102 | `construction_placed` | `cube_a_geometry` | Trunk 2 · shape and position |
| `cube_b_color` | 0.102 | `construction_placed` | `cube_a_geometry` | Trunk 2 · colour |
| `slab_geometry` | 0.068 | `construction_placed` | `cube_b_geometry` | Canopy 3 · shape and position |
| `slab_color` | 0.068 | `construction_placed` | `cube_b_geometry` | Canopy 3 · colour |
| `roof_geometry` | 0.051 | `construction_placed` | `slab_geometry` | Canopy 4 · shape and position |
| `roof_color` | 0.051 | `construction_placed` | `slab_geometry` | Canopy 4 · colour |
| `final_stable` | 0.15 | `construction_stable` | `cube_a_geometry`, `cube_a_color`, `cube_b_geometry`, `cube_b_color`, `slab_geometry`, `slab_color`, `roof_geometry`, `roof_color` | Finished build stable |

Additional success conditions: `construction_complete`; quality metric: `construction_quality`.

**L2**: 2 goal variants (seed 0, test split)

- Variant 0 (`giraffe`): Build the giraffe shown on the picture card lying flat on the table beyond the paper mat; the card shows the finished build from your front-right and above. Use blocks of the same shape, size and colour as in the picture. Some blocks start lying on their side and must be turned upright first, and some are distractors with a similar colour or another shape. Stand the bottom blocks on the outlines printed on the paper mat, front facing you where the mat's arrow points. Every block must end within 8 mm and 10 degrees of its place in the picture. Then release the build and keep the grippers off it while it stands still for 2 s.
- Variant 1 (`train`): Build the train shown on the picture card lying flat on the table beyond the paper mat; the card shows the finished build from your front-right and above. Use blocks of the same shape, size and colour as in the picture. Some blocks start lying on their side and must be turned upright first, and some are distractors with a similar colour or another shape. Stand the bottom blocks on the outlines printed on the paper mat, front facing you where the mat's arrow points. Every block must end within 8 mm and 10 degrees of its place in the picture. Then release the build and keep the grippers off it while it stands still for 2 s.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `arch_geometry` | 0.184 | `construction_placed` | — | Legs 1 · shape and position |
| `arch_color` | 0.184 | `construction_placed` | — | Legs 1 · colour |
| `slab_geometry` | 0.092 | `construction_placed` | `arch_geometry` | Body 2 · shape and position |
| `slab_color` | 0.092 | `construction_placed` | `arch_geometry` | Body 2 · colour |
| `plate_geometry` | 0.041 | `construction_placed` | `slab_geometry` | Tail 3 · shape and position |
| `plate_color` | 0.041 | `construction_placed` | `slab_geometry` | Tail 3 · colour |
| `cube_a_geometry` | 0.041 | `construction_placed` | `slab_geometry` | Neck 4 · shape and position |
| `cube_a_color` | 0.041 | `construction_placed` | `slab_geometry` | Neck 4 · colour |
| `cube_b_geometry` | 0.031 | `construction_placed` | `cube_a_geometry` | Neck 5 · shape and position |
| `cube_b_color` | 0.031 | `construction_placed` | `cube_a_geometry` | Neck 5 · colour |
| `dome_geometry` | 0.037 | `construction_placed` | `cube_b_geometry` | Head 6 · shape and position |
| `dome_color` | 0.037 | `construction_placed` | `cube_b_geometry` | Head 6 · colour |
| `final_stable` | 0.15 | `construction_stable` | `arch_geometry`, `arch_color`, `slab_geometry`, `slab_color`, `plate_geometry`, `plate_color`, `cube_a_geometry`, `cube_a_color`, `cube_b_geometry`, `cube_b_color`, `dome_geometry`, `dome_color` | Finished build stable |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `wedge_geometry` | 0.094 | `construction_placed` | — | Cowcatcher 1 · shape and position |
| `wedge_color` | 0.094 | `construction_placed` | — | Cowcatcher 1 · colour |
| `arch_geometry` | 0.14 | `construction_placed` | — | Wheels 2 · shape and position |
| `arch_color` | 0.14 | `construction_placed` | — | Wheels 2 · colour |
| `slab_geometry` | 0.07 | `construction_placed` | `arch_geometry` | Chassis 3 · shape and position |
| `slab_color` | 0.07 | `construction_placed` | `arch_geometry` | Chassis 3 · colour |
| `cube_a_geometry` | 0.031 | `construction_placed` | `slab_geometry` | Cab 4 · shape and position |
| `cube_a_color` | 0.031 | `construction_placed` | `slab_geometry` | Cab 4 · colour |
| `cube_b_geometry` | 0.031 | `construction_placed` | `slab_geometry` | Boiler 5 · shape and position |
| `cube_b_color` | 0.031 | `construction_placed` | `slab_geometry` | Boiler 5 · colour |
| `dome_geometry` | 0.035 | `construction_placed` | `cube_a_geometry` | Cab roof 6 · shape and position |
| `dome_color` | 0.035 | `construction_placed` | `cube_a_geometry` | Cab roof 6 · colour |
| `plate_geometry` | 0.023 | `construction_placed` | `cube_b_geometry` | Chimney 7 · shape and position |
| `plate_color` | 0.023 | `construction_placed` | `cube_b_geometry` | Chimney 7 · colour |
| `final_stable` | 0.15 | `construction_stable` | `wedge_geometry`, `wedge_color`, `arch_geometry`, `arch_color`, `slab_geometry`, `slab_color`, `cube_a_geometry`, `cube_a_color`, `cube_b_geometry`, `cube_b_color`, `dome_geometry`, `dome_color`, `plate_geometry`, `plate_color` | Finished build stable |

Additional success conditions: `construction_complete`; quality metric: `construction_quality`.

**L3**: 2 goal variants (seed 0, test split)

- Variant 0 (`castle`): Build the castle shown on the picture card lying flat on the table beyond the paper mat; the card shows the finished build from your front-right and above. Use blocks of the same shape, size and colour as in the picture: some blocks start on their side, and some distractors have a similar colour or are slightly larger. Stand the bottom blocks on the outlines printed on the paper mat, front facing you where the mat's arrow points, and choose an order in which every block stays put when you let go. Every block must end within 8 mm and 10 degrees of its place in the picture; finish with the grippers off the build while it stands still for 2 s.
- Variant 1 (`bridge`): Build the bridge shown on the picture card lying flat on the table beyond the paper mat; the card shows the finished build from your front-right and above. Use blocks of the same shape, size and colour as in the picture: some blocks start on their side, and some distractors have a similar colour or are slightly larger. Stand the bottom blocks on the outlines printed on the paper mat, front facing you where the mat's arrow points, and choose an order in which every block stays put when you let go. Every block must end within 8 mm and 10 degrees of its place in the picture; finish with the grippers off the build while it stands still for 2 s.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `arch_geometry` | 0.085 | `construction_placed` | — | Gateway 1 · shape and position |
| `arch_color` | 0.085 | `construction_placed` | — | Gateway 1 · colour |
| `tower_1_geometry` | 0.057 | `construction_placed` | — | Towers 2 · shape and position |
| `tower_1_color` | 0.057 | `construction_placed` | — | Towers 2 · colour |
| `tower_2_geometry` | 0.057 | `construction_placed` | — | Towers 3 · shape and position |
| `tower_2_color` | 0.057 | `construction_placed` | — | Towers 3 · colour |
| `slab_1_geometry` | 0.028 | `construction_placed` | `arch_geometry` | Gate wall 4 · shape and position |
| `slab_1_color` | 0.028 | `construction_placed` | `arch_geometry` | Gate wall 4 · colour |
| `dome_geometry` | 0.019 | `construction_placed` | `slab_1_geometry` | Gate dome 5 · shape and position |
| `dome_color` | 0.019 | `construction_placed` | `slab_1_geometry` | Gate dome 5 · colour |
| `slab_2_geometry` | 0.042 | `construction_placed` | `tower_1_geometry` | Balconies 6 · shape and position |
| `slab_2_color` | 0.042 | `construction_placed` | `tower_1_geometry` | Balconies 6 · colour |
| `slab_3_geometry` | 0.042 | `construction_placed` | `tower_2_geometry` | Balconies 7 · shape and position |
| `slab_3_color` | 0.042 | `construction_placed` | `tower_2_geometry` | Balconies 7 · colour |
| `roof_1_geometry` | 0.028 | `construction_placed` | `slab_2_geometry` | Counterweight roofs 8 · shape and position |
| `roof_1_color` | 0.028 | `construction_placed` | `slab_2_geometry` | Counterweight roofs 8 · colour |
| `roof_2_geometry` | 0.028 | `construction_placed` | `slab_3_geometry` | Counterweight roofs 9 · shape and position |
| `roof_2_color` | 0.028 | `construction_placed` | `slab_3_geometry` | Counterweight roofs 9 · colour |
| `plate_1_geometry` | 0.019 | `construction_placed` | `slab_2_geometry`, `roof_1_geometry` | Flagpoles 10 · shape and position |
| `plate_1_color` | 0.019 | `construction_placed` | `slab_2_geometry`, `roof_1_geometry` | Flagpoles 10 · colour |
| `plate_2_geometry` | 0.019 | `construction_placed` | `slab_3_geometry`, `roof_2_geometry` | Flagpoles 11 · shape and position |
| `plate_2_color` | 0.019 | `construction_placed` | `slab_3_geometry`, `roof_2_geometry` | Flagpoles 11 · colour |
| `final_stable` | 0.15 | `construction_stable` | `arch_geometry`, `arch_color`, `tower_1_geometry`, `tower_1_color`, `tower_2_geometry`, `tower_2_color`, `slab_1_geometry`, `slab_1_color`, `dome_geometry`, `dome_color`, `slab_2_geometry`, `slab_2_color`, `slab_3_geometry`, `slab_3_color`, `roof_1_geometry`, `roof_1_color`, `roof_2_geometry`, `roof_2_color`, `plate_1_geometry`, `plate_1_color`, `plate_2_geometry`, `plate_2_color` | Finished build stable |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `arch_geometry` | 0.089 | `construction_placed` | — | Bridge arch 1 · shape and position |
| `arch_color` | 0.089 | `construction_placed` | — | Bridge arch 1 · colour |
| `cube_1_geometry` | 0.059 | `construction_placed` | — | Piers 2 · shape and position |
| `cube_1_color` | 0.059 | `construction_placed` | — | Piers 2 · colour |
| `cube_2_geometry` | 0.059 | `construction_placed` | — | Piers 3 · shape and position |
| `cube_2_color` | 0.059 | `construction_placed` | — | Piers 3 · colour |
| `slab_2_geometry` | 0.044 | `construction_placed` | `cube_1_geometry`, `arch_geometry` | Deck 4 · shape and position |
| `slab_2_color` | 0.044 | `construction_placed` | `cube_1_geometry`, `arch_geometry` | Deck 4 · colour |
| `slab_3_geometry` | 0.044 | `construction_placed` | `cube_2_geometry`, `arch_geometry` | Deck 5 · shape and position |
| `slab_3_color` | 0.044 | `construction_placed` | `cube_2_geometry`, `arch_geometry` | Deck 5 · colour |
| `plate_3_geometry` | 0.03 | `construction_placed` | `arch_geometry` | Centre post 6 · shape and position |
| `plate_3_color` | 0.03 | `construction_placed` | `arch_geometry` | Centre post 6 · colour |
| `plate_1_geometry` | 0.02 | `construction_placed` | `slab_2_geometry` | Lamp posts 7 · shape and position |
| `plate_1_color` | 0.02 | `construction_placed` | `slab_2_geometry` | Lamp posts 7 · colour |
| `plate_2_geometry` | 0.02 | `construction_placed` | `slab_3_geometry` | Lamp posts 8 · shape and position |
| `plate_2_color` | 0.02 | `construction_placed` | `slab_3_geometry` | Lamp posts 8 · colour |
| `roof_1_geometry` | 0.03 | `construction_placed` | `slab_2_geometry` | End caps 9 · shape and position |
| `roof_1_color` | 0.03 | `construction_placed` | `slab_2_geometry` | End caps 9 · colour |
| `roof_2_geometry` | 0.03 | `construction_placed` | `slab_3_geometry` | End caps 10 · shape and position |
| `roof_2_color` | 0.03 | `construction_placed` | `slab_3_geometry` | End caps 10 · colour |
| `final_stable` | 0.15 | `construction_stable` | `arch_geometry`, `arch_color`, `cube_1_geometry`, `cube_1_color`, `cube_2_geometry`, `cube_2_color`, `slab_2_geometry`, `slab_2_color`, `slab_3_geometry`, `slab_3_color`, `plate_3_geometry`, `plate_3_color`, `plate_1_geometry`, `plate_1_color`, `plate_2_geometry`, `plate_2_color`, `roof_1_geometry`, `roof_1_color`, `roof_2_geometry`, `roof_2_color` | Finished build stable |

Additional success conditions: `construction_complete`; quality metric: `construction_quality`.
<!-- generated:goals end -->

- Each brick has two checkpoints: `<brick>_geometry` (shape, size and pose right) and `<brick>_color` (colour also right), each worth half of the brick's weight. Brick weight is inversely proportional to support depth (bottom layer 1, second layer 1/2, third layer 1/3, ...); bricks that start on their side and must be flipped first (`turned`) are multiplied by `turned_weight` (1.5). All bricks together make 0.85, and `final_stable` makes 0.15; its prerequisites are every brick's `_geometry` and `_color`, so a build using a similar-colour distractor earns no stability score. A checkpoint of an upper brick requires its supporting brick and the counterweights in `after` to have achieved `_geometry` first (`requires`). The numbers in checkpoint labels are slot indices.
- Predicate `construction_placed`: first match the goal slots to the bricks on the table. The first brick of each build is the reference brick: for every brick of the same shape and size that has been moved by 2 cm or more (or has two bricks aligned around it), try each of its symmetry-equivalent poses; in its frame, assign slots to bricks of the same shape and size with the Hungarian algorithm (bricks of the same shape and colour are interchangeable), then choose among the candidates by "bottom layer on the printed outline, more bricks aligned, smaller error". A slot counts as placed when the relative position error is at most `tolerance_m`, the angular error (minimum over the brick's symmetry; for a cylinder only the axis) is at most `tolerance_rad`, and the brick is not being held; bottom-layer bricks must additionally be within 20 mm (`base_mat_tolerance_m`) of the printed position in world coordinates. A brick of the wrong size cannot be matched; a brick of the wrong colour (including similar colours) earns only the shape score.
- Predicate `construction_stable`: every brick is placed and, within 2 s, each brick moves less than 2 mm / 2 degrees and no robot link touches any brick during the window; timing starts only after release, and fingers or palm supporting the build do not count.
- Extra success condition `construction_complete`: every brick is also the right colour, and the build is stable.
- Quality metric `construction_quality`: for each brick take the tolerance kernel of `relative position error + 0.05 m/rad x angular error`, then average. Success requires Q = 1, i.e. each brick's combined error is within `tolerance_m`, which is stricter than the separate position and angle checks. The colour-mismatch count, semantic part completion rate and flip success rate are also reported.
- The total-score formula and the meaning of `requires` are in [evaluation.md](../../../docs/evaluation.md).

## Randomisation and splits

- Position, orientation, shape and colour use independent seed-derived random streams (`layout`, `orientation`, `shapes`, `colors`). Colours: each level lists several colour schemes in `task.yaml` (8 for L1, 6 for L2, 4 for L3; the first is the original colouring); each seed draws one and replaces every colour of the build together with the distractor colours, recorded in `config.randomization.color_scheme`/`colors`. Colours within a scheme are distinct, with pairwise CIELAB dE76 of at least 20; similar-colour distractors (`near_*`) follow their base colour to the corresponding similar colour, so "the right colour earns the other half" and "similar/wrong-colour distractor" keep their meaning. The added paint colours (magenta, cyan, navy, yellow-green and their similar colours) differ from the table and the base mat by at least 27. Each shape group draws one shape for all of its bricks, shared by both builds and recorded in `config.randomization.shapes`; build goals, picture cards, the base mat and the staging catalogue are all selected by the drawn shapes. Bricks are assigned non-overlapping staging slots according to their reachability class, then each is perturbed by up to 10 mm in x and y; distractors also take random remaining slots and are perturbed (L1 uses only the outer slots listed in `distractor_lanes`). The shape distractor is drawn uniformly from the hexagonal prism, trapezoid prism, T block and L block that the pile does not use, recorded in `config.randomization.distractor_kinds`; it is placed last among the distractors. The table projections of the actual collision geometry must keep at least 6 mm clearance and lie entirely on the table; up to 128 attempts are made, and failure to satisfy this is an explicit error.
- L1 keeps the original pre-aligned orientation, and the pile is drawn from staging slots 0, 1, 5, 6, 17, 18. For L2/L3, 24 yaw directions around the full circle were enumerated offline and filtered by each brick's source position, target and flip reachability over all goal variants; at run time position and allowed yaw are drawn jointly from the catalogue. Bricks that must be flipped still start on their side; randomisation cannot remove the flip requirement. The original lane only defines the reachability class; the original positions and search ranges are maintained in `task.yaml`, and the verified joint candidates are stored in the published assets.
- Goal variants: both builds share the brick pile and physical initial state; only the printing on the picture card and base mat changes with the goal. The default is variant=0 and does not change between runs.
- train/test: brick geometry, colours and layout are the same; the painted wood grain uses different seamless crops from the same photographic source; picture cards and base mats are also generated per split.

## Design notes

- **Calibrated reference view**: the original reference picture and the new wrist camera differed in initial optical axis by only about 15-17 degrees, so with the measured camera extrinsics the 30-degree shortcut check fired; `reference_view.direction` was changed to `[1, -1, 0.7]`, about 39.6 degrees from the nearest working camera, and the picture cards were regenerated; goals, tolerances and scoring are unchanged.
- **Fitted collision bodies**: the appearance keeps the measured mesh, the collision body is analytic, and stacking faces are flat with exact parallel gripping faces. The scanned arch is 0.1 mm taller than the cube, so a bridge deck resting on both would tilt and slowly creep in the solver; the arch's contact height is therefore set to the cube's height (appearance unchanged).
- **Relative judging plus a printed base mat**: upper bricks are judged relative to the reference brick; the bottom layer must lie within 20 mm of the printed outline, so it cannot start a build elsewhere. The size and position of the mat are determined by both builds together, so the physical scene does not reveal the goal; symmetric builds (for example a wall that is identical on both faces) can be matched mirrored, and scoring prefers the one with the bottom layer on the printed outline.
- **Build order is in the template**: the template order is the intended build order. A castle balcony placed alone on its tower still has its centre of mass 5 mm inside the tower top; a flagpole placed before the counterweight roof would tip the balcony over (by the measured volumes the moment is -77 cm^3·mm, with the roof +227 cm^3·mm), so the flagpole uses `after` to wait for the counterweight. The giraffe's tail comes before its neck: with a 105 mm tall neck standing next to it, a palm above the tail has no room. The train's cowcatcher comes before the arch: with the arch legs only 11 mm away, fingers gripping the cowcatcher front to back cannot clear them.
- **The finished build stands**: the six builds placed directly as finished models and left in the physics for 3 s deviate less than 3 mm per brick from the goal.
- **Spacing**: bricks side by side at the same height keep about 10 mm between them (narrowest 9.6 mm); the lamp posts and bridge ends of the arch bridge have wider gaps to absorb the placement error of the previous brick.
- **Staging slots chosen by measured reachability**: the build centre is about 0.49 m from both arm bases, where a vertical gripper on the centre line cannot reach, so grasps of arches, triangles and half cylinders come with 0/20/35 degree tilts. Square slabs that can only be gripped one way and must go high on the build need tilted poses that reach the tabletop only fairly near the centre line: the castle flagpole has 4-5 shared start-and-end grasps within 0.24 m of the centre line and at most 1 at 0.43 m, so the L3 square slabs are pinned to the slots beside the build. The two L2 cubes sit in the right-hand row y = -0.43 m (slots 8 and 13); the 24 yaws all have grasps for both builds. The 1.5x flat rectangular slabs and triangles of L1 at the x = 0.41 m slots 10-14 can only be gripped 5-10 mm above the table with the gripping axis pointing at the arm, so neither arm has any grasp there; slots 0, 1, 5, 6, 17, 18 give every brick 4-9 shared start-and-end grasps, so L1 draws only from these (15 and 16 are only 80 mm from 0 and 1, which cannot hold two 1.5x bricks placed along Y).
- **Bricks that are not flipped start in the build orientation**: a slab that would need a 90 degree turn in the hand to be placed on top of the build has no shared start-and-end grasp.
- **Distractors**: the cube and rectangular slab scaled by 1.12 do not exist in the real brick set and only test size discrimination; the similar colours `near_red`, `near_blue` test colour discrimination.
- **Colour schemes instead of per-brick random colours**: picture cards are pre-rendered per goal, and drawing colours independently per brick would explode the number of cards (L1 with two colour roles and 13 paint colours already has over a hundred mappings x 8 shapes x 2 builds x 2 splits) → each level lists only a limited number of whole colour schemes, and cards are generated per "shape combination x colour scheme" (L1 8 x 8, L2 6 x 6, L3 4); the base mat has no colour and is unaffected.
- **Builds change shape per seed**: if a build's brick shapes were fixed, a policy could memorise "take two cubes, one long slab and a triangle" without looking at the picture → procedurally generated blocks have the same modulus as the measured bricks they replace (hexagonal prism across-flats width and height equal to the cube, flat facing the build's X; trapezoid, T and L share the triangle's 42 mm base and 30 mm thickness with a flat base), so spacing, support and goal heights are unchanged, and they are replaced group-wise per seed; one more shape not in the pile is added as a same-coloured distractor distinguishable only by shape. Picture cards and base mats are pre-rendered by goal hash, so `generate-task-cards.py` renders cards and mats for every shape combination of each level and both splits; the L2 staging catalogue stores extra `<brick>:<shape>` entries for replaced shapes, validated offline against that shape's build goal. L3 does not change shapes: its roofs are flipped counterweights, and replacing them with trapezoids, T or L blocks of different mass would change the balcony's moment balance.

## Assets and regeneration

| Asset | Generator |
|---|---|
| `tasks/a1/staging-catalog.json`: reachable staging positions and yaw candidates for each L2/L3 brick; entries for replaced shapes are named `<brick>:<shape>` | generated offline with parallel IK and collision filtering; at least two positions per brick |
| `tasks/a1/bricks/brick_000/` ... `brick_006/`: `model.stl` and `metadata.json` (bounding box, provenance) of the measured bricks | no import script in this repository; the raw scans are in the generator-input `tasks/a1/bricks/` |
| `tasks/a1/paint/{train,test}/<colour>.png`: base-colour textures of P1's own paint colours (`paint_colors`); normal and roughness maps are shared with `common/wood-pbr/<split>/paint/`; `manifest.json` records the source and digests | `scripts/assets/prepare-wood-materials.py --a1`, same recipe and crops as the common paint |
| `common/wood-pbr/{train,test}/paint/`: painted-wood base colour, OpenGL normal and roughness maps derived from photographed fibres; the source and digests are in `common/wood-pbr/manifest.json` | `scripts/assets/prepare-wood-materials.py` |
| `cards/P1-L<n>-<split>-<i>-<hash>.png`: picture card; `cards/P1-L<n>-<split>-mat-<i>-<hash>.png`: base mat; one set per shape combination | `scripts/assets/generate-task-cards.py`, generated for the first seed of each shape combination, existing files are not redrawn; each picture is rendered in its own process by `render-a1-card.py` |

- Picture cards are 1600 x 1200 Vulkan PBR renders at 256 spp: the camera frames the build's bounding box along the configured reference direction, farther cameras use a narrow field of view close to orthographic; a warm matte receiving surface with a key light and a weaker fill light produces cast shadows, contact shadows and indirect reflection. The level, variant number and build ID are printed in the top-left corner. Regeneration needs a GPU and the built offline renderer; each picture uses its own process.
- The card is the only way a policy sees the goal; the goal's `views` record the same picture, for review and `scene init --references` only. The pictures are explanatory images drawn from the design goal; the generation manifest marks them `authored_goal_reference` and `physics_executed: false`, and they are not execution evidence.
- **The picture lacked the light and shadow of stacking** → CPU Lambert shading has no cast shadows or bounce light → pre-baked PBR pictures, where shadows on the paper, under the eaves and at part seams come from geometry and lighting, are read directly as assets.
- **Wood grain looked like regular ripples, with streaks on the sides** → the old texture was built from periodic sines, and the XY projection degenerates the UV on vertical faces into lines → use independent train/test crops of Poly Haven CC0 photographed wood, reduce the fibre contrast and normal strength under the paint, and project in metric units along each face's dominant axis; the scanned mesh and all collision, mass and grasp parameters are kept.
- The card file name is determined by the picture only: a hash of the goal poses (including brick asset IDs, i.e. shape, colour and size), the viewpoint at generation time, the build ID, level, variant number and split (`tasks/common/goal_cards.py`); the base-mat file name is a hash of the mat geometry and bottom-layer outlines. Changing the instruction or checkpoints does not change file names; changing the build, framing or brick size requires regenerating the cards and publishing a new asset version ([assets.md](../../../docs/assets.md)).
- **The far end of the card was outside the top-camera image** → with the card at x = 0.62 m its far end reached 0.74 m, and by the real calibration about a quarter of it (including the corner label and the top of tall builds) projected beyond the top edge of the image; with the reference-image channel gone it is the only source of the goal → the card moved to x = 0.54 m (far end 0.66 m, all four corners in the image); a test checks the four corners by the calibrated projection and that no brick starts on top of the card.
- **Card file names changed with the instruction** → the file name used to be a hash of the whole goal dictionary (instruction, name, checkpoints), so rewording the instruction lost the published cards → the file name depends only on the data that determines the picture.
- Adding shape combinations or colour schemes (changing `shapes`, `procedural_bricks`, `color_schemes` or `paint_colors`) requires re-running `prepare-wood-materials.py --a1` (new paint colours) and `generate-task-cards.py` (adds only missing files), regenerating the staging catalogue entries, and publishing a new asset version.
