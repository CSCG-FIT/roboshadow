# P3 Snap-Fit Assembly

Following a physical reference card on the table, the arms press Duplo or LEGO bricks one by one onto a baseplate until they snap in place, building a specified structure. Abilities tested: precision and long horizon.

## Overview

- A baseplate is fixed near the centre of the table (x = 0.17 m); the bricks lie on both sides with their long edge along y, as many as the structure has.
- Each of the four corners of the baseplate carries a fixed 2x2 coloured stud patch: near-right red, near-left blue, far-left yellow, far-right green (the robot side is near). The patch covers the cell face and studs and is independent of the random brick colours; the physical reference card and the working cameras see the same marked baseplate, which helps to relate orientation and positions; the instruction states the four corner colours via `corner_markers`.
- Each brick must end at the stud position and layer given by the reference card and be **pressed in and snapped**; merely resting on top earns nothing.
- Behind the assembly area at (0.50, 0) m lies a 320 x 240 mm physical reference card, picture facing the robot. The card shows the target structure of the current episode; colours, stud positions, layer count and mirroring are generated from the seed and goal variant; the card title is the structure's English name (`reference_card.labels_en`), and the English instruction refers to the card with the same name. The policy observation contains no reference image; the goal is printed only on this card. The picture on the card is taken from the robot's side (viewpoint above and behind the right arm base, 45 degrees to the right, 35 degrees down) and reads in the same direction as the card text: the far-left (yellow) corner of the baseplate is at the top of the photo and the near-right (red) corner at the bottom. The photo's camera comes from the goal's reference view (`reference_view`; `reference_card.fitted_view` reads `goal["views"][0]`); changing the view or viewpoint changes the card texture and therefore `scene_hash`; this viewpoint was chosen to satisfy the rule that the reference view differs from the working cameras by more than 30 degrees ([evaluation.md](../../../docs/evaluation.md#anti-shortcut-constraints)); it currently differs from the nearest working camera by about 39 degrees.
- Snapping uses the BrickSim snap-fit model (`simphysica.runtime.snap_fit`): a connection is created when the brick is aligned with the stud grid and the pressing force reaches the snap force; it breaks when the load exceeds the holding capacity. This is the only place in the benchmark where a constraint may be created (see the hard rules in AGENTS.md). Grasping, carrying and alignment are still done entirely through physical contact.

## Scene and objects

| Object | Description |
|---|---|
| `baseplate` | baseplate: 8x8 Duplo in L1, 16x16 LEGO in L2/L3; static, centred at `layout.plate_center_m` |
| `brick_a` ... | bricks: two 4x2 Duplo in L1; four 4x2 LEGO in L2; six small LEGO (2x2, 2x1) in L3 |
| `assembly_reference_card` | static paper reference card of the current goal, 0.8 mm thick; inside the top-camera image (about 300 x 190 pixels for seed 0) |

- Geometry follows BrickSim's mesh model (`objects.py`): the origin is at the centre of the bottom face and the collision body is exactly two boxes (brick body and stud layer). The stud and chamfer appearance is a visual-only part slightly smaller than the collision body (`appearance.py`).
- The finger-to-brick contact is on the order of 10 mm. Both arms use the workbench's real-rig V100 model, with collision fingertips 0.4 mm beyond the TCP (`FINGERTIP_BEYOND_TCP` in `objects.py`, see [robot.md](../../../docs/robot.md)).
- All layout parameters are in [task.yaml](task.yaml); the expanded initial scenes are in [scenes/](scenes/).

## Levels

<!-- generated:levels begin -->
| Level | Name | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|---|
| L1 | DUPLO · two-brick stack | 4 mm | 5° | 130 s | 104 s | static | 1 ms | 0.5 |
| L2 | LEGO 2×4 · two staggered layers | 2 mm | 5° | 230 s | 184 s | static | 1 ms | 0.5 |
| L3 | Small LEGO bricks · three layers with a two-stud overhang | 2 mm | 5° | 340 s | 272 s | static | 1 ms | 0.5 |
<!-- generated:levels end -->

Difficulty ladder: L1 uses large-stud Duplo with two bricks stacked and a position tolerance of 4 mm; L2 switches to LEGO 2x4 with two staggered layers and a 2 mm tolerance; L3 uses smaller LEGO bricks for three layers, one 2x2 of which overhangs supported by a single row of two studs. The snap force `snap_force_n` and holding capacity `hold_force_n` are given per level, and the snap preload is derived from the holding capacity (`__init__.py`).

## Goals and scoring

<!-- generated:goals begin -->
**L1**: 2 goal variants (seed 0, test split)

- Variant 0 (`cross`, Cross stack): Build the CROSS STACK shown on the printed card lying on the far side of the table, on the grey baseplate in front of you, using the two 2x4 DUPLO bricks (red and blue) lying loose beside it. Copy each brick's colour, stud position, direction and layer from the card's photo, which shows the plate from your front-right; the coloured 2x2 corner marks on the baseplate (red near-right, blue near-left, yellow far-left, green far-right) fix its orientation. Build from the bottom layer up and press each brick straight down firmly, at least 8 N, until it snaps onto the studs; a brick only resting on the studs does not count.
- Variant 1 (`offset`, Offset stack): Build the OFFSET STACK shown on the printed card lying on the far side of the table, on the grey baseplate in front of you, using the two 2x4 DUPLO bricks (red and blue) lying loose beside it. Copy each brick's colour, stud position, direction and layer from the card's photo, which shows the plate from your front-right; the coloured 2x2 corner marks on the baseplate (red near-right, blue near-left, yellow far-left, green far-right) fix its orientation. Build from the bottom layer up and press each brick straight down firmly, at least 8 N, until it snaps onto the studs; a brick only resting on the studs does not count.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `snap_brick_a` | 0.667 | `brick_snapped` | — | Layer 1 · red brick snapped |
| `snap_brick_b` | 0.333 | `brick_snapped` | `snap_brick_a` | Layer 2 · blue brick snapped |

Additional success conditions: `assembly_complete`; quality metric: `snap_alignment`; all variants share these checkpoints.

**L2**: 2 goal variants (seed 0, test split)

- Variant 0 (`wall`, Staggered wall): Build the STAGGERED WALL shown on the printed card lying on the far side of the table, on the grey baseplate in front of you, using the four 2x4 LEGO bricks (red, blue, yellow and green) lying loose beside it. Copy each brick's colour, stud position, direction and layer from the card's photo, which shows the plate from your front-right; the coloured 2x2 corner marks on the baseplate (red near-right, blue near-left, yellow far-left, green far-right) fix its orientation. Build from the bottom layer up and press each brick straight down firmly, at least 10 N, until it snaps onto the studs; a brick only resting on the studs does not count.
- Variant 1 (`crossed`, Crossed stack): Build the CROSSED STACK shown on the printed card lying on the far side of the table, on the grey baseplate in front of you, using the four 2x4 LEGO bricks (red, blue, yellow and green) lying loose beside it. Copy each brick's colour, stud position, direction and layer from the card's photo, which shows the plate from your front-right; the coloured 2x2 corner marks on the baseplate (red near-right, blue near-left, yellow far-left, green far-right) fix its orientation. Build from the bottom layer up and press each brick straight down firmly, at least 10 N, until it snaps onto the studs; a brick only resting on the studs does not count.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `snap_brick_a` | 0.333 | `brick_snapped` | — | Layer 1 · green brick snapped |
| `snap_brick_b` | 0.333 | `brick_snapped` | — | Layer 1 · yellow brick snapped |
| `snap_brick_c` | 0.167 | `brick_snapped` | `snap_brick_a`, `snap_brick_b` | Layer 2 · red brick snapped |
| `snap_brick_d` | 0.167 | `brick_snapped` | `snap_brick_a` | Layer 2 · blue brick snapped |

Additional success conditions: `assembly_complete`; quality metric: `snap_alignment`; all variants share these checkpoints.

**L3**: 2 goal variants (seed 0, test split)

- Variant 0 (`cantilever`, Cantilever tower): Build the CANTILEVER TOWER shown on the printed card lying on the far side of the table, on the grey baseplate in front of you, using the four 2x2 and two 1x2 LEGO bricks (red, blue, yellow, green, white and orange) lying loose beside it. Copy each brick's colour, stud position, direction and layer from the card's photo, which shows the plate from your front-right; the coloured 2x2 corner marks on the baseplate (red near-right, blue near-left, yellow far-left, green far-right) fix its orientation. Build from the bottom layer up and press each brick straight down firmly, at least 10 N, until it snaps onto the studs; a brick only resting on the studs does not count.
- Variant 1 (`cantilever_mirrored`, Cantilever tower (mirrored)): Build the MIRRORED CANTILEVER shown on the printed card lying on the far side of the table, on the grey baseplate in front of you, using the four 2x2 and two 1x2 LEGO bricks (red, blue, yellow, green, white and orange) lying loose beside it. Copy each brick's colour, stud position, direction and layer from the card's photo, which shows the plate from your front-right; the coloured 2x2 corner marks on the baseplate (red near-right, blue near-left, yellow far-left, green far-right) fix its orientation. Build from the bottom layer up and press each brick straight down firmly, at least 10 N, until it snaps onto the studs; a brick only resting on the studs does not count.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `snap_brick_a` | 0.25 | `brick_snapped` | — | Layer 1 · green brick snapped |
| `snap_brick_b` | 0.25 | `brick_snapped` | — | Layer 1 · yellow brick snapped |
| `snap_brick_d` | 0.167 | `brick_snapped` | `snap_brick_a` | Layer 2 · orange brick snapped |
| `snap_brick_c` | 0.167 | `brick_snapped` | `snap_brick_a`, `snap_brick_b` | Layer 2 · white brick snapped |
| `snap_brick_f` | 0.083 | `brick_snapped` | `snap_brick_c` | Layer 3 · red brick snapped |
| `snap_brick_e` | 0.083 | `brick_snapped` | `snap_brick_c`, `snap_brick_d` | Layer 3 · blue brick snapped |

Additional success conditions: `assembly_complete`; quality metric: `snap_alignment`; all variants share these checkpoints.
<!-- generated:goals end -->

- Each brick has one checkpoint, with weight proportional to "how many layers lie above this layer", so lower layers weigh more; checkpoints of upper bricks require the supporting brick to be snapped first (`requires`).
- Predicate `brick_snapped`: the brick must be in the connected component of the baseplate and occupy the target stud cell and target layer.
- Quality metric `snap_alignment`: the deviation of each snapped brick from the grid, scored with a tolerance kernel.

## Randomisation and splits

- The seed determines: the overall translation of the structure on the baseplate (±1 cell in L1, ±2 cells in L2/L3), the permutation of brick colours, random assignment of material positions for L1/L2 bricks, a position perturbation within ±40 mm per axis, and an orientation perturbation of ±0.35 rad around the long-edge-along-y direction; L2 keeps at least 5 mm clearance by bounding circles, with at most 256 samples and an explicit error on failure; L3 keeps a position perturbation of ±3 mm and an orientation perturbation of ±0.35 rad.
- Goal variants: L1 and L2 each have two hand-designed structures; L3 has only one structure, and the other variant is its mirror image. A single structure is first rotated by 90 degrees so that adjacent bricks of layer 1 are arranged along world y; otherwise a vertical wrist cannot reach the only graspable direction of the second brick.
- The train/test split makes no difference for P3: bricks and baseplate both belong to the `fixture` asset pool.

## Design notes

- **Why snap-fit rather than pure friction fit**: fastening relies on strong friction and dense contact, and simulating it directly is about as hard as turning screws. The BrickSim model turns "alignment + pressing to the snap force" into a measurable, breakable connection, while grasping, carrying and alignment keep real physics.
- **Structure position**: a vertical wrist reaches 60 mm above the centre line only for x <= 0.19 m (just 40 mm at x = 0.216 m), so the structure is placed near x = 0.17 m.
- **Build order**: the 1x2 brick of L3 can only be gripped sideways, so it goes first; the overhanging 2x2 goes before the adjacent bricks so that the supported row can be pressed. The order in the template is the build order.

## Assets and regeneration

| Asset | Generator |
|---|---|
| `tasks/b3/b3-abs-v1/`: ABS appearance GLBs and manifest of bricks and baseplate | `scripts/assets/prepare-b3-appearance.py` |

After a change of brick size or colour, regenerate the appearance and publish a new asset version ([assets.md](../../../docs/assets.md)).

The recipe of the tabletop reference card stores the real brick meshes, colours and goal poses of the current goal; the generic CPU reference renderer produces the picture and writes it to the data cache; the published release only provides the existing ABS meshes and fonts, and no assets are written at run time. After clearing the cache it can be regenerated from the stored scene and the same asset version. The card picture is an explanatory image (`authored_goal_reference`, `physics_executed: false`), not a measured assembly result or execution evidence.

**Reading the reference card from the robot's side, the structure picture was rotated by about 137 degrees against the actual layout on the baseplate** → the reference camera was on the right of the far end of the table (eye (0.75, −0.55, 0.45)), looking towards the robot from the opposite side, while the card text faces the robot → the reference viewpoint moved to the robot's side (`reference_view.eye_m`), an oblique 45 degree view was chosen within the 30-degree anti-shortcut constraint, and a test ensures the photo's left-right and top-bottom agree with the card orientation.

**The reference channel had a picture but there was no reference picture on the table** → the goal defined only a reference view and created no card object → after the goal variant is chosen, a static reference card of the current structure is added, and both the online cameras and offline review render this physical card. Policies no longer receive a reference image; this card is the only source of the goal.
