# D3 Tilting Maze

Both arms grip the ring handle of a circular maze tray, lift the tray off its stand and tilt it so that gravity rolls a steel ball along the single open path to the outer-rim exit, where it drops out. Abilities tested: dynamic, bimanual and long-horizon.

## Overview

- The tray rests freely on a base centred at (0.30, 0); the ball starts at the beginning of the innermost ring corridor. The tray holds concentric ring corridors separated by ring walls, radial barriers and a central hub, with a single exit in the outer rim; a transparent lid keeps the ball from leaving anywhere except the exit.
- A full ring handle surrounds the tray, so it can be gripped at any angle. Once both hands hold it, the tray and the two arms form a closed chain and can only be tilted in coordination.
- At each level the layout is drawn by seed from separate train and test maze catalogs. There is exactly one route from start to exit; ball clearance, dead ends and traps are verified on the collision map.
- Scoring awards the ball's progress along the route in stages, and the last stage requires the ball to actually drop out of the exit. If the tray is dropped onto the table after being lifted, the episode ends immediately.

## Scene and objects

| Object | Description |
|---|---|
| `maze_disk` | Maze tray, 0.25 kg: floor 260 mm in diameter, 8 mm thick; outer rim 22 mm high, 7 mm thick; ring walls and radial barriers 4 mm thick, 12 mm high; lid 250 mm in diameter, 3 mm thick, resting on the rim; ring handle with a centre radius of 140 mm and 20 mm cross-section, its centre 40 mm above the tray surface, held up by three lugs at 0, 120 and 240 degrees |
| `ball` | Steel ball, 12 mm diameter, 7 g |
| `base` | Base, 120 x 120 x 45 mm, static |

- The geometry is generated on the fly by `geometry.py`: dimension constants are in code, the sampling ranges and the per-level reference layouts are in [task.yaml](task.yaml), and the chosen openings, barriers, traps, start and route are stored in the published catalog. An opening is as wide as the corridor plus 4 mm. Angles are counted counter-clockwise from the tray's +x axis.
- All collision shapes are analytic convex bodies: the floor and hub are cylinders, the ring walls and outer rim are box arc segments of at most 5 degrees, the radial barriers are boxes, the lid is a thin cylinder, and the handle is a ring of boxes plus three box lugs. The number of parts varies with the opening and barrier positions.
- The appearance is a wooden GLB baked from the same layout: birch floor, walnut walls, rim and handle; the lid is drawn as an edge only because the renderer has no refraction; the ball is chrome metal. The corresponding catalog GLB must exist so that appearance and collision layout never disagree.
- The exit carries a vermilion marker (`layout.exit_marker` in [task.yaml](task.yaml)): a colour strip on the tray floor running from the inner wall of the outermost corridor through the exit to the tray edge, visible through the lid from the overview and head cameras; the handle and rim are not marked. The marker is appearance only: it is an extra material attached to the tray and moves with it, is not in the collision list, and does not change the physics, the ball route or the scoring.
- The handle has two grasp points, `left` and `right`, at y = +/-0.14 m, with the closing direction along y.
- The expanded initial scenes are in [scenes/](scenes/).

| Level | Corridor width | Ring centre radii | Randomised content | Real dead ends / traps |
|---|---|---|---|---|
| L1 | 30 mm | 38 / 72 / 106 mm | start, three openings, direction and barriers | 0 / 0 |
| L2 | 22 mm | 32 / 58 / 84 / 110 mm | start, four openings, direction, barriers and dead-end length | 2 / 0 |
| L3 | 22 mm | 32 / 58 / 84 / 110 mm | the L2 randomisation plus two trap positions | 2 / 2 |

## Levels

<!-- generated:levels begin -->
| Level | Name | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|---|
| L1 | Wide corridors · 3 openings · no side corridors | 15 mm | 14.9° | 90 s | see below | dynamic | 1 ms | 0.5 |
| L2 | Narrow corridors · 4 openings · 2 dead ends | 15 mm | 14.9° | 150 s | see below | dynamic | 1 ms | 0.5 |
| L3 | Mid-route trap openings · tilt back in real time | 15 mm | 14.9° | 180 s | see below | dynamic | 1 ms | 0.5 |

L1 has one goal, set by the scene itself; there are no variants.
L2 has one goal, set by the scene itself; there are no variants.
L3 has one goal, set by the scene itself; there are no variants.
The standard time follows the task's own rule and need not be 80 % of the time limit; see [evaluation.md](../../../docs/evaluation.md#scoring).
<!-- generated:levels end -->

Difficulty ladder:

- L1 (`wide`): three ring corridors, three openings, no side branches. Each corridor ends in a radial barrier with the next opening right beside it: tilt, wait for the ball to reach the barrier, then tilt the other way; the ball does not overshoot.
- L2 (`narrow`): corridors narrow to 22 mm, with four ring corridors and four openings. At the entrances of the second and fourth corridors both directions are passable, and one side is a random 40-60 degree dead end, so the maze has to be understood before choosing a tilt direction.
- L3: on top of the L2 layout, a trap opening is randomly cut into the wall of the first and the third ring, leading to a sealed pocket in the neighbouring corridor. The ball rolling along that wall in the second and third corridors falls in if the tilt lags, and must be rolled back out, which tests real-time correction.
- The quality metric's reference times `reference_time_s` are 45, 75 and 90 s, see below.
- The position and orientation tolerances in the table do not take part in D3's scoring.

## Goals and scoring

<!-- generated:goals begin -->
**L1**: 1 goal variant (seed 0, test split)

- Variant 0 (`ball_out_of_exit`): Lift the round wooden maze tray off its stand by its ring handle, best with both hands (one on its left side, one on its right side), and tilt it so the small steel ball rolls along the single open path and drops out of the exit in the outer rim, which is marked by a red-orange strip on the tray floor. Once lifted, the tray must not touch the table again, but you may set it back on its stand. The ball must drop out of the exit within 67.5 seconds of the start.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `lifted` | 0.1 | `lifted` | — | — |
| `path_0` | 0.1 | `maze_section` | `lifted` | — |
| `path_1` | 0.15 | `maze_section` | `path_0` | — |
| `path_2` | 0.2 | `maze_section` | `path_1` | — |
| `path_3` | 0.2 | `maze_section` | `path_2` | — |
| `path_4` | 0.25 | `maze_section` | `path_3` | — |

Additional success conditions: none; quality metric: `maze_time`.

**L2**: 1 goal variant (seed 0, test split)

- Variant 0 (`ball_out_of_exit`): Lift the round wooden maze tray off its stand by its ring handle, best with both hands (one on its left side, one on its right side), and tilt it so the small steel ball rolls along the single open path and drops out of the exit in the outer rim, which is marked by a red-orange strip on the tray floor. This maze has 2 dead-end side corridors. Once lifted, the tray must not touch the table again, but you may set it back on its stand. The ball must drop out of the exit within 112.5 seconds of the start.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `lifted` | 0.1 | `lifted` | — | — |
| `path_0` | 0.1 | `maze_section` | `lifted` | — |
| `path_1` | 0.15 | `maze_section` | `path_0` | — |
| `path_2` | 0.2 | `maze_section` | `path_1` | — |
| `path_3` | 0.2 | `maze_section` | `path_2` | — |
| `path_4` | 0.25 | `maze_section` | `path_3` | — |

Additional success conditions: none; quality metric: `maze_time`.

**L3**: 1 goal variant (seed 0, test split)

- Variant 0 (`ball_out_of_exit`): Lift the round wooden maze tray off its stand by its ring handle, best with both hands (one on its left side, one on its right side), and tilt it so the small steel ball rolls along the single open path and drops out of the exit in the outer rim, which is marked by a red-orange strip on the tray floor. This maze has 2 dead-end side corridors, and 2 openings in corridor walls drop the ball into sealed pockets it must roll back out of. Once lifted, the tray must not touch the table again, but you may set it back on its stand. The ball must drop out of the exit within 135 seconds of the start.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `lifted` | 0.1 | `lifted` | — | — |
| `path_0` | 0.1 | `maze_section` | `lifted` | — |
| `path_1` | 0.15 | `maze_section` | `path_0` | — |
| `path_2` | 0.2 | `maze_section` | `path_1` | — |
| `path_3` | 0.2 | `maze_section` | `path_2` | — |
| `path_4` | 0.25 | `maze_section` | `path_3` | — |

Additional success conditions: none; quality metric: `maze_time`.
<!-- generated:goals end -->

- `lifted`: the tray is at least 15 mm above its initial position. Only height is checked; both hands need not be holding it.
- `path_0` ... `path_3`: the ball (in the tray frame) comes within 18 mm of the 20%, 40%, 60% and 80% progress points on the route. The route is the polyline from the start along each ring corridor's centreline, through each opening, to the exit at an outer radius of 140 mm.
- `path_4`: the exit. Between two consecutive samples the ball crosses the plane of the tray floor's lower surface, the crossing point lies 124-160 mm from the tray centre along the exit direction and no more than half a corridor width off-axis, and the ball is moving outward. A swept crossing is used instead of "near the end point" because at 10 Hz sampling the first sample after the ball drops out may already be several centimetres past the end point.
- Checkpoints must be reached in order; each requires the previous one (`requires`). Falling into a dead end or a trap opening is not penalised in itself; it only lengthens the run.
- Failure condition `maze_dropped`: after `lifted` is reached, any force-bearing contact between tray and table ends the episode immediately; setting the tray back on the base does not count. Resting one side of the tray on the table while lifting the other with one arm is therefore not viable; lifting the whole tray with one arm is scored.
- Quality metric `maze_time`: once the exit is reached, time is scored with a tolerance of 1.5 x `reference_time_s` (67.5 / 112.5 / 135 s), decreasing linearly beyond it to 0 at twice the tolerance; Q = 0 without an exit. There is no additional success condition, but success requires Q = 1, that is, exiting within 1.5 times the reference time. Scoring uses the current time rather than the time `path_4` was reached: an exit later than 1.5 times the reference time does not end the episode, which continues to the time limit, and the reported Q is computed at the moment the episode ends.
- Each level has a single goal (`goal_mode: scene_objective`): the exit is determined by the episode's maze layout. The English instruction mentions the vermilion exit marker and that the tray must not touch the table after being lifted, and states the exit deadline as `reference_time_s x TIME_TOLERANCE_FACTOR` (`__init__.py`); the number of dead ends and traps at L2/L3 is read from the chosen layout.

## Randomisation and splits

- Each level has 128 pre-generated train layouts and 64 test layouts, selected by seed; whole-layout rotations and mirror images are removed, and the two splits do not overlap. The layout's start, direction, openings, barriers, dead ends and traps all vary, while the tray centre and handle positions stay fixed.
- Route length stays within 0.8-1.1 times the level's reference; width, ball size, time limit and quality threshold are unchanged. The sampled layout, catalog ID, actual scoring route and reference time go into the configuration hash; scoring reads this hashed configuration, and the copy in the metadata is for information only. Collision and appearance come from the same layout.

## Design notes

- **Concentric-ring layout**: ring walls and barriers are smooth arcs and straight walls, so the look is close to a real wooden maze disc and the collision can be represented exactly with analytic convex bodies.
- **Random layouts keep the difficulty bounds of their level**: L1 paces the run with barriers, the ball stopping beside an opening to wait for the next tilt; L2 narrows the corridors and adds dead ends; L3 adds trap openings.
- **The unique route is proven in code**: `geometry.unique_route_report` treats corridor segments between barriers as nodes and openings and trap openings as edges, and counts simple paths from start to exit and branches off the route. `catalog.channel_report` further splits each ring every 2 degrees and at every opening, checks ball sweep clearance against the real collision walls, and verifies the independent dead-end and trap branches, so sealed or merged branches are not counted toward difficulty. Tests check all 576 layouts one by one.
- **Lid and exit marker**: the ball can only leave through the exit and is never thrown off the tray. A notch in the wooden rim is hard to see from the cameras, so the exit is marked on the floor with a contrasting strip; the marker shows only the end point and gives no route map, so the route must be worked out from the maze itself.
- **Full ring handle**: it can be gripped at any angle; the two points at y = +/-0.14 m lie in the common workspace of both arms.
- **Tray placed freely**: there are no joints; lifting and tilting rely entirely on contact with the two hands.

## Assets and regeneration

| Asset | Generator |
|---|---|
| `tasks/e2/catalog/`: 576 maze appearances with per-layout geometry, digests and topology proofs; `tasks/e2/labyrinth-v1/steel-ball.glb`: the steel ball | `scripts/assets/generate-e2-catalog.py`; the ball continues to use `scripts/assets/prepare-e2-appearance.py` |

- Collision geometry is not an asset; `geometry.py` generates it on the fly from the layout. The appearance is baked by the generator from the same layout. After changing any layout (including trap openings), rerun the generator and publish a new asset version ([assets.md](../../../docs/assets.md)); the generator reuses an existing GLB only when the layout digest in the manifest matches.
- The wood grain comes from Poly Haven's `wood_table_001` (CC0); the manifest records the source, the generator digest and the sha256 of every output.
