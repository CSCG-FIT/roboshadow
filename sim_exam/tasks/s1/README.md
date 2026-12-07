# S1 Chinese Chess

The arms move pieces on a full Xiangqi (Chinese chess) board: make one move on instruction, set up an endgame from a diagram, and find and play a mate in one by themselves. Abilities tested: vision, rule reasoning and precision.

## Overview

- A full 500 x 500 mm board (9 files, 10 ranks) lies on the table, centred at x = 0.37 m and rotated by +90 degrees about the vertical axis: red's palace is on the +y side (left arm), black's palace on the −y side (right arm), and the river runs along the depth of the table.
- L1 moves a randomly chosen red chariot (車, rook), cannon (炮), horse (馬, knight) or soldier (兵, pawn) to a specified intersection following its basic move; L2 sets the six pieces in the piece box onto the board according to a diagram; L3 is a rule goal: red makes one move that checkmates black, and when capturing, the captured piece is first put into the piece box.
- Goal source: in L1 the English instruction names the red piece to move and the target intersection and defines the numbering (the 9 left-right lines are numbered 1-9 from the far edge, the 10 front-back lines 1-10 from the robot's right, equal to the internal `[file, rank]` plus 1); L3 gives only the rule, and the position is on the board. L2 prints a top-view diagram of the whole target position on paper to the right of the board; the policy observation contains no reference image. The paper picture combines the real full-board PBR base image with real piece icons from the same viewpoint, keeping the wood grain, the river legend 楚河漢界 (Chu River, Han Border), the palaces and the border; black is at the top and red at the bottom, English notes and numeric coordinates are outside the board, and piece identities share one data source with the target intersections and scoring. The goal's `views` still records these diagram recipes for review and `scene init --references`.
- The collision body of a piece is the convex hull of its render mesh, and the grid lines on the board are only appearance; intersection positions are converted from the grid lines of the original board texture, with a normal line spacing of about 50 mm and about 40 mm across the river.
- Pieces that should not move must stay in place; L3 only accepts whether the measured position is a legal checkmate and does not compare against a reference pose.

## Scene and objects

| Object | Description |
|---|---|
| `board` | static box 500 x 500 x 12 mm centred at (0.37, 0), rotated +90 degrees; appearance is the full-board GLB |
| pieces (`red_cannon`, `black_rook` ...) | outer envelope dia. 44 x 16 mm; the collision body is the convex hull of the piece GLB scaled to this size (`visuals.piece_collision`, 24-gon, widest ring dia. 44 mm at 3.3-7.7 mm above the base, top edge rounded to dia. 31.8 mm at the top face, base chamfered to dia. 39.1 mm), 18 g, inertia still computed from the envelope, friction coefficient 0.85, contact dimension 4, torsional friction 0.003; the appearance is the piece's GLB, keeping the original material and glyph |
| `piece_box` | static piece box. L1: 180 x 120 mm, no rim, at (0.27, 0.34), decoration only; L2: 240 x 160 mm, rim 13 mm high, at (0.27, 0.36), holds the six pieces to be placed; L3: same size as L2, at (0.27, −0.36), receives captured pieces |
| `goal_card_<variant>` | L2 only: a static 260 x 260 x 0.8 mm diagram paper at (0.40, −0.40), to the right of the board without overlapping it; rotated 180 degrees to face the same way as the board on the table: the `BLACK SIDE` edge is on the robot's right, file 1 at the far end |

- Coordinates: `square` is written `[file, rank]`, file 0-8, rank 0-9, with black's back rank as rank 0. After the 90 degree rotation, file runs along world x (file 0 at the far end x ~ 0.57 m, file 8 at the near end x ~ 0.17 m) and rank along world y (rank 0 at y ~ −0.22 m, rank 9 at y ~ +0.22 m). The grid-line pixels are in `geometry.py`, and the level parameters `board_rank_positions_m`, `board_file_positions_m` are derived from them.
- Physics: `mujoco` tier, arm contact stiffness 200000, damping 1000, substep 2 ms; both arms use `robot/piper/piper.urdf` (see [robot.md](../../../docs/robot.md)).
- Layout parameters and the positions of each level are in [task.yaml](task.yaml); the expanded initial scenes are in [scenes/](scenes/).

## Levels

<!-- generated:levels begin -->
| Level | Name | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|---|
| L1 | One move | 12 mm | 8.6° | 60 s | 48 s | static | 2 ms | 0.5 |
| L2 | Six-piece setup on the near side | 8 mm | 8.6° | 340 s | 272 s | static | 2 ms | 0.5 |
| L3 | Mate in one by capture, several patterns | 10 mm | 8.6° | 120 s | 96 s | static | 2 ms | 0.5 |

L3 is a rule objective: one goal, no reference final state.
<!-- generated:levels end -->

Difficulty ladder: L1 moves one specified piece while the other two stay still, tolerance 12 mm; L2 requires reading the diagram and moving six pieces from the box to the near half of the board on the left-arm side, with four pre-placed pieces that must not be touched, tolerance 8 mm; L3 gives no answer, only the initial position and the rule "mate in one": the unique mating move must be found and played, with the move and capture on the right-arm side, tolerance 10 mm (wider than L2: the difficulty of L3 is finding the mate and the capture, not alignment precision, see the design notes). The pose tolerance in the table is not used on its own: the flatness criterion is fixed at a vertical-axis tilt of less than 0.15 rad (see `chess_placed`).

| Level | Position | Goal |
|---|---|---|
| L1 | the types and initial intersections of three pieces are sampled by seed; the moving piece is a red chariot, cannon, horse or soldier | two different legal basic-move target points; the other pieces stay still |
| L2 | four pre-placed pieces stay; six pieces are chosen from red and black chariots, cannons, horses and soldiers, and the box arrangement is shuffled | a permutation drawn from the reachable target layouts; the two variants use different diagrams |
| L3 | 12 independent capture-and-mate positions covering three kinds of mate: horse and cannon, double chariot, horse and chariot | the unique mate in one; the two splits are separated by base position, then randomly mirrored |

## Goals and scoring

<!-- generated:goals begin -->
**L1**: 2 goal variants (seed 0, test split)

- Variant 0 (`diagram_0`): Move the red chariot marked "車" to a new point on the Chinese chess board in front of you and avoid touching the other pieces: a brush lowers the grade, and knocking a piece over or pushing it off its point fails. The board lies sideways: red's side is on your left, black's side on your right, and the river runs away from you across the middle. Number the 9 board lines that run from left to right 1 to 9, starting at the far edge, and the 10 lines that run toward you 1 to 10, starting at your right. Set the piece down flat within 12 mm of the point where left-right line 6 crosses front-back line 1, then release it and let it rest for 1 s.
- Variant 1 (`diagram_1`): Move the red chariot marked "車" to a new point on the Chinese chess board in front of you and avoid touching the other pieces: a brush lowers the grade, and knocking a piece over or pushing it off its point fails. The board lies sideways: red's side is on your left, black's side on your right, and the river runs away from you across the middle. Number the 9 board lines that run from left to right 1 to 9, starting at the far edge, and the 10 lines that run toward you 1 to 10, starting at your right. Set the piece down flat within 12 mm of the point where left-right line 5 crosses front-back line 3, then release it and let it rest for 1 s.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `grasp_piece` | 0.25 | `held` | — | — |
| `piece_at_target` | 0.65 | `chess_placed` | `grasp_piece` | judged at the end only |
| `others_undisturbed` | 0.1 | `chess_undisturbed` | `piece_at_target` | judged at the end only |

Additional success conditions: `chess_undisturbed`; quality metric: `chess_quality`; all variants share these checkpoints.

**L2**: 2 goal variants (seed 0, test split)

- Variant 0 (`diagram_0`): Set up the position drawn on the printed diagram card lying flat on the table to the right of the board. Take the 6 pieces from the wooden box on your left and set each one flat, within 8 mm, on the point where the diagram shows it, matching its colour (red or black) and its character. The diagram is printed turned like the board, with its BLACK SIDE edge on your right and its RED SIDE edge on your left. The 4 pieces already on the board are drawn too; avoid touching them or any piece you have placed: a brush lowers the grade, and knocking a piece over or pushing it off its point fails. Release every piece and leave it still for 1 s.
- Variant 1 (`diagram_1`): Set up the position drawn on the printed diagram card lying flat on the table to the right of the board. Take the 6 pieces from the wooden box on your left and set each one flat, within 8 mm, on the point where the diagram shows it, matching its colour (red or black) and its character. The diagram is printed turned like the board, with its BLACK SIDE edge on your right and its RED SIDE edge on your left. The 4 pieces already on the board are drawn too; avoid touching them or any piece you have placed: a brush lowers the grade, and knocking a piece over or pushing it off its point fails. Release every piece and leave it still for 1 s.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `piece_0` | 0.15 | `chess_placed` | — | judged at the end only |
| `piece_1` | 0.15 | `chess_placed` | — | judged at the end only |
| `piece_2` | 0.15 | `chess_placed` | — | judged at the end only |
| `piece_3` | 0.15 | `chess_placed` | — | judged at the end only |
| `piece_4` | 0.15 | `chess_placed` | — | judged at the end only |
| `piece_5` | 0.15 | `chess_placed` | — | judged at the end only |
| `others_undisturbed` | 0.1 | `chess_undisturbed` | `piece_0`, `piece_1`, `piece_2`, `piece_3`, `piece_4`, `piece_5` | judged at the end only |

Additional success conditions: none; quality metric: `chess_quality`; all variants share these checkpoints.

**L3**: 1 goal variant (seed 0, test split)

- Variant 0 (`mate_in_one`): Red to move: find the one red move that checkmates black under standard Chinese chess rules and play it on the board in front of you. Red pieces have red characters and red's side is on your left; black's side is on your right. If the move captures a black piece, first lift that piece off the board and lay it flat inside the wooden box to the right of the board, then set the red piece flat within 10 mm of that point. Avoid touching any other piece: a brush lowers the grade, and knocking a piece over or pushing it off its point fails. Finish with every piece lying flat, released and still for 1 s.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `grasp_correct_piece` | 0.2 | `chess_grasp_mating` | — | — |
| `move_is_mate` | 0.55 | `chess_mate` | — | judged at the end only |
| `captured_removed` | 0.15 | `chess_captured_removed` | — | judged at the end only |
| `others_undisturbed` | 0.1 | `chess_undisturbed` | `move_is_mate` | judged at the end only |

Additional success conditions: none; quality metric: `chess_quality`.
<!-- generated:goals end -->

- Predicate `chess_placed`: the piece is within `tolerance_m` of the target intersection, lies flat (vertical-axis tilt below 0.15 rad, a fixed value that does not read `tolerance_rad`; glyph orientation does not count), is not held, and is stable for 1 s after release (moves less than 2 mm / 2 degrees, no robot contact).
- Predicate `chess_undisturbed`: pieces that should not move have not been knocked over, pushed off their intersection or left tilted. Specifically: maximum tilt over the whole episode no more than `knock_over_tilt_deg` (30 degrees), maximum horizontal offset over the whole episode no more than `tolerance_m` (L1 12 mm, L2 8 mm, L3 10 mm, the radius of "being on the intersection"), flat at the end (tilt below 0.15 rad) and not held. A light brush does not fail: if the robot touches a piece without crossing these limits, only Q is reduced (see `chess_quality`). L2 also requires that a piece that has already been placed (stable for 1 s at its target) is not moved by more than 4 mm afterwards; being touched later counts only as a brush. The offset counts only the horizontal component; the lift of a piece tipped up by a fingertip is not counted as offset. This history is recorded by `ChessTracking`. In L3, "the pieces that should move" are decided by the mating move corresponding to the measured position (the moving piece and the captured piece). `others_undisturbed` is judged only at the end, with all placement checkpoints of the level as prerequisites (L1 `piece_at_target`, L2 all `piece_*`, L3 `move_is_mate`): it holds trivially if nobody touched a piece, and without a move these 0.1 are not awarded. L1 also lists the same predicate as an extra success condition, rechecked on success.
- Predicate `chess_grasp_mating` (L3): the piece held in the hand is the one that has a mating move.
- Predicate `chess_mate` (L3): rebuild the whole position from the measured poses. Every piece must be flat and released, and either within `tolerance_m` of an intersection or in the effective interior of the piece box (leaving the piece radius plus 6 mm from the box edge, with a height differing from lying flat on the box bottom by no more than `tolerance_m`); no two pieces on one point. Then, among all legal mating moves of the original position, find one that matches the measured position exactly (including the captured piece in the box), with all pieces stable for 1 s. Any legal mate counts.
- Predicate `chess_captured_removed` (L3 capture positions): it is already checkmate and the captured piece is in the piece box.
- Quality metric `chess_quality`: for L1/L2 the mean of the tolerance kernels of the target landing errors; for L3 1 (the measured position is checkmate) or 0. L3 has no target poses (`targets` is empty). Each brushed piece (one that should not move but was touched by the robot, or whose horizontal offset exceeds `brush_offset_m` of 2 mm; in L2 also a piece touched after being placed) costs a further `brush_quality_cost` (0.1), down to a minimum of 0, and the deducted pieces are recorded in `brushed_pieces`. `quality.pass` is 0: success is decided only by the checkpoints, and brushes only lower the score and never fail the episode.

## Randomisation and splits

- Layout, piece identities, box arrangement and targets each use random streams derived from the seed. The same seed, level, split and variant rebuild the same problem; a sampling failure is an explicit error.
- L1 draws three initial positions from near-side reachable intersections; the type of the moved red piece covers chariot, cannon, horse and soldier; the identities of background pieces must also respect the movement restrictions of their intersections; the two landing points follow the basic move of that piece and leave room to grasp without touching other pieces.
- L2 chooses six of eight red and black piece identities and shuffles the correspondence between the 3 x 2 cells of the box and the target intersections; constrained sampling prevents impossible intersections such as a red soldier behind its starting line. The paper diagram and reference image are drawn from the same recipe, with icons from the corresponding real piece assets.
- The L3 problem bank has 12 non-mirror-duplicate base capture-and-mate positions, 8 for training and 4 for test. Mirror images follow the split of the original position; each problem is first checked for piece count, no duplicate intersections, and the points that soldiers, generals, advisers and elephants may occupy, then verified for: neither side initially in check, exactly one mating move, and at least two checking but non-mating decoy moves. Static checks do not replace retrograde analysis of a full game history.
- The two splits only determine the ownership of the L3 problem bank; piece and board appearance are the same.
- L1/L2 each have two different goal variants; the L2 tabletop prints only the current diagram, so the scene hashes of the two variants differ. L3 has only one rule goal. The full sampling result enters the config hash; the problem bank and icons are published with the assets.

## Design notes

- **The full board lies sideways**: the original full board is used, neither shrunk nor cut to a half board. Lying sideways, each side is served by one arm; note that the "far end" (large x) and the "opposite bank" (the half of the board near the other arm) are different things. Intersections at the far end of the board, x ~ 0.47-0.57 m, already fail the reachability pre-screen for grasps even without neighbouring pieces, so all six L2 targets are in the near half, x 0.17-0.37 m, on the left-arm side.
- **Pieces are not shrunk**: all three levels use dia. 44 x 16 mm, and the difficulty comes from tolerance and task content. The normal line spacing is only about 50 mm, so finger room between neighbouring pieces is limited: the L3 capture positions deliberately leave a whole empty row between the captured piece and the horse, since otherwise a 44 mm piece would block the fingers in two orthogonal directions.
- **Contact**: with sliding friction only (contact dimension 3) a piece spins between two fingers about the grip axis, so pieces use contact dimension 4 plus torsional friction.
- **Check the initial endgame position first**: filling black's back rank or third rank with black soldiers lets a move engine find the mate, but black soldiers cannot legally retreat to those ranks → only whether the next move is legal was verified, not whether the initial position is legal → the double-chariot positions use a black chariot and elephant on the back rank as blocker/captured piece, and the horse-and-chariot positions use a black adviser; the generator and the run time both check soldier ranks and files, the landing points of generals, advisers and elephants, the piece counts and both generals, and still require a unique capturing mate and two kinds of non-mating check decoys.
- **The diagram paper was 90 degrees off the board** → the paper was originally rotated −90 degrees, so from the robot's side `BLACK SIDE` was at the far end, whereas the board rotated +90 degrees has black on the robot's right; the icon positions were back-computed from texture coordinates and the paper and board differed by −90 degrees → the paper is now rotated 180 degrees, the same way as the board, and the instruction says that the `BLACK SIDE` edge is on the right (L2).
- **L3 is a rule goal**: a position counts as one problem and several legal solutions are not packaged as several goals; the reference image only draws the initial position and does not leak the answer. `layouts.py` checks the position at generation time: neither side is in check at the start, exactly one mating move, and at least two decoy moves that give check but do not mate. The mates cover horse and cannon, double chariot, and horse and chariot.
- **L1 text and moves are generated together**: after random piece replacement the instruction names the actual identities and the target is sampled from the basic moves of the rule engine; a cannon is never asked to move diagonally.
- **L3 tolerance of 6 mm was too tight**: a run found the right mate and also put the captured piece into the piece box, but the red horse stopped 6.97 mm from the target intersection, 0.97 mm beyond 6 mm, and `chess_mate` did not hold (recomputed from the final-frame poses: it fails at 6 mm and holds at 10 mm). L3 asks for finding the mate and playing it, while alignment precision is already examined in L1/L2; with a normal line spacing of about 50 mm and about 40 mm across the river, 10 mm is far less than the distance to the neighbouring intersection and cannot mistake another intersection for the target → the L3 tolerance was relaxed from 6 mm to 10 mm. This is a design change and not a relaxation for a particular seed. `tolerance_m` remains the only radius of "being on the intersection", used both by `chess_mate` for landing points and the piece-box interior height and by `chess_undisturbed` for whether a piece that should stay has been pushed off, so they stay coupled: position reconstruction assigns each piece to the intersection within `tolerance_m` of it, and with a separate, smaller "pushed off" radius a piece could be in the contradictory state of "counted as staying at its point in `chess_mate` but counted as pushed off in `chess_undisturbed`". The cost is that in L3 a piece that should stay and is pushed 6-10 mm only counts as a brush (Q deducted) and no longer fails. The L3 tolerance (10 mm) is therefore wider than L2's (8 mm), so the difficulty ladder is no longer monotonic in this item; L1/L2 are unchanged.
- **Disturbance is only measured**: `ChessTracking` only records contact, the maximum horizontal offset, the maximum tilt and later disturbance of placed pieces, and never drives an object or rewrites a pose.
- **A brush is not a knock-over** → originally any contact of the robot with a piece that should not move failed `others_undisturbed`; an L3 run failed because a fingertip brushed the adjacent red general (tilt 8.4 degrees, horizontal 2.2 mm, then settled back to its point), which is as severe as really knocking it over → failure now depends only on how large the disturbance is: tilt above 30 degrees (knocked over), horizontal offset above `tolerance_m` (left the intersection), or not flat at the end; a brush that does not cross the limits costs 0.1 of Q per piece, and `quality.pass` was changed to 0. The thresholds come from measurement: untouched pieces tilt at most 3.6 degrees and shift at most 1.74 mm horizontally; the two brushes of that run tilted 8.4 and 16.9 degrees and moved 2.2 and 3.0 mm horizontally, both settling flat again; a pushed-off piece moved 19 mm and a piece knocked away tilted 129 degrees.

## Assets and regeneration

| Asset | Generator |
|---|---|
| `tasks/a3/chinese_chess/`: 14 red and black piece GLBs, the full board `board-full.glb`, `manifest.json`, `LICENSE.md` | `scripts/assets/import-chinese-chess.py` (splits out the pieces), then `scripts/assets/prepare-full-chess-board.py --output NEW_REVIEW_DIR` (continuous wood-grain PBR, accurate grid lines, the original river legend) |
| `station/appearance/piece_tray-wood-v1.glb`: piece-box appearance | `scripts/assets/prepare-chess-tray.py` |
| `tasks/a3/diagram/`: real empty-board PBR base image, 14 upright piece icons and the projection/source manifest | `scripts/assets/render-a3-card.py --output NEW_REVIEW_DIR`, baked once in the asset dev tree; composited per problem at run time |

- The pieces and board mesh come from "Chinese Chess" on Sketchfab (author chung_the_artist, CC BY 4.0); the attribution and a description of changes are in `LICENSE.md`; the board surface and piece-box wood grain come from the CC0 photographed material `wood_table_001`. The board mesh, UV and collision geometry are unchanged, and the grid lines are read directly from `RANK_PIXELS`, `FILE_PIXELS` in `geometry.py`. The original models and materials are in the generator input ([assets.md](../../../docs/assets.md)).
- **Dark and light round patches, broken grain and reflective seams were left after removing the pieces** → the old patching repeated a 53-pixel-high strip of wood grain into the piece mask and kept the original texture outside the mask, so base colour, normals and roughness were all discontinuous → the whole board face uses one continuous photographed wood grain, with a shallow engraved grid, non-metallic roughness and normals rebuilt, and only the ink of the river legend taken from the original texture; the diagram was re-baked accordingly.
- The wood face uses a semi-matt varnish, with roughness varying subtly with the real grain; the black grid lines, border and river legend use a smoother non-metallic paint finish (roughness 0.13-0.22 against 0.32-0.56 for the wood), producing narrow highlights that change with light and viewing angle. The reflection is not painted into the base colour; the paper diagram is re-baked with the same PBR appearance.
- `scripts/assets/render-a3-appearance.py` produces review scene images with the offline renderer and generates no assets ([rendering.md](../../../docs/rendering.md)).
- The diagram base image comes from the same `board-full.glb` as the scene, and the icons use the same PBR lighting and top-down direction. The current pieces are placed by the perspective projection of the real grid lines; L1/L2 draw the chosen target and L3 draws only the initial position. `BLACK SIDE`, `RED SIDE`, the move hint and the coordinates are all on the paper margin outside the board and do not cover it. It is a design reference image and not a completed physical run.
