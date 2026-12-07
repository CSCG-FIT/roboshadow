# P4 Interlocking Puzzles

The arms find the one movable part of a puzzle, free it along its degree of freedom, take it out and place it on a felt pad. L1 is a set of take-apart wooden pieces with orientation and polyline extraction (three families: bayonet peg, round-head keyhole peg, dovetail slider), L2 is a set of sequential mechanisms (three families: mechanism wooden lock, gate keyhole, latch slider), and L3 is a six-piece burr puzzle. Abilities tested: precision, spatial reasoning and bimanual division of labour.

## Overview

- The three levels share one set of action primitives: find the single degree of freedom → move the constrained part along it → place the removed part on a felt pad. L1 is a take-apart puzzle, L2 a sequential mechanism, L3 an interlocking puzzle.
- For L1 and L2 each seed first draws a mechanism family uniformly, then a size template within the family; the three families of a level are unlocked by different motions (rotation; two turns followed by lifting; horizontal extraction along a random swing angle; or two-step and three-step dependency orders), so one memorised motion cannot solve them.
- Locking relies entirely on rigid-body geometry and physical joints: no magnets, welds, scripted state or rewritten poses. In L2 the sliders and gates are prismatic joints, the latches and levers are revolute joints, and the other parts are free rigid bodies or static fixtures.
- The position tolerance of each level is also the total clearance between parts: 6 / 3 / 1.5 mm (`GAPS` in `__init__.py`); the higher the level, the tighter the fit.
- There is a felt pad on each side of the table. A part counts as placed only if it is at rest on the pad after release.
- Behind the table, English step cards face the top camera: L1/L2 each have one four-panel picture (chosen by mechanism family and direction), L3 has two four-panel pictures. The policy observation contains no reference image; the steps are printed only on these cards. The English instruction states where the cards are, that the card colours differ from the real parts (match by shape), which pad to place on, and how long the part must rest after release. L1/L2 demonstrate the basic motion, while the exact direction and placement still depend on the current mechanism and instruction; the reset variants of the L2 mechanism wooden lock and gate keyhole additionally require pushing the slider or gate back according to the written instruction. L3 selects the complete disassembly demonstration for the current catalogue design.

## Scene and objects

| Object | Description |
|---|---|
| `mat_left`, `mat_right` | felt pads 360 x 300 x 4 mm centred at (0.24, ±0.29) m, static; regions `rest_left`, `rest_right` |
| `instruction_card_<n>` | static paper step card, 0.8 mm thick; a 270 mm square card in L1/L2, two 220 mm square cards in L3; size and position in `task.yaml` |
| `lock_base` (L1 bayonet) | lock base 120 x 120 x 40 mm: a 76 mm square, 20 mm high cavity capped by an 8 mm cover plate with a (60 + gap) x (30 + gap) mm slot; static |
| `peg` (L1 bayonet) | wooden peg: bottom peg head 60 x 30 x 12 mm, dia. 24 x 70 mm shaft, and a 70 x 16 x 12 mm crossbar on top parallel to the head, so the head orientation is visible from above |
| `lock_base` (L1 keyhole, L2 gate) | keyhole lock base: 12 mm base plate, 20 mm high cavity, 8 mm cover plate; the cover has a narrow slot (24 + gap) mm wide, ending in a wide opening that is a square of (peg-head circumscribed diameter + gap); the rigid-body origin is at the centre of the wide opening, local x pointing from the start to the opening; static |
| `peg` (L1 keyhole, L2 gate) | round-head peg: a 16-point star head with circumscribed diameter 44 mm (compact template 40 mm) and thickness 12 mm (four square plates of side 31 / 28 mm stacked at 22.5 degree offsets, narrowest 0.85 x the circumscribed diameter, still wider than the narrow slot), a dia. 24 x 70 mm shaft, and a dia. 28 x 10 mm round cap at the top; the head starts below the narrow-slot start, one stroke from the wide opening (L1 32 / 28 mm, L2 60 mm) |
| `slider` (L2 gate) | gate 12 x 90 x 12 mm floating 1 mm above the cover plate, bridging the narrow slot between the peg shaft and the wide opening; a prismatic joint along the slot normal (always towards +x, away from the robot); after a push of 73.5 mm the whole gate (with its knob) clears the narrow slot and the wide opening; the dia. 18 x 35 mm knob is at the tail end, offset 10 mm towards the wide opening to clear the peg cap |
| `lock_base` (L1 slider, L2 lever) | rail base: a T-shaped guide groove along x, groove width (36 + gap) mm, height (10 + gap/2) mm, with 8 mm retaining strips on both sides leaving only a (20 + gap) mm opening; the far end (+x) is a stop block and the near end (−x, towards the robot) is open; length 100 / 115 mm; static |
| `key_bar` (L1 slider, L2 lever) | T-shaped slider: 36 x 10 mm wide base with a 20 x 24 mm narrow neck, length 140 / 150 mm; projects about 50 mm out of the rail mouth towards the robot; the L2 slider also has an 8 x 20 x 10 mm stop on the top face of its far end |
| `latch` (L2 lever) | lever: a vertical revolute joint beside the rail, the arm lying across the top of the slider 3 mm in front of the stop; it can only turn 90 degrees towards the rail mouth; a dia. 20 x 40 mm knob at the end |
| `lock_body` (L2 mechanism wooden lock) | lock body 140 x 100 x 46 mm, with a tunnel through along y of 25 mm cross-section plus clearance; static |
| `key_bar` (L2 mechanism wooden lock) | key bar 25 x 150 x 25 mm with a transverse groove on its top, one end projecting 50 mm out of the lock body |
| `slider` (L2 mechanism wooden lock) | slider on the top cover with a dia. 18 mm knob; a prismatic joint along ±x with 34 mm travel; its tongue passes through the long slot in the cover and reaches 5.5 mm into the key bar's transverse groove |
| `latch` (L2 mechanism wooden lock) | latch: a revolute joint about a vertical axis, 90 degrees of travel; a dia. 20 x 40 mm knob at the lever end; when closed it blocks the slider's end face |
| `cradle` (L3) | cradle: a 200 x 200 x 15 mm base plate holds the vertical bars, and end pads hold both ends of the lower crossbar and the protruding end of the two longitudinal bars; static |
| `burr_KX` ... `burr_H2` (L3) | six 2 x 2 x 10-unit wooden bars with a 12 mm unit (24 x 24 x 120 mm): upper and lower crossbars `KX`/`LX` along x, left and right vertical bars `V1`/`V2`, front and rear longitudinal bars `H1`/`H2` along y, each offset by 2 units along its own axis |

- All parts are procedurally generated from boxes and cylinders (`common.puzzle_asset`); appearance and collision bodies agree.
- The dependencies of L2 are visible from the appearance: the latch blocks the slider, and the slider's tongue locks the key bar. The tunnel wall on the slider side has a notch along the tongue path so that the tongue can be pushed through.
- L3 is a solid burr puzzle: each unit cell belongs to exactly one bar, and cutting a notch means giving the cell to another bar.
- The three working cameras use the real-rig calibration of the shared workbench and the task does not reposition the top camera; control interpolation is `linear`.
- All layout parameters are in [task.yaml](task.yaml); the expanded initial scenes are in [scenes/](scenes/).

## Levels

<!-- generated:levels begin -->
| Level | Name | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|---|
| L1 | Take-apart wooden pieces · orientation and bent-path extraction | 6 mm | 15° | 100 s | 80 s | static | 1 ms | 0.5 |
| L2 | Wooden trick locks · sequential unlocking | 3 mm | 5° | 180 s | 144 s | static | 1 ms | 0.5 |
| L3 | Six-piece burr · piece-by-piece disassembly | 1.5 mm | 3° | 600 s | 480 s | static | 1 ms | 0.5 |
<!-- generated:levels end -->

Difficulty ladder: the primitives are the same at all three levels but deepen level by level. L1 has a single part with a single degree of freedom and 6 mm clearance: the bayonet peg is turned into alignment and pulled out; the round-head peg slides along the narrow slot to the wide opening and is pulled out; the dovetail slider is drawn out of its rail whole. L2 requires seeing the dependency order, each step being an L1-type motion, with 3 mm clearance: the mechanism wooden lock needs the latch turned open, the slider pushed aside and the key bar drawn out in turn; the gate keyhole needs the gate pushed open, then the round-head peg slid and pulled out; the latch slider needs the lever turned away, then the slider drawn out. L3 requires finding the one movable key bar among six wooden bars and then pulling or lifting out the rest in dependency order, the two arms dividing the bars by position, with 1.5 mm clearance. The reference force `force_ref` of the quality metric also tightens by level: 20 / 15 / 10 N. The pose tolerances in the table do not enter the judgement: the alignment tolerance of the L1 bayonet is derived from the clearance, and the L2 latch only needs to turn through 80 degrees.

## Goals and scoring

<!-- generated:goals begin -->
**L1**: 2 goal variants (seed 0, test split)

- Variant 0 (`mat_left`, Pull out the T-profile bar · left felt mat): A wooden T-profile bar sits in a rail that is turned at an angle on the table; its wide base runs under the rail's lips and the far end of the rail is closed. Grasp the end of the bar that sticks out and pull the bar out along the rail's own direction through the open end, not straight toward you, then put it on the felt mat on your left. The printed step card on the far side of the table shows the steps, with arrows in the real directions; match parts by shape, since its colours differ from the real ones. Work gently without forcing a jammed part. The removed part counts as placed once it is released and lies entirely on the mat, still, for 1 s.
- Variant 1 (`mat_right`, Pull out the T-profile bar · right felt mat): A wooden T-profile bar sits in a rail that is turned at an angle on the table; its wide base runs under the rail's lips and the far end of the rail is closed. Grasp the end of the bar that sticks out and pull the bar out along the rail's own direction through the open end, not straight toward you, then put it on the felt mat on your right. The printed step card on the far side of the table shows the steps, with arrows in the real directions; match parts by shape, since its colours differ from the real ones. Work gently without forcing a jammed part. The removed part counts as placed once it is released and lies entirely on the mat, still, for 1 s.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `grasp` | 0.2 | `held` | — | Grasp the bar |
| `slide` | 0.2 | `displaced` | — | Slide along the rail |
| `key_out` | 0.4 | `beyond` | `slide` | Pull out of the rail |
| `place` | 0.2 | `resting` | `key_out` | Lay flat on the left felt mat; judged at the end only |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `grasp` | 0.2 | `held` | — | Grasp the bar |
| `slide` | 0.2 | `displaced` | — | Slide along the rail |
| `key_out` | 0.4 | `beyond` | `slide` | Pull out of the rail |
| `place` | 0.2 | `resting` | `key_out` | Lay flat on the right felt mat; judged at the end only |

Additional success conditions: `resting`; quality metric: `puzzle_force`.

**L2**: 2 goal variants (seed 0, test split)

- Variant 0 (`extract`, Open the trick lock): Open the wooden trick lock in front of you in this order: turn the latch lever by its knob until it stops (it turns only one way), push the slider on top by its knob along its slot until it stops, then pull the key bar out of the tunnel from the end that sticks out and put it on the felt mat on your right. The printed step card on the far side of the table shows the steps, with arrows in the real directions; match parts by shape, since its colours differ from the real ones. Work gently without forcing a jammed part. The removed part counts as placed once it is released and lies entirely on the mat, still, for 1 s.
- Variant 1 (`restore_slider`, Open the trick lock and restore the slider): Open the wooden trick lock in front of you in this order: turn the latch lever by its knob until it stops (it turns only one way), push the slider on top by its knob along its slot until it stops, then pull the key bar out of the tunnel from the end that sticks out and put it on the felt mat on your right. Finally push the slider back to where it started. The printed step card on the far side of the table shows the steps, with arrows in the real directions; match parts by shape, since its colours differ from the real ones. Work gently without forcing a jammed part. The removed part counts as placed once it is released and lies entirely on the mat, still, for 1 s.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `latch` | 0.2 | `rotated` | — | Turn the latch open |
| `slider` | 0.25 | `displaced` | `latch` | Push the slider aside |
| `key_out` | 0.45 | `beyond` | `slider` | Pull out the key bar |
| `place` | 0.1 | `resting` | `key_out` | Lay flat on the right felt mat; judged at the end only |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `latch` | 0.2 | `rotated` | — | Turn the latch open |
| `slider` | 0.2 | `displaced` | `latch` | Push the slider aside |
| `key_out` | 0.35 | `beyond` | `slider` | Pull out the key bar |
| `place` | 0.1 | `resting` | `key_out` | Lay flat on the right felt mat |
| `slider_restored` | 0.15 | `displaced` | `place` | Push the slider back; judged at the end only |

Additional success conditions: `resting`; quality metric: `puzzle_force`.

**L3**: 2 goal variants (seed 0, test split)

- Variant 0 (`mat_left`, Take the burr apart · key piece on the left felt mat): Take the wooden burr puzzle in the cradle completely apart. Only one piece can move at the start: remove it first and put it on the felt mat on your left. Then remove the other pieces one at a time, each with one straight pull or lift, and put them on either felt mat. The printed step cards on the far side of the table, read left to right, show the full removal order; there FRONT BAR is the left-right bar farther from you and REAR BAR the nearer one. Card colours differ from the real pieces: match pieces by shape. Work gently without forcing a jammed piece. Lay the pieces on the mats apart from each other, not touching or stacked. You are done when every piece is released and lies still on a mat for 2 s.
- Variant 1 (`mat_right`, Take the burr apart · key piece on the right felt mat): Take the wooden burr puzzle in the cradle completely apart. Only one piece can move at the start: remove it first and put it on the felt mat on your right. Then remove the other pieces one at a time, each with one straight pull or lift, and put them on either felt mat. The printed step cards on the far side of the table, read left to right, show the full removal order; there FRONT BAR is the left-right bar farther from you and REAR BAR the nearer one. Card colours differ from the real pieces: match pieces by shape. Work gently without forcing a jammed piece. Lay the pieces on the mats apart from each other, not touching or stacked. You are done when every piece is released and lies still on a mat for 2 s.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `removed_KX` | 0.15 | `removed` | — | Find and remove the key piece, the upper bar |
| `removed_H1` | 0.12 | `removed` | — | Remove the front bar |
| `removed_H2` | 0.12 | `removed` | — | Remove the rear bar |
| `removed_LX` | 0.12 | `removed` | — | Remove the lower bar |
| `removed_V1` | 0.12 | `removed` | — | Remove the left post |
| `removed_V2` | 0.12 | `removed` | — | Remove the right post |
| `all_placed` | 0.25 | `all_removed` | `removed_KX`, `removed_H1`, `removed_H2`, `removed_LX`, `removed_V1`, `removed_V2` | All six sticks apart; judged at the end only |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `removed_KX` | 0.15 | `removed` | — | Find and remove the key piece, the upper bar |
| `removed_H1` | 0.12 | `removed` | — | Remove the front bar |
| `removed_H2` | 0.12 | `removed` | — | Remove the rear bar |
| `removed_LX` | 0.12 | `removed` | — | Remove the lower bar |
| `removed_V1` | 0.12 | `removed` | — | Remove the left post |
| `removed_V2` | 0.12 | `removed` | — | Remove the right post |
| `all_placed` | 0.25 | `all_removed` | `removed_KX`, `removed_H1`, `removed_H2`, `removed_LX`, `removed_V1`, `removed_V2` | All six sticks apart; judged at the end only |

Additional success conditions: `all_removed`; quality metric: `puzzle_force`.
<!-- generated:goals end -->

- The generated block above only shows the mechanism family drawn for seed 0; the checkpoints of each family are as follows (the two variants of each L1 family and of the L2 lever differ only in the placement pad, and the instruction and the arm that places it follow; variant 1 of the L2 gate and mechanism wooden lock additionally requires pushing the gate or slider back to its original position).
- L1 bayonet: `unlock` (`aligned`) requires the peg head to be still under the cover plate with its orientation within 0.9 x asin(clearance / current head length) of the slot (about 5.2 degrees for standard L1, with a period of 180 degrees); `extract` (`cleared_above`) requires every collision vertex of the peg to be above the upper surface of the cover plate.
- L1 keyhole: `grasp` (`held`) 0.1; `corner_1`, `corner_2` (`in_slot`) 0.1 each, passing two turns in order: the peg shaft axis (rigid-body origin) enters the next narrow-slot segment and clears the square junction at the turn (at least half a slot width from the turning point) while the peg head is still under the cover plate; `unlock` (`in_window`) 0.2, prerequisite the second turn, the peg head still under the cover plate with the projection of the whole head inside the wide opening (0.5 mm contact penetration allowed), or the head's top face already raised more than half the thickness into the cover plate; `extract` (`cleared_above`) 0.3, prerequisite `unlock`; `place` (`resting`) 0.2.
- The keyhole judgement only asks whether something is geometrically possible and does not prescribe a path: in L1 the peg shaft has ±3 mm lateral margin in the slot (slot width = shaft diameter + clearance) and may cut the inside corner at a turn, reaching about 4.2 mm from the turning point at most; the head has about 3 mm margin in every direction in the wide opening. An earlier judgement required the rigid-body origin to be within 2.7 mm (0.45 x clearance) of the turning point or of the opening centre, which is stricter than the physical margin and, sampled on the 0.1 s scoring tick, gave only P = 0.1 to episodes that cut the inside corner or stopped at the edge of the margin even though the peg was really taken out → it was replaced by "entered the next slot segment" and "head projection inside the wide opening or already raised into it".
- L1 slider: `grasp` (`held`) 0.2; `slide` (`displaced`) 0.2, the slider moves at least half the extraction stroke along this episode's rail opening direction; `key_out` (`beyond`) 0.4, all vertices beyond the rail mouth by 4 mm; `place` (`resting`) 0.2.
- L2 gate: `gate` (`displaced`) 0.2, the gate moves at least stroke − 4 mm in the push direction; `unlock`, `extract`, `place` are 0.2 / 0.4 / 0.2, each with the previous one as prerequisite; the gate keyhole keeps a straight slot. The round-head peg is placed on the pad on the side of its start (done by the arm on the same side); variant 1 adds `gate_restored` (`displaced`, the gate back within 4 mm of its original position, prerequisite `place`, also a success condition), with weights 0.2 / 0.15 / 0.35 / 0.15 / 0.15.
- L2 lever: `latch` (`rotated`) 0.2, the lever turns at least 80 degrees; `slide`, `key_out`, `place` as for the L1 slider, each with the previous one as prerequisite.
- L2 mechanism wooden lock: `latch` (`rotated`) requires the latch to turn at least 80 degrees from its initial orientation; `slider` (`displaced`) requires the slider to move at least 30 mm in the push direction; `key_out` (`beyond`) requires every vertex of the key bar to be 4 mm beyond the exit edge of the lock body. Variant 1's `slider_restored` requires the slider back within 4 mm of its original position and is also a success condition; it is judged only at the end, and at timeout `requires` is not checked, and since the slider starts at its original position, doing nothing earns P = 0.15 at timeout.
- L3: one checkpoint per bar, predicate `removed`: the bar is at rest on a pad for 1 s after release and separated from every other bar (no contact force, and no collision vertex of either bar lies within a 5 mm expansion of the other bar's bounding box in its own frame). The key bar must be on the pad named by the variant, the other five on either pad, and the key bar must also be separated at that moment. `all_placed` (`all_removed`) requires all six to be mutually separated and at rest on the pads for 2 s. The instruction asks for the bars to be laid apart on the pads and not stacked.
- `resting`: the part is released, the projections of all vertices are within the pad area, the lowest point is no more than 6 mm above the pad surface, and in 1 s it moves no more than 2 mm / 2 degrees with no robot contact; orientation is not checked, so a peg that the L1 instruction asks to stand upright also counts when lying on the pad.
- Quality metric `puzzle_force`: the `PuzzleContacts` mechanism records the peak total contact force between each puzzle part (the L1 peg, the L2 key bar, the six L3 bars) and the other puzzle components (recorded from the first substep of the episode, so settling contact forces at the start count too), scores it with a tolerance kernel (1 up to `force_ref`, falling to 0 at twice that), and averages over the parts the robot has touched; Q = 0 if the robot touched no part at all. The goal's pass line `pass` is 0.5, which for a single part corresponds to a peak of at most 1.5 x `force_ref`. The robot's peak force on parts and "burst" events (a part moving faster than 0.5 m/s without robot contact) are only reported and not scored.
- Success requires P = 1, the success conditions to hold, Q >= 0.5 and no protective stop; the definitions of P, Q and SR are in [evaluation.md](../../../docs/evaluation.md).

## Randomisation and splits

- Mechanism family, structure, position and appearance use independent seed-derived random streams (`family`, `structure`, `layout`, `appearance`). The family is drawn uniformly; the bayonet peg and the mechanism wooden lock each have standard, compact and long size templates, the keyhole and the two slider kinds each have two, and the gate keyhole has one; the templates keep the unlocking principle, grasp width and the absolute clearance. Slots, narrow slots, wide openings, guide grooves, key-bar exits and strokes are derived from the actual sizes.
- L1 bayonet randomises the slot orientation, the initial peg angle and a ±10 mm lock-base position; the keyhole randomises eight sliding directions (every 45 degrees), a ±10 mm wide-opening position, a ±2 mm peg-head start and any peg yaw; the slider lock base is perturbed ±10 mm along both axes. L2 mechanism wooden lock randomises the slider, exit and latch directions, and the lock body is perturbed ±10 mm along both axes; the gate keyhole has standard and compact templates and two random sliding directions (±y), and the gate is always pushed open towards +x, away from the robot (pushing it towards ±y would put the pushed-open gate knob in the way of the peg's route to the pad on that side); the lever slider randomises the lever side (which fixes the turning direction) and the template; L3 draws from two burr-puzzle designs in the catalogue (in both the key bar is the upper crossbar `KX`; they differ only in which longitudinal bar is lifted and which is pulled), with the cradle perturbed ±10 mm along both axes. All manipulated parts (including sliders and latches) are coloured independently at random; colours do not stand for unlocking roles.
- The goal variants share one physical scene: L1, L3 and the L2 lever family choose the placement pad, and variant 1 of the L2 mechanism wooden lock and gate keyhole additionally requires pushing the slider or gate back. The step cards select a pre-baked PBR four-panel picture by the current size template or burr design, with large photographic images and English action titles; L3's two pages demonstrate the first three and the last three bars. The demonstrations use a neutral colour scheme and match the real parts by shape; picture cards are distinguished by mechanism family, template and all signed directions (`instructions.expected_keys`: 48 sets for L1, 32 for L2), and the arrows always correspond to this episode's actual direction. The image recipe and source digests are stored in the scene and can be rebuilt after the cache is cleared.
- The train/test split uses different crops of the same photographed wood-grain source, with the same distribution of geometry, mechanism family and layout: both splits contain all mechanism families (checked by `tests/tasks/test_p4.py`), and the test split examines unseen combinations of position, direction, colour and grain within a family, not unseen mechanisms.

## Design notes

- **Rotation, not cranks, for L1**: the lock base is at x = 0.17 m, where a vertical tool reaches above the centre line; rotation about the vertical axis uses only wrist joint 6 (±120 degrees), and a single grasp can turn the required maximum of 90 degrees. Adding a crank on top of the peg and pulling a knob along an arc is not feasible: the lateral force pushes the slender peg over and jams it on the slot edge. Measured reach is in [robot.md](../../../docs/robot.md).
- **The keyhole's wide opening is fixed at x = 0.155 m**: extraction happens at the wide opening, where a vertical tool can reach; the L1 polyline slot and the whole base rotate together over the eight directions, the start point changing with them, and grasps may be tilted. The round head and round cap mean the peg has no yaw requirement. In L1 the peg shaft must move along three narrow-slot segments in turn, change direction at two right-angle turns, and be pulled out at the wide opening; the real collision geometry of the cover plate blocks the direct shortcut to the wide opening. The L2 gate keyhole keeps a straight slot and sequential unlocking.
- **Sliders are drawn out along the rail swing angle**: the L1 rail and bar rotate together by −45, −15, 15 or 45 degrees at random, the opening and scoring axis rotating with them, and the target still goes to the left or right pad. Pulling in a fixed table −x direction would press against the rail side wall; the L2 lever slider keeps the original rail direction and sequential mechanism.
- **The L2 lever turns towards the rail mouth**: the stop is on the +x side of the lever, so the lever leaves the stop when turned towards −x and hits it when turned towards +x; the joint therefore only offers 90 degrees outward; the turned-away lever and knob lie flat above the rail strips, with clearance from the slider neck and from fingers holding the projecting end of the slider.
- **The L2 gate is above the cover plate and not in a slot**: the gate floats 1 mm above the cover plate's top surface and directly blocks the peg shaft protruding above the plate; no transverse slot in the cover plate is needed, and the pushed-open gate does not pass over the wide opening where the peg head is pulled out.
- **The L2 latch is an arc-pulled knob**: the lock body is at x = 0.26 m and would need a tool tilted by 20-50 degrees, while a tilted tool turned 90 degrees about the vertical axis hits the joint limit. So the latch is a lever plus a cylindrical knob: the knob is held and translated along an arc, rotating between the fingers, with the wrist pose unchanged.
- **L3 design generation**: `burr.py` assigns the six bars a random priority, cells in contention go to the bar with priority, and a horizontal bar chosen to be lifted out may also give up the cells below it; only designs meeting these conditions are accepted: every bar is connected; when assembled (with the cradle) only the key bar can move; afterwards every bar can be pulled out in one straight motion in a direction the arms can execute (crossbars towards the robot −x or upward, vertical bars upward, `H1` towards +y or upward, `H2` towards −y or upward); after each removal the remaining bars are still supported by the cradle or other bars with the centre of mass inside the support; and there are at least 4 dependency stages.
- **Vertical bars last**: lifting a vertical bar out of the interlock needs 6 units of travel, which a top grasp cannot keep up with; once only they remain standing, lifting 1 unit frees them.
- **Longitudinal bars offset by 2 units**: the two longitudinal bars touch face to face, and only the end that projects beyond its partner can be gripped across x from above. Side grasps are infeasible: wrist joint 5 has only ±70 degrees, and a horizontal tool reaches only when the arm is almost fully extended.
- **The cradle at x = 0.35 m**: leaves room for the key bar to be pulled about 84 mm towards the robot; too close to the robot and the second half of the pull hits joint limits.
- **Friction and grip of the bars**: the bar friction coefficient is 0.4 (sanded hardwood). With the wood-on-wood value of 0.8 the bar bottom would be dragged when pulled from the upper end, and tip into the cells above. Grip preload 9 N: a long bar gripped at one end turns between the fingers at 4 N.
- **Peak contact force as quality**: yanking and jamming followed by pulling hard both show up as large contact forces between the part and the puzzle.

## Assets and regeneration

| Asset | Generator |
|---|---|
| All wooden parts (lock base, peg, round-head peg, gate, rail base, slider, lever, lock body, slider, latch, key bar, cradle, bars) | built by code when the scene is generated; no mesh asset files |
| `common/wood-pbr/{train,test}/{wood,stain}/`: base colour, OpenGL normal and roughness maps of raw and stained wood; shares the photographic source and manifest with P1 | `scripts/assets/prepare-wood-materials.py` |
| `tasks/b4/felt/`: PBR GLBs of the left and right felt pads, fibre base colour, normal and roughness maps, and the source manifest | `scripts/assets/prepare-b4-felt.py` |
| `tasks/b4/instructions/`: PBR large-picture step cards for each mechanism family, size template and signed direction (each burr design for L3) | `scripts/assets/prepare-b4-instruction-cards.py` (`--missing` only fills keys without a manifest, `--key` rebuilds a single key); the reference illustrations are rendered and then published; at run time only the matching picture is selected |
| `sim_exam/tasks/p4/burr_catalog.json`: the L3 burr-puzzle design catalogue (in the code directory, not in the asset release) | `scripts/assets/generate-burr-catalog.py` (deterministic, about 2 minutes) |

After changing bar sizes, the cradle or the acceptance conditions, regenerate the catalogue. Each design is re-analysed when the catalogue is loaded, and loading fails if one no longer passes.

The grain runs along the long axis of each wooden part, and coplanar components of compound parts share material coordinates; the cradle and lock body use low-contrast raw wood, and coloured parts use stained wood that keeps the fibres. Normals only affect lighting and do not displace the mesh; colour categories, physical geometry, friction and scoring keep the values defined by the task. Train/test use different seamless crops of the source photographs; the source and CC0 licence are recorded in `common/wood-pbr/manifest.json`.

The felt pads use deterministically generated non-woven fibres, with a 4096-pixel texture covering the whole pad and slightly different texture positions for left and right; mean roughness is 0.94. The appearance has 3 mm rounded corners and a 0.6 mm inset softened edge, inside the original 360 x 300 x 4 mm support box. Fibre and pile undulation only affect shading, and do not simulate elasticity or change the support height. All UVs stay within 0-1, so no sampling across the texture boundary is needed.

The step cards are teaching pictures drawn for the corresponding structure template, not records of measured execution. The geometry in the pictures corresponds to the actual template, and the colours remain the neutral demonstration scheme; the scene keeps the full recipe, the source images and manifest digests, and the actual demonstration order of L3, and a content digest determines the cache location. Cards are squared to the top camera's horizontal axis and lie outside the felt pads and the puzzle workspace; the card position does not change with the goal variant, and the left/right placement requirement is still distinguished by the instruction.
