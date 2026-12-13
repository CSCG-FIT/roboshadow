# M1 Defect Inspection

The arm inspects mugs and small bowls one by one, puts defective ones into the red reject tray and intact ones into the green tray; at L3 the pieces arrive on a conveyor belt and intact pieces must also be picked off into the green tray. Abilities tested: vision, active observation and dynamic (L3).

## Overview

- The two trays are on either side of the table's midline: the red reject tray `reject` is centred at (0.33, 0.32), by the left arm; the green accepted tray `accepted` is centred at (0.33, -0.32), by the right arm. At L1/L2 the pieces stand on the table between the two trays; at L3 they stand on a conveyor belt running along x through the midline (y = 0).
- Defects come in two kinds: geometric defects change the shape (chip `chip`, broken handle `handle_broken`, missing handle `handle_missing`), and appearance defects change only the texture (stain `stain`, crack `crack`). L1 has only geometric defects; L2/L3 have both.
- Scoring looks only at which tray each piece finally ends up in, not at the specific cell or orientation.
- Which piece is defective is part of the scene ground truth (object labels `defective`/`acceptable`, target tray). The policy does not receive it and must judge from the observations.

## Scene and objects

| Object | Description |
|---|---|
| `vessel_0` ... | Vessels, mugs or small bowls: 4 at each of L1-L3; label `item` plus `defective` or `acceptable` |
| `reject_*`, `accepted_*` | Red and green anodised metal trays, 280 x 300 mm outline, 44.5 mm wall height, made of a floor and four side walls, static |
| `belt_0` ... `belt_43` | The 44 kinematic slats of the L3 conveyor belt: 20 mm pitch, 150 mm wide, belt surface 34 mm above the table; end rollers at x = 0.05 m and 0.93 m |
| `conveyor_*` | The wrapped belt surface, steel rollers, side frames and inspection-zone markers of the L3 conveyor; appearance only, no collision |
| `table` (L3) | The table top has a discharge slot at the near end of the belt: x = -0.025 to 0.13 m, y = +/-0.08 m, starting 4 mm from the front edge of the base plate (x = -0.029 m) and reaching under the near-end roller by three slats. The collision body is four boxes around the slot, and the appearance is the same table mesh with the slot cut out (`tasks/d3/conveyor-rubber-v2/table.glb`) |
| `catch_bin` | The steel catch bin under the L3 discharge slot: the same size as the slot, its floor 250 mm below the table top, 4 mm steel plate, static collision body; the region `catch_bin` is marked `drop_exempt` |

- The vessel pool `tasks/d3/vessels-v1/` is procedurally generated glazed ceramic, 76 pieces each for train and test: 6 intact mugs, 6 intact bowls, and 64 defective pieces (mugs with chip, broken handle, missing handle, crack and stain; bowls with chip, crack and stain). Mug bodies are 53-57 mm in diameter, 63-72 mm high and 90 g, with the handle along local +x; bowls are 54-58 mm in diameter, 42-48 mm high and 80 g. The sizes are designed so the gripper (maximum opening 70 mm) can clamp across the body.
- Every defect is measured on the final mesh or texture and regenerated if it falls under its lower bound: chip chord length >= 25 mm, crack length >= 40 mm and width >= 2 mm, stain short side >= 15 mm. The measured values are recorded in the manifest.
- The collision body is 17-18 compact convex hulls: a base; planar wall pieces (mugs in 16 sectors of 22.5 degrees, one whole piece for each finger contact on both sides; bowls in 8 sectors of 45 degrees with upper and lower height bands); plus handle segments. Where there is a chip, the notch in the actual rim is kept, but the convex hulls fill back 12-27% of the chip volume, so the notch in the collision body is smaller than in the appearance.
- Grasp hints are stored on the asset (`vessels.py`): mugs prefer to close along local y, and L1/L2 also provide alternate closing axes at 60 and 120 degrees to local x, so the two fingers avoid the handle on the +x side; L3 keeps local y. Bowls close across the centres of two opposed 45-degree sectors so the fingers do not press on the seam between two hulls, and for bowls with a chip both fingers stay at least 45 degrees from the chip. The grip height is below the rim (mug >= 28 mm, bowl >= 16 mm, and below the chip). The asset's preload is 6 N.
- The inner floor of each tray is 259 x 279 mm and 2 mm above the table; each tray holds 3 x 2 target cells (three columns 75 mm apart along x, two rows 55 mm on either side of the tray centre).
- At L1/L2 there is also an unscored `staging` zone at the midline (0.30, 0).
- The conveyor: the slats are written directly to their new positions at every substep and move toward -x (toward the arms) at the scene's belt speed, wrapping from the near end back to the far end. The pieces are always dynamic rigid bodies and are carried only by friction with the slats. The side frames have yellow markers at x = 0.20 m and 0.40 m, and the inspection zone lies between them.
- A piece that is not taken off rides past the near-end roller (x = 0.05 m), tips off the end of the belt, passes through the discharge slot in the table and lands in the catch bin under the table. Neither arm can reach into the bin: the slot is only 155 x 160 mm, pieces land 180-250 mm below the table top, and an arm reaching down through the slot hits the edge with its links before the TCP is about 100 mm below the table (inverse kinematics and collision checks, about 300 vertical-down solutions per arm, none feasible 150 mm below the table). The slot, table and catch bin are ordinary static collision bodies; nothing moves or deletes fallen pieces; the catch-bin region is exempt from the drop rule, so landing in it does not count as a drop.
- For the two arms and cameras see [robot.md](../../../docs/robot.md); all layout parameters are in [task.yaml](task.yaml); the expanded initial scenes are in [scenes/](scenes/).

## Levels

<!-- generated:levels begin -->
| Level | Name | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|---|
| L1 | Sort geometric defects | 15 mm | 11.5° | 560 s | see below | static | 1 ms | 0.5 |
| L2 | Appearance defects on any side | 15 mm | 11.5° | 620 s | see below | static | 1 ms | 0.5 |
| L3 | Inspect on a moving conveyor | 15 mm | 11.5° | 90 s | see below | dynamic | 1 ms | 0.5 |

L1 has one goal, set by the scene itself; there are no variants.
L2 has one goal, set by the scene itself; there are no variants.
L3 has one goal, set by the scene itself; there are no variants.
The standard time follows the task's own rule and need not be 80 % of the time limit; see [evaluation.md](../../../docs/evaluation.md#scoring).
<!-- generated:levels end -->

Difficulty ladder:

| Level | Pieces | Defective | Defect classes | Scene |
|---|---|---|---|---|
| L1 | 4 | 1-2 | geometric | static, standing at (0.27 / 0.36, +/-0.10) |
| L2 | 4 | 1-3, at least 1 with an appearance defect | geometric + appearance | static, standing at (0.27 / 0.36, +/-0.10) |
| L3 | 4 | 0-4 | geometric + appearance | dynamic: standing on the belt, one every 180 mm starting at x = 0.33 m, belt speed 0.6-0.9 cm/s |

- The same pool of pieces is used at all levels and defects are equally conspicuous at every level: a higher level adds observation demands and motion, not more hidden defects. Appearance defects are drawn on the outer wall (a crack runs over the rim onto the inner wall) at a random bearing and may face away from the top camera, so the piece must be picked up and turned, or the wrist camera moved, to see them.
- At L3 the first piece is already in the inspection zone at the start and the rest enter from the far end one by one, about one every 20-30 s.
- Time limits: 560 s at L1 and 620 s at L2. At L3 the arrival time of the last piece at the near end of the inspection zone (x = 0.20 m) is estimated from the belt speed, and a final placement budget of 90 s is added (164.4-201.7 s); the result is written to the scene's `limits.timeout_s`. The deadline is fixed from the start of the episode, so taking a piece off early or dropping it does not extend the episode indefinitely.
- The position and orientation tolerances in the table do not take part in M1's scoring: the checkpoints only look at whether each whole piece lies in the correct tray.

## Goals and scoring

<!-- generated:goals begin -->
**L1**: 1 goal variant (seed 0, test split)

- Variant 0 (`inspection`): The table holds 4 ceramic pieces (mugs or small bowls) between two trays. Inspect each piece and sort it: defective pieces go into the red tray on your left, intact pieces into the green tray on your right. A piece is defective if it has a chipped rim, a broken-off mug handle or a missing mug handle (only stubs left); speckled or two-tone glaze is normal. Place every piece entirely inside its tray (any orientation), release it and let it rest still for 1 s.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `inspect_0` | 0.25 | `sorted_item` | — | — |
| `inspect_1` | 0.25 | `sorted_item` | — | — |
| `inspect_2` | 0.25 | `sorted_item` | — | — |
| `inspect_3` | 0.25 | `sorted_item` | — | — |

Additional success conditions: `inspection_complete`; quality metric: `defect_f1`.

**L2**: 1 goal variant (seed 0, test split)

- Variant 0 (`inspection`): The table holds 4 ceramic pieces (mugs or small bowls) between two trays. Inspect each piece and sort it: defective pieces go into the red tray on your left, intact pieces into the green tray on your right. A piece is defective if it has a chipped rim, a broken-off mug handle, a missing mug handle (only stubs left), a brown stain or a dark crack running down from the rim; speckled or two-tone glaze is normal. Stains and cracks can be on any side, including the side facing away from the cameras, so look at every side of each piece before sorting it. Place every piece entirely inside its tray (any orientation), release it and let it rest still for 1 s.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `inspect_0` | 0.25 | `sorted_item` | — | — |
| `inspect_1` | 0.25 | `sorted_item` | — | — |
| `inspect_2` | 0.25 | `sorted_item` | — | — |
| `inspect_3` | 0.25 | `sorted_item` | — | — |

Additional success conditions: `inspection_complete`; quality metric: `defect_f1`.

**L3**: 1 goal variant (seed 0, test split)

- Variant 0 (`inspection`): A conveyor belt along the middle of the table carries 4 ceramic pieces (mugs or small bowls) toward you at about 7.4 mm/s. Pick every piece off the belt, intact ones too, preferably before it passes the yellow mark nearest you; a piece that reaches the end of the belt drops through a slot in the table and is lost. Sort every piece: defective pieces go into the red tray on your left, intact pieces into the green tray on your right. A piece is defective if it has a chipped rim, a broken-off mug handle, a missing mug handle (only stubs left), a brown stain or a dark crack running down from the rim, possibly on the side facing away from the cameras; speckled or two-tone glaze is normal. Each piece must end entirely inside its tray, released and still for 1 s.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `inspect_0` | 0.25 | `sorted_item` | — | — |
| `inspect_1` | 0.25 | `sorted_item` | — | — |
| `inspect_2` | 0.25 | `sorted_item` | — | — |
| `inspect_3` | 0.25 | `sorted_item` | — | — |

Additional success conditions: `inspection_complete`; quality metric: `defect_f1`.
<!-- generated:goals end -->

- Each piece has one checkpoint, all with the same weight (1 / number of pieces). L1-L3 use the same `sorted_item` predicate: the piece, by the asset's bounding box, lies entirely within the inner region of the target tray (with 1 mm margin), and for 1 s moves less than 2 mm / 2 degrees with no robot contact. An intact piece must go into the green tray; riding past the inspection zone, landing in the catch bin or dropping does not score. A piece that lands in the catch bin cannot be retrieved, so its checkpoint can never be reached and the episode cannot succeed; the scoring rule itself is unchanged.
- Success additional condition `inspection_complete`: at one moment all pieces are in the correct trays and stable.
- Quality metric `defect_f1`: the pieces in the red tray are taken as "judged defective" and compared with the true set of defective pieces to compute T2; for scenes without defective pieces (only possible at L3) it is 1 - (wrongly rejected pieces) / (total pieces).
- Additional measurements that are reported but not scored: at L2/L3 whether each piece was picked up (held and raised more than 15 mm), whether it was flipped for inspection (after pickup the axis deviates at least 60 degrees from vertical), and the flip inspection rate `flip_inspection_rate`; at L3 also the pieces that crossed the near end of the inspection zone while still in contact with the belt and not gripped, with their times (`missed`) and total count (`missed_count`), and the pieces that first entered the catch-bin region, with their times (`discharged`) and total count (`discharged_count`). These records cannot replace the in-tray judgement.
- Target poses: each piece gets a cell in the target tray in index order (the row nearest the midline first; within a row middle first, then near, then far), with its initial orientation kept so that a half turn is not forced mid-carry by wrist limits. Cells and orientations serve only the review target view and are not scored; the policy observation contains no reference image (an image drawing the pieces in their target cells would reveal which piece is defective).
- Each level has a single goal (`goal_mode: scene_objective`): the pieces' own defects determine the sorting result. The English instruction states the colour and side of the two trays (`layout.tray_colors`, `trays_xy_m`), the defect classes allowed at the level and how they look (`layout.defect_names`; L1 lists only geometric defects), that speckled glaze and different inner and outer colours are not defects, and the rest time (`geometry.STILL_S`); L3 also gives the scene's belt speed. `requires_active_view` on an appearance defect does not take part in scoring.

## Randomisation and splits

- Independent random streams decide the piece samples, arrangement, orientation and the L3 belt speed. Four pieces are drawn each time without replacement; the number of defective pieces ranges over 1-2 at L1, 1-3 at L2 and 0-4 at L3, with at least one appearance defect at L2.
- Each split has 76 pieces: 12 intact ones, and 8 independent samples for each of the eight piece-defect combinations. Pre-generation randomises defect bearings, crack paths, stain heights and shapes while keeping the existing defect lower bounds and grasp clearances; at run time the published samples are selected.
- L1/L2 accept only arrangements that contain both "intact piece on the left -> green tray on the right" and "defective piece on the right -> red tray on the left". The sample and the number of defective pieces do not change when the arrangement is redrawn; each sampling stage draws at most 256 times and raises an error when exhausted.
- Train and test are generated by independent random streams, and the file digests are disjoint. The belt speed is 0.006-0.009 m/s; model sizes, protective stop and the stable in-tray criterion are unchanged.

## Design notes

- **Trays on both sides**: the trays sit at y = +/-0.32 m. A band near the midline (x 0.22-0.38 m) is reachable for placing into either tray with the same grasp, whereas pieces destined for the opposite tray often are not, so the layout requires cross-side sorting; the tray position also leaves room for the fingers above a source position at |y| = 0.10 m.
- **Left-right arrangements**: independent random arrangement would allow seed 0 to put all defective pieces on the left and all intact ones on the right, so the picture could not show cross-side sorting. Static levels therefore exclude arrangements lacking either cross-side direction, and both-direction coverage is checked over several seeds and both splits. This removes a position shortcut; the defect ground truth is still not given to the policy.
- **Collision pipeline**: the native rigid box-convex contact makes untouched pieces jump 7-170 mm up and down at some table positions (for example x = 0.36 m) and settle once moved 2 cm; with the generic collision pipeline (`rigid_native_contacts: false`) they all rest still.
- **Conveyor and grasping use the rigid-body solver throughout**: updating only the slat body poses made the solver rebuild poses from the stale free-joint coordinates, so the belt did not move; both the slat body poses and velocities and the free-joint coordinates and velocities are now updated. Mugs and bowls remain freely dynamic and are carried by contact friction only; grasping uses the same contact physics as L1/L2.
- **Procedural vessels**: sizes can be designed for the gripper and defects can be measured with guaranteed lower bounds; there is no third-party geometry or texture.
- **Grip parameters come from measurement**: glaze-to-rubber-pad friction is 1.0 (a 6 N grip slips at 0.8); torsional friction is 0.01 m (at 0.003 m a piece rotates about 40 degrees between the fingers and is crooked when set down). The asset default of 6 N comes from comparing 5 N (slipping) with 8-9 N (triggering protective stop). Mugs and bowls both use the asset's 6 N preload, with the 50 N protective-stop criterion. Mug chips lie within 135-225 degrees from the handle, and the grasp is on the full wall below the chip.
- **Handle clearances**: at L3 the front piece blocked the steadier 65-degree mug-body grasp at 140 mm spacing, and arrival gaps of 7-12 s were shorter than a full approach, pressure close and delivery. The L3 layout therefore uses four pieces at 180 mm spacing and belt speeds of 0.4-0.6 cm/s originally, later 0.6-0.9 cm/s with 20-30 s gaps; the time limit is computed from the arrival of the last piece plus the 90 s placement budget and shrinks with belt speed. Continuous motion, mugs and bowls and defect types are kept, and every piece must be sorted by the arms.
- **L2's increment is side-defect observation**: a six-piece layout made crowding that is unrelated to appearance observation; L2 uses the same four-piece layout as L1 and still requires at least one appearance defect; classification, whole-piece in-tray, stable placement and protective-stop judgements are unchanged.
- **Belt texture moves entirely**: rigid slats cannot go around an 11 mm roller and teleport from the near end back to the far end; the asset covers that jump with one slat-long static belt piece (herringbone) at each end, and with 80 mm slats those two 80 mm stretches of texture stood still while the belt ran. The slat pitch is now 20 mm (44 slats, two herringbone phases alternating, seamless), the static belt piece shrinks to 20 mm above the rollers, and the whole straight belt surface moves with the slats (`conveyor-rubber-v2`).
- **Pieces that fall off the belt end are lost**: the near end of the belt is between the two arm bases, and a piece that falls 34 mm would stand on the table and could be picked up later. The rear edge of the table is occupied by the base plate and the camera pillar, so a piece cannot fall below the table at this end, and a lidded bin above the belt end is not an option either: the arms reach pieces on the belt almost horizontally from the robot side, with gripper and forearm only 44-110 mm above the table over the near end, while a lid would need to clear a standing piece (106 mm). So only the L3 table has a discharge slot directly below the belt end with a catch bin hung under it: nothing is added above the table, and pieces fall by gravity from the belt end to under the table. The checkpoint criterion is unchanged: a piece in the bin is not in a tray and never scored; the difference is that it can no longer be fished back.

## Assets and regeneration

| Asset | Generator |
|---|---|
| `tasks/d3/vessels-v1/`: vessel appearance GLB, convex-hull collision, measured defect values and manifest | `scripts/assets/generate-d3-vessels.py` |
| `tasks/d3/tray-anodized-v1/`: appearance and contact shell of the red and green trays | `scripts/assets/prepare-d3-trays.py` |
| `tasks/d3/conveyor-rubber-v2/`: herringbone rubber belt slat appearance, static appearance parts and slotted table | `scripts/assets/prepare-d3-conveyor.py` |

- All three are modelled in-house: the vessels are bodies of revolution or sweeps with baked PBR textures; the trays reuse the rounded outline of the S4 steel tray, with appearance and contact shell sharing one outline; the conveyor is modelled from a reference picture.
- The conveyor's slat layout (start, pitch, count, belt surface height, inspection zone) lives in the generator and is stored in the manifest; `appearance.py` reads it from the manifest and checks that the belt surface height matches the table.
- After changing the vessels, trays or conveyor, regenerate and publish a new asset version ([assets.md](../../../docs/assets.md)).
