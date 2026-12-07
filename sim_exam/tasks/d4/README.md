# D4 Rotating Buffet

The arm grips a bowl by its rim on a rotating buffet table and carries the bowl, with the dish of the order, to a serving mat; the food must stay in the bowl. At L3, once the first order has been served and has settled, the order card flips to show a new order; after the new order is complete, a pre-placed bowl on the return mat must be carried to the marked empty slot that rotates with the table and released. Abilities tested: dynamic tracking, visual understanding and multi-step long-horizon manipulation.

## Overview

At every level the bowls are taken by gripping the rim through physical contact; L2 adds mixed orders and a faster rotation, and L3 adds an order change triggered by the measured delivery and a dynamic return. The order picture is an observation cue; success is judged by the scorer from measured state.

## Scene and objects

- The turntable is 400 mm in diameter and 25 mm high, centred at x = 0.34 m, with serving positions on a 150 mm radius every 45 degrees; the starting phase is set by the seed. Bowls ride along by friction; the mechanism never rewrites bowl or food poses.
- Eight ceramic bowls, 100 mm outer diameter, 40 mm high, 70 g. The collision body consists of 73 convex pieces cut from the surface of a Tripo bowl, keeping the base, wall and open cavity. The appearance is a smooth white-glazed porcelain bowl turned along the same profile (`tasks/e3/porcelain-bowl/`, `prepare-e3-porcelain-bowl.py`): the Tripo mesh has only 3,900 faces and roughness 1, so it looks angular and not like a bowl; the new appearance lies within 0.6 mm of the collision surface and the collision is unchanged. All bowls, including the L3 return bowl, use the same contact parameters and the same eight rim grasp points.
- The food inventory is defined by `bowl_foods` and shuffled every episode: two each of salmon sushi, tuna sushi, steamed bun and fruit. Visuals and box collision bodies are scaled up 1.5 times; each portion has a mass of 40.5 g. The initial height is computed from the bowl's inner support curve, with the bottom corner 1 mm above the support surface.
- At L1/L2 all eight bowls are on the turntable. At L3, `bowl_7` and `food_7` sit on a return mat at (0.24, 0.65), rotated by 90 degrees and separate from the serving mat. The eighth turntable position is left empty and marked by a collision-free gold ring.
- The L1 serving mat is 180 x 280 x 6 mm, centred at (0.22, 0.37). At L2/L3 it is 280 x 320 x 6 mm, centred at (0.25, 0.37) and (0.28, 0.39) respectively. The three L2 positions leave enough clearance for the gripper to withdraw; the four L3 slots can hold the four bowls of the old and new orders at the same time. Appearance and collision bodies are scaled the same way, and the judging zone is the actual size minus the bowl radius.
- The order card is 280 x 200 mm, by default in front of the right arm at (0.42, -0.37). At L1/L2 it swaps with the serving side to the idle arm; on both sides the yaw stays at -90 degrees, with the top of the printed content toward world +X and the bottom toward the arm base, so it is never upside down after a left-right swap. At L1/L2 it lies flat; at L3 the two-sided card is mounted on a 120 mm stand and a motor flips it over in 1 s after the first order is complete. The measured poses of both sides enter the trajectory, so the working cameras and the offline render both see the new order.
- Both arms use the workbench's real-rig V100 model, with 6 mm rolling friction on the finger pads. The physics uses the `mujoco` tier with 50 solver iterations and 1 ms substeps; the V100 gripper drive comes from `real-rig.json` (see [robot.md](../../../docs/robot.md)).
- Layout and orders are in [task.yaml](task.yaml); the initial-state snapshots for all levels x goal variants x train/test are in [scenes/](scenes/).

## Levels

<!-- generated:levels begin -->
| Level | Name | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|---|
| L1 | 2 rpm · 2 bowls of one dish | 25 mm | 14.9° | 120 s | 96 s | dynamic | 1 ms | 0.5 |
| L2 | 4 rpm · 3-dish order | 25 mm | 14.9° | 160 s | 128 s | dynamic | 1 ms | 0.5 |
| L3 | Changing speed and direction · order change and return | 25 mm | 14.9° | 290 s | 232 s | dynamic | 1 ms | 0.5 |
<!-- generated:levels end -->

L1 turns at 2 rpm and asks for two bowls of the same dish; L2 turns at 4 rpm and asks for one bowl of each of three dishes shown on the card; L3 varies the speed between 2 and 6 rpm in segments of 8-15 s, with 30% of seeds reversing from the third segment on, and adds the order change and the return. The turntable keeps turning with simulation time and does not wait for the policy; each action advances 0.1 s.

## Goals and scoring

<!-- generated:goals begin -->
**L1**: 2 goal variants (seed 0, test split)

- Variant 0 (`order_0`): Serve the 2 bowls that each hold a strawberry: take them from the rotating wooden turntable to the linen serving mat on your right. The order card lying flat on the table on your left shows the same order. The turntable keeps turning; grip each bowl by its rim, lift it off and set it upright on the mat without spilling food from any bowl. Done when both bowls rest upright on the mat with their food inside, released and untouched for 1 s.
- Variant 1 (`order_1`): Serve the 2 bowls that each hold a steamed bun: take them from the rotating wooden turntable to the linen serving mat on your right. The order card lying flat on the table on your left shows the same order. The turntable keeps turning; grip each bowl by its rim, lift it off and set it upright on the mat without spilling food from any bowl. Done when both bowls rest upright on the mat with their food inside, released and untouched for 1 s.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `served_1` | 0.5 | `food_class_on_tray` | — | — |
| `served_2` | 0.5 | `food_class_on_tray` | — | — |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `served_1` | 0.5 | `food_class_on_tray` | — | — |
| `served_2` | 0.5 | `food_class_on_tray` | — | — |

Additional success conditions: `food_class_on_tray`; quality metric: `dining_quality`.

**L2**: 2 goal variants (seed 0, test split)

- Variant 0 (`order_0`): Serve one bowl of each of the 3 dishes pictured on the order card lying flat on the table on your left: take them from the rotating wooden turntable to the linen serving mat on your right. The turntable keeps turning; grip each bowl by its rim, lift it off and set it upright on the mat without spilling food from any bowl. Done when all 3 ordered dishes rest upright on the mat at the same time with their food inside, released and untouched for 1 s.
- Variant 1 (`order_1`): Serve one bowl of each of the 3 dishes pictured on the order card lying flat on the table on your left: take them from the rotating wooden turntable to the linen serving mat on your right. The turntable keeps turning; grip each bowl by its rim, lift it off and set it upright on the mat without spilling food from any bowl. Done when all 3 ordered dishes rest upright on the mat at the same time with their food inside, released and untouched for 1 s.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `served_salmon` | 0.333 | `food_class_on_tray` | — | — |
| `served_tuna` | 0.333 | `food_class_on_tray` | — | — |
| `served_fruit` | 0.333 | `food_class_on_tray` | — | — |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `served_tuna` | 0.333 | `food_class_on_tray` | — | — |
| `served_bun` | 0.333 | `food_class_on_tray` | — | — |
| `served_fruit` | 0.333 | `food_class_on_tray` | — | — |

Additional success conditions: `food_class_on_tray`, `food_class_on_tray`, `food_class_on_tray`; quality metric: `dining_quality`.

**L3**: 2 goal variants (seed 0, test split)

- Variant 0 (`order_0`): Serve the order pictured on the card on the raised stand on your right: move one bowl of each pictured dish from the turntable, whose speed and direction change, onto the large linen serving mat on your left. When those dishes have rested there untouched for 1 s, the card flips over to show a second order; serve it the same way and keep the dishes of both orders on the mat. Also put the bowl waiting on the small mat at your far left, which counts for no order, into the empty turntable place marked by a gold ring and release it so it rides along untouched for 2 s. Keep the food in every bowl.
- Variant 1 (`order_1`): Serve the order pictured on the card on the raised stand on your right: move one bowl of each pictured dish from the turntable, whose speed and direction change, onto the large linen serving mat on your left. When those dishes have rested there untouched for 1 s, the card flips over to show a second order; serve it the same way and keep the dishes of both orders on the mat. Also put the bowl waiting on the small mat at your far left, which counts for no order, into the empty turntable place marked by a gold ring and release it so it rides along untouched for 2 s. Keep the food in every bowl.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `initial_salmon` | 0.15 | `food_class_on_tray` | — | — |
| `initial_fruit` | 0.15 | `food_class_on_tray` | — | — |
| `replacement_tuna` | 0.15 | `food_class_on_tray` | — | — |
| `replacement_bun` | 0.15 | `food_class_on_tray` | — | — |
| `served_to_slot` | 0.4 | `served_to_slot` | — | — |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `initial_tuna` | 0.15 | `food_class_on_tray` | — | — |
| `initial_fruit` | 0.15 | `food_class_on_tray` | — | — |
| `replacement_salmon` | 0.15 | `food_class_on_tray` | — | — |
| `replacement_bun` | 0.15 | `food_class_on_tray` | — | — |
| `served_to_slot` | 0.4 | `served_to_slot` | — | — |

Additional success conditions: `food_class_on_tray`, `food_class_on_tray`, `food_class_on_tray`, `food_class_on_tray`, `served_to_slot`; quality metric: `dining_quality`.
<!-- generated:goals end -->

- Orders are judged by food class and do not restrict the bowl number; `pickup_indices` and the target poses describe one admissible solution, and another bowl of the same class is equally valid. The return bowl does not count toward the serving order.
- `food_inside` judges that the food is still in its own bowl: horizontal distance to the bowl centre under 35 mm and vertical difference under 25 mm. `dish_on_tray` requires the whole bowl to be on the mat, with height difference under 4 mm, tilt within the level's orientation tolerance, `food_inside` holding, the bowl not gripped, and at rest for 1 s without robot contact.
- The L3 order-change mechanism uses the same release and settle predicates: both dishes of the first order must be delivered at the same time to trigger the flip. The current sample still belongs to the initial order window, and the flip starts at the next control step; the new-order window opens only after the flip completes. Both phases must complete, and there is no fixed 20 s deadline.
- The policy reads the order only from the card on the table (the observation has no reference image). The English instruction states only which side the serving mat and the order card are on; L1 additionally names the food (`food_names`) and the count; at L2/L3 the dishes are printed only on the card, and the second L3 order is visible only after the flip. The 1 s settle time and the 2 s ride-along time in the instruction come from the scoring constants `DISH_SETTLE_S` and `RETURN_HOLD_S`.
- `served_to_slot` requires the return bowl to be within the level's position tolerance (25 mm) of the rotating empty slot, within 10 mm in height, upright, with the food still in the bowl, and for 2 s without being gripped or touched by the robot. Following the marker while holding the bowl does not score.
- At success the order bowls must still be on the serving mat at the same time, and at L3 the post-release return condition must also hold; a bowl knocked over later cannot be hidden behind a historical checkpoint.
- `dining_quality` is 1 when all checkpoints are complete and 0 otherwise; elapsed time only adds credit through the gate's `bonus_s`.
- Failure condition `food_spilled`: if `food_inside` fails for any bowl (an order bowl, a bowl at another position or the L3 return bowl), the episode ends immediately with `food_spilled` and SR = 0. The instruction asks not to spill food from any bowl (L3: Keep the food in every bowl), so knocking over a neighbouring bowl and spilling its food fails exactly like upsetting an order bowl.
- Taking the wrong bowl or tilting other bowls while their food stays inside carries no extra penalty; the generic drop penalty counts only objects that fall off the table.

## Randomisation and splits

- At L2 the mat and the order card are additionally perturbed independently on each axis by +/-30 mm, keeping at least 5 mm clearance from the turntable; the mat slots move together, the card orientation stays readable, and at most 256 samples are drawn.
- At L1/L2 the mat and order card are randomly swapped left-right, and the turntable direction reverses with them. The L1 layout additionally requires the order menu to be fully visible to the wrist camera and the paper's interior to be at least 95% visible; L2/L3 use the top camera to read the order, and at L3 the menu is read again after the card flips.
- The seed determines the initial phase of the positions, the arrangement of the eight foods and two different order variants. L1 takes one of four classes, two bowls of it; L2 randomly picks three classes, one bowl each; L3 randomly picks two classes for the first order and the remaining two after the flip, and the food in the return bowl is also random. Orders are generated from the actual inventory, and the return bowl cannot be used to complete the serving.
- At L3 the duration, speed and direction of each speed segment are sampled independently and the full speed table is written into the mechanism configuration, so replays do not resample. Food arrangement, orders and phase use independent random streams.
- The order card is generated from the episode's classes and counts; the recipes of the two sides of the double-sided card are stored separately; the goal's `views` serve only `scene init --references` and review. The second L3 side is shown only after the measured, stable delivery of the first order.
- Train and test use the same food appearance; only the asset-pool label differs.

## Design notes

- **Gap between neighbouring bowls on the mat**: with the earlier staggered L2 slots the rim-to-rim gap was only about 6 mm, so the transport collision check was blocked by an already served bowl when the second bowl was lowered. The solid mat was enlarged and the spacing between the three positions increased to at least 160 mm; the collision check, robot model and success tolerances are unchanged.
- **Grip margin on thin walls**: with the earlier gripper gain, the gripper had to close almost to its end to reach 6 N on the thin bowl wall, leaving no travel to add pressure after slipping. The D4 gripper position gain was raised and responds to low pressure every frame; the preload is still 6 N, the unload force still 9 N, and the protective-stop threshold is unchanged.
- **Common reachable zone for the return mat**: with the return mat at x = 0.50 m, the low-tilt grasps that could be reached could not be lifted in place, and the poses that could lift intersected the bowl. The mat was moved to the outer side of the left arm and the source and destination ends are checked with the same grasp search with opening collision and lift checks.
- **Order change triggered by delivery**: the change is triggered by the measured, stable delivery of the first order, not by cutting the first order off at a fixed moment; the total time limit, random speed changes, reversals, second reading and return are all kept.
- **Only task mechanisms are driven**: the turntable, the empty-slot marker and the order display card may be driven; bowls and food are always dynamic rigid bodies, and grasping, carrying and placing rely on contact alone.
- **Full four-bowl serving area**: the earlier L3 required four bowls for the old and new orders, while the original mat held only three at a time. The L3 solid mat and collision bodies were enlarged, with four non-intersecting target positions; success still requires the whole bowl to be inside the mat and the edge and height tolerances are not relaxed.
- **Breakable weak adhesion**: between bowl and food there is a pair of capped spring forces (10 N/m, damping 0.03 N s/m), which is not gripper attachment. The link breaks permanently when the offset exceeds 18 mm, the bowl tilts past 90 degrees, the tangential force exceeds 0.036 N or the pull along the bowl axis exceeds 0.09 N. The thresholds are still the values set for a 12 g food and were not widened for the scaled-up mass.
- **Rim gripping**: the bowl diameter exceeds the gripper's maximum opening, so one finger is inside and one outside the wall. The grasp point radius is 48 mm, 11 mm below the bowl rim, the approach opening is 18 mm, the target preload is 6 N and the unload threshold is 9 N; the pad rolling friction carries the gravitational moment of the cantilevered bowl.

## Assets and regeneration

- The Tripo appearance of the turntable and the food is imported by `scripts/assets/import-tripo-assets.py`, and the turntable PBR materials are baked by `prepare-e3-prop-materials.py`; the Tripo bowl serves only as the source of the collision bodies and of the porcelain bowl profile. The porcelain bowl appearance is generated in the development tree by `prepare-e3-porcelain-bowl.py` (median profile of the Tripo bowl's outer wall, inner wall, inner floor and base, half-round rim, analytic normals; white glaze linear colour 0.86, roughness 0.08, unglazed foot ring roughness 0.75; a qualitative appearance, not a measured BRDF).
- `scripts/assets/prepare-e3-contact-assets.py` generates the convex pieces and inner-wall support curve in `tasks/e3/bowl-collision.json`, and the linen mat's GLB, collision bodies and provenance record. They must be refitted when the bowl mesh changes; the contact tests check the source GLB digest and the cavity.
- `scripts/assets/generate-e3-menu-photos.py` pre-bakes four classes of PBR photos from the task's real bowl and food appearance, with lighting matching the P1 build pictures; it crops the empty margin by object projection and stores both a full-bowl and a close-up composition. The manifest records the source asset digests and the lights, and marks them as design reference images with no physical execution. `cards.py` composes the large image, the English dish name and the `PICK N` count hint online from the episode's order, and caches images by content hash.
- Assets are modified in the development tree, then a new read-only version is published and `assets.lock.json` updated, see [assets.md](../../../docs/assets.md).
