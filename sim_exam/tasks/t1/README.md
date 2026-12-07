# T1 Table Sweeping

One arm holds a dustpan flat against the table while the other takes a short-handled hand broom from a wooden rack and sweeps two piles of scattered snack debris into the dustpan. At L2 the dustpan must then be carried level and tipped into a paper basket; at L3 the lid of a waste bin must first be opened, and closed again after emptying. Abilities tested: bimanual coordination (bimanual), multi-step long horizon (long_horizon) and articulated-object manipulation (articulation, the L3 bin lid).

## Overview

- The table holds 35 rigid debris pieces in two piles: one pile of coffee beans, and one mixed pile of peanuts, potato chips and coffee beans. The instruction says which pile to sweep first. The two scatters nearly overlap, and the coffee beans in the mixed pile look identical to those in the coffee-bean pile, so a policy cannot tell which bean belongs to which pile. At L1 the checkpoints of the second pile have no `strict_order`, and at L2/L3 the checkpoints do not distinguish piles, so the sweep order has little effect on the score.
- The dustpan opens toward +Y facing the debris, with its handle toward the right arm; the broom stands upright in a wooden rack clip outside the left arm. Both tools are held by gripper friction alone, and the debris can only be moved by the broom head.
- This is a sustained-contact, non-grasping task: the broom head must push along the table, and the dustpan lip must lie flat on the table, otherwise debris is pushed under the dustpan. Picking debris up directly with a gripper does not count and is recorded as a retry.
- At L2 the paper basket opening is narrower than the dustpan mouth; at L3 the waste bin has a freely rotating hinged lid. Both require lifting the loaded dustpan level over the rim before pouring.

## Scene and objects

| Object | Description |
|---|---|
| `pan` | Dustpan, 80 g: 180 mm mouth width (168 mm inner width), the front 25 mm of the floor thinned to a 0.6 mm lip; the handle is bent into an 80 degree upright handle (16.9 mm wide, 8.7 mm thick, widening to 22.5 mm at the root by the back wall), its top 126 mm above the table; the upright handle's collision body is the per-segment convex hull of the bent visual handle. Located at `layout.pan_xy_m`, mouth toward +Y |
| `broom` | Hand brush, 80 g: 140 mm tall overall, 140 mm head width; the bristles are one 137 x 37 x 30 mm rigid block reaching the table; the handle top carries a 28 x 18 x 45 mm flat rubber grip |
| `rack` | Procedural wooden rack, static: a 70 mm tall C-clamp opening toward -Y, outside the left arm base and behind the scatter area |
| `debris_00` ... `debris_34` | Convex-hull rigid debris, friction coefficient 0.5. Pile 0 is 20 coffee beans (about 11 x 8 x 4 mm, 0.18 g, 8 models in rotation); pile 1 is 3 potato chips (45 mm, 1.5 g), 4 shelled peanuts (34 mm, 1.2 g) and 8 coffee beans. The tags `pile_0` and `pile_1` give the pile |
| `bin` (L2) | Mesh paper basket, static: 150 mm opening, 172 mm tall, behind the dustpan on the right-arm side |
| `bin`, `lid` (L3) | Waste bin with lid: static body with rim height 196 mm and an inner opening of about 146 x 206 mm; `lid` rotates freely about a horizontal hinge on the rear edge (0-105 degrees, damping 0.02); a crossbar handle on the front edge is about 200 mm above the table |

- Everything is rigid: the `mujoco` physics tier, with the MuJoCo solver set to `newton`, 100 iterations and a 1 ms substep. L1-L3 enable `mujoco_block_solve`, which factorises the current Hessian by independent contact blocks; if any block exceeds 32 degrees of freedom, that simulation world falls back to the full factorisation. Blocking changes the order of floating-point operations and may change grasp slip; performance must be compared on the same full action trajectory, and task performance is still judged by multi-seed success rates that include failures. Both arms use the default Piper collision model (see [robot.md](../../../docs/robot.md)).
- The basket's collision body is 32 slanted 3 mm wall plates centred on the visual wall, with a 10 mm guard ring on the outer bottom and a stiffer contact (`mujoco_solref` 0.002), so beans cannot squeeze out through the thin wall.
- The task mechanism `Sweep` (`mechanisms.py`) samples every 0.1 s: the two-hand tool-holding state, the lip clearance while sweeping, debris touched or gripped by the fingers, and at L3 the lid opening angle. Predicates read these measurements; the mechanism never rewrites object poses.
- All layout parameters are in [task.yaml](task.yaml); the expanded initial scenes are in [scenes/](scenes/).

## Levels

<!-- generated:levels begin -->
| Level | Name | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|---|
| L1 | Sweep two piles into the dustpan | 3 mm | 8.6° | 450 s | 360 s | static | 1 ms | 0.5 |
| L2 | Lift the pan and pour into a narrow basket | 3 mm | 8.6° | 640 s | 512 s | static | 1 ms | 0.5 |
| L3 | Open the lid and pour into a lidded bin | 3 mm | 8.6° | 890 s | 712 s | static | 1 ms | 0.5 |
<!-- generated:levels end -->

Difficulty ladder: at L1/L2 the two debris piles are scattered inside a 28 x 26 cm candidate region, leaving a safety corridor around the current dustpan mouth and rack positions (about 20-26 cm in Y in practice); the dustpan, the rack and the two pile centres are randomised independently, so the debris must be gathered before it can be swept into the dustpan. L2 uses local standard deviations of 70/90 mm, with the same wide candidate region as L1, and after sweeping the debris must be poured into a paper basket narrower than the dustpan mouth. L3 uses the same 70/90 mm local standard deviations over about 26 x 21 cm, and the bin lid must be opened first and closed again after emptying. The position and orientation tolerances in the table are not used in T1 scoring; the geometric and stability thresholds are defined by the predicates in `__init__.py`, which also hold the full-credit ratio `COLLECT_RATIO` (80%) and the tier step `RATIO_STEP` (5%), shared by all three levels.

## Goals and scoring

<!-- generated:goals begin -->
**L1**: 2 goal variants (seed 0, test split)

- Variant 0 (`order-0`): Sweep the snack debris scattered on the table (coffee beans, peanuts in shell and potato chips) into the grey dustpan. Hold the dustpan by its upright handle, which points toward your right arm, with one gripper, and take the short hand broom from the wooden rack beyond your left arm with the other. Sweep the coffee bean pile first, then the peanut, potato chip and coffee bean pile, moving debris only with the broom: a piece gripped by a gripper never counts. Keep the dustpan's front lip within 3 mm of the table whenever the broom pushes debris, and finish holding both tools with at least 80% of each pile at rest inside the dustpan.
- Variant 1 (`order-1`): Sweep the snack debris scattered on the table (coffee beans, peanuts in shell and potato chips) into the grey dustpan. Hold the dustpan by its upright handle, which points toward your right arm, with one gripper, and take the short hand broom from the wooden rack beyond your left arm with the other. Sweep the peanut, potato chip and coffee bean pile first, then the coffee bean pile, moving debris only with the broom: a piece gripped by a gripper never counts. Keep the dustpan's front lip within 3 mm of the table whenever the broom pushes debris, and finish holding both tools with at least 80% of each pile at rest inside the dustpan.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `pile_0_collected_05` | 0.022 | `sweep_collected` | — | — |
| `pile_0_collected_10` | 0.022 | `sweep_collected` | — | — |
| `pile_0_collected_15` | 0.022 | `sweep_collected` | — | — |
| `pile_0_collected_20` | 0.022 | `sweep_collected` | — | — |
| `pile_0_collected_25` | 0.022 | `sweep_collected` | — | — |
| `pile_0_collected_30` | 0.022 | `sweep_collected` | — | — |
| `pile_0_collected_35` | 0.022 | `sweep_collected` | — | — |
| `pile_0_collected_40` | 0.022 | `sweep_collected` | — | — |
| `pile_0_collected_45` | 0.022 | `sweep_collected` | — | — |
| `pile_0_collected_50` | 0.022 | `sweep_collected` | — | — |
| `pile_0_collected_55` | 0.022 | `sweep_collected` | — | — |
| `pile_0_collected_60` | 0.022 | `sweep_collected` | — | — |
| `pile_0_collected_65` | 0.022 | `sweep_collected` | — | — |
| `pile_0_collected_70` | 0.022 | `sweep_collected` | — | — |
| `pile_0_collected_75` | 0.022 | `sweep_collected` | — | — |
| `pile_0_collected` | 0.022 | `sweep_collected` | — | — |
| `pile_1_collected_05` | 0.022 | `sweep_collected` | `pile_0_collected_05` | — |
| `pile_1_collected_10` | 0.022 | `sweep_collected` | `pile_0_collected_10` | — |
| `pile_1_collected_15` | 0.022 | `sweep_collected` | `pile_0_collected_15` | — |
| `pile_1_collected_20` | 0.022 | `sweep_collected` | `pile_0_collected_20` | — |
| `pile_1_collected_25` | 0.022 | `sweep_collected` | `pile_0_collected_25` | — |
| `pile_1_collected_30` | 0.022 | `sweep_collected` | `pile_0_collected_30` | — |
| `pile_1_collected_35` | 0.022 | `sweep_collected` | `pile_0_collected_35` | — |
| `pile_1_collected_40` | 0.022 | `sweep_collected` | `pile_0_collected_40` | — |
| `pile_1_collected_45` | 0.022 | `sweep_collected` | `pile_0_collected_45` | — |
| `pile_1_collected_50` | 0.022 | `sweep_collected` | `pile_0_collected_50` | — |
| `pile_1_collected_55` | 0.022 | `sweep_collected` | `pile_0_collected_55` | — |
| `pile_1_collected_60` | 0.022 | `sweep_collected` | `pile_0_collected_60` | — |
| `pile_1_collected_65` | 0.022 | `sweep_collected` | `pile_0_collected_65` | — |
| `pile_1_collected_70` | 0.022 | `sweep_collected` | `pile_0_collected_70` | — |
| `pile_1_collected_75` | 0.022 | `sweep_collected` | `pile_0_collected_75` | — |
| `pile_1_collected` | 0.022 | `sweep_collected` | `pile_0_collected` | — |
| `pan_level_05` | 0.019 | `sweep_level` | `pile_1_collected_05` | — |
| `pan_level_10` | 0.019 | `sweep_level` | `pile_1_collected_10` | — |
| `pan_level_15` | 0.019 | `sweep_level` | `pile_1_collected_15` | — |
| `pan_level_20` | 0.019 | `sweep_level` | `pile_1_collected_20` | — |
| `pan_level_25` | 0.019 | `sweep_level` | `pile_1_collected_25` | — |
| `pan_level_30` | 0.019 | `sweep_level` | `pile_1_collected_30` | — |
| `pan_level_35` | 0.019 | `sweep_level` | `pile_1_collected_35` | — |
| `pan_level_40` | 0.019 | `sweep_level` | `pile_1_collected_40` | — |
| `pan_level_45` | 0.019 | `sweep_level` | `pile_1_collected_45` | — |
| `pan_level_50` | 0.019 | `sweep_level` | `pile_1_collected_50` | — |
| `pan_level_55` | 0.019 | `sweep_level` | `pile_1_collected_55` | — |
| `pan_level_60` | 0.019 | `sweep_level` | `pile_1_collected_60` | — |
| `pan_level_65` | 0.019 | `sweep_level` | `pile_1_collected_65` | — |
| `pan_level_70` | 0.019 | `sweep_level` | `pile_1_collected_70` | — |
| `pan_level_75` | 0.019 | `sweep_level` | `pile_1_collected_75` | — |
| `pan_level` | 0.019 | `sweep_level` | `pile_1_collected` | — |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `pile_1_collected_05` | 0.022 | `sweep_collected` | — | — |
| `pile_1_collected_10` | 0.022 | `sweep_collected` | — | — |
| `pile_1_collected_15` | 0.022 | `sweep_collected` | — | — |
| `pile_1_collected_20` | 0.022 | `sweep_collected` | — | — |
| `pile_1_collected_25` | 0.022 | `sweep_collected` | — | — |
| `pile_1_collected_30` | 0.022 | `sweep_collected` | — | — |
| `pile_1_collected_35` | 0.022 | `sweep_collected` | — | — |
| `pile_1_collected_40` | 0.022 | `sweep_collected` | — | — |
| `pile_1_collected_45` | 0.022 | `sweep_collected` | — | — |
| `pile_1_collected_50` | 0.022 | `sweep_collected` | — | — |
| `pile_1_collected_55` | 0.022 | `sweep_collected` | — | — |
| `pile_1_collected_60` | 0.022 | `sweep_collected` | — | — |
| `pile_1_collected_65` | 0.022 | `sweep_collected` | — | — |
| `pile_1_collected_70` | 0.022 | `sweep_collected` | — | — |
| `pile_1_collected_75` | 0.022 | `sweep_collected` | — | — |
| `pile_1_collected` | 0.022 | `sweep_collected` | — | — |
| `pile_0_collected_05` | 0.022 | `sweep_collected` | `pile_1_collected_05` | — |
| `pile_0_collected_10` | 0.022 | `sweep_collected` | `pile_1_collected_10` | — |
| `pile_0_collected_15` | 0.022 | `sweep_collected` | `pile_1_collected_15` | — |
| `pile_0_collected_20` | 0.022 | `sweep_collected` | `pile_1_collected_20` | — |
| `pile_0_collected_25` | 0.022 | `sweep_collected` | `pile_1_collected_25` | — |
| `pile_0_collected_30` | 0.022 | `sweep_collected` | `pile_1_collected_30` | — |
| `pile_0_collected_35` | 0.022 | `sweep_collected` | `pile_1_collected_35` | — |
| `pile_0_collected_40` | 0.022 | `sweep_collected` | `pile_1_collected_40` | — |
| `pile_0_collected_45` | 0.022 | `sweep_collected` | `pile_1_collected_45` | — |
| `pile_0_collected_50` | 0.022 | `sweep_collected` | `pile_1_collected_50` | — |
| `pile_0_collected_55` | 0.022 | `sweep_collected` | `pile_1_collected_55` | — |
| `pile_0_collected_60` | 0.022 | `sweep_collected` | `pile_1_collected_60` | — |
| `pile_0_collected_65` | 0.022 | `sweep_collected` | `pile_1_collected_65` | — |
| `pile_0_collected_70` | 0.022 | `sweep_collected` | `pile_1_collected_70` | — |
| `pile_0_collected_75` | 0.022 | `sweep_collected` | `pile_1_collected_75` | — |
| `pile_0_collected` | 0.022 | `sweep_collected` | `pile_1_collected` | — |
| `pan_level_05` | 0.019 | `sweep_level` | `pile_0_collected_05` | — |
| `pan_level_10` | 0.019 | `sweep_level` | `pile_0_collected_10` | — |
| `pan_level_15` | 0.019 | `sweep_level` | `pile_0_collected_15` | — |
| `pan_level_20` | 0.019 | `sweep_level` | `pile_0_collected_20` | — |
| `pan_level_25` | 0.019 | `sweep_level` | `pile_0_collected_25` | — |
| `pan_level_30` | 0.019 | `sweep_level` | `pile_0_collected_30` | — |
| `pan_level_35` | 0.019 | `sweep_level` | `pile_0_collected_35` | — |
| `pan_level_40` | 0.019 | `sweep_level` | `pile_0_collected_40` | — |
| `pan_level_45` | 0.019 | `sweep_level` | `pile_0_collected_45` | — |
| `pan_level_50` | 0.019 | `sweep_level` | `pile_0_collected_50` | — |
| `pan_level_55` | 0.019 | `sweep_level` | `pile_0_collected_55` | — |
| `pan_level_60` | 0.019 | `sweep_level` | `pile_0_collected_60` | — |
| `pan_level_65` | 0.019 | `sweep_level` | `pile_0_collected_65` | — |
| `pan_level_70` | 0.019 | `sweep_level` | `pile_0_collected_70` | — |
| `pan_level_75` | 0.019 | `sweep_level` | `pile_0_collected_75` | — |
| `pan_level` | 0.019 | `sweep_level` | `pile_0_collected` | — |

Additional success conditions: `sweep_collected`, `sweep_collected`, `sweep_level`; quality metric: `sweep_quality`.

**L2**: 2 goal variants (seed 0, test split)

- Variant 0 (`order-0`): Sweep the scattered coffee beans, peanuts and potato chips into the grey dustpan with the short hand broom from the wooden rack beyond your left arm, holding the dustpan by its upright handle (it points toward your right arm) with the other gripper, lip on the table; sweep the coffee bean pile before the peanut, potato chip and coffee bean pile. Move debris only with the broom; gripped pieces never count. Then lift the dustpan, tilted less than 11.5 degrees, until its bottom is more than 18 cm above the table with at least 80% of the debris still inside, and tip it into the waste basket on your right, past the dustpan, so that at least 80% of all debris comes to rest inside.
- Variant 1 (`order-1`): Sweep the scattered coffee beans, peanuts and potato chips into the grey dustpan with the short hand broom from the wooden rack beyond your left arm, holding the dustpan by its upright handle (it points toward your right arm) with the other gripper, lip on the table; sweep the peanut, potato chip and coffee bean pile before the coffee bean pile. Move debris only with the broom; gripped pieces never count. Then lift the dustpan, tilted less than 11.5 degrees, until its bottom is more than 18 cm above the table with at least 80% of the debris still inside, and tip it into the waste basket on your right, past the dustpan, so that at least 80% of all debris comes to rest inside.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `collected_05` | 0.019 | `sweep_collected` | — | — |
| `collected_10` | 0.019 | `sweep_collected` | — | — |
| `collected_15` | 0.019 | `sweep_collected` | — | — |
| `collected_20` | 0.019 | `sweep_collected` | — | — |
| `collected_25` | 0.019 | `sweep_collected` | — | — |
| `collected_30` | 0.019 | `sweep_collected` | — | — |
| `collected_35` | 0.019 | `sweep_collected` | — | — |
| `collected_40` | 0.019 | `sweep_collected` | — | — |
| `collected_45` | 0.019 | `sweep_collected` | — | — |
| `collected_50` | 0.019 | `sweep_collected` | — | — |
| `collected_55` | 0.019 | `sweep_collected` | — | — |
| `collected_60` | 0.019 | `sweep_collected` | — | — |
| `collected_65` | 0.019 | `sweep_collected` | — | — |
| `collected_70` | 0.019 | `sweep_collected` | — | — |
| `collected_75` | 0.019 | `sweep_collected` | — | — |
| `collected` | 0.019 | `sweep_collected` | — | — |
| `lifted_level_05` | 0.013 | `sweep_lifted` | `collected_05` | — |
| `lifted_level_10` | 0.013 | `sweep_lifted` | `collected_10` | — |
| `lifted_level_15` | 0.013 | `sweep_lifted` | `collected_15` | — |
| `lifted_level_20` | 0.013 | `sweep_lifted` | `collected_20` | — |
| `lifted_level_25` | 0.013 | `sweep_lifted` | `collected_25` | — |
| `lifted_level_30` | 0.013 | `sweep_lifted` | `collected_30` | — |
| `lifted_level_35` | 0.013 | `sweep_lifted` | `collected_35` | — |
| `lifted_level_40` | 0.013 | `sweep_lifted` | `collected_40` | — |
| `lifted_level_45` | 0.013 | `sweep_lifted` | `collected_45` | — |
| `lifted_level_50` | 0.013 | `sweep_lifted` | `collected_50` | — |
| `lifted_level_55` | 0.013 | `sweep_lifted` | `collected_55` | — |
| `lifted_level_60` | 0.013 | `sweep_lifted` | `collected_60` | — |
| `lifted_level_65` | 0.013 | `sweep_lifted` | `collected_65` | — |
| `lifted_level_70` | 0.013 | `sweep_lifted` | `collected_70` | — |
| `lifted_level_75` | 0.013 | `sweep_lifted` | `collected_75` | — |
| `lifted_level` | 0.013 | `sweep_lifted` | `collected` | — |
| `in_bin_05` | 0.031 | `sweep_in_bin` | `lifted_level_05` | — |
| `in_bin_10` | 0.031 | `sweep_in_bin` | `lifted_level_05` | — |
| `in_bin_15` | 0.031 | `sweep_in_bin` | `lifted_level_05` | — |
| `in_bin_20` | 0.031 | `sweep_in_bin` | `lifted_level_05` | — |
| `in_bin_25` | 0.031 | `sweep_in_bin` | `lifted_level_05` | — |
| `in_bin_30` | 0.031 | `sweep_in_bin` | `lifted_level_05` | — |
| `in_bin_35` | 0.031 | `sweep_in_bin` | `lifted_level_05` | — |
| `in_bin_40` | 0.031 | `sweep_in_bin` | `lifted_level_05` | — |
| `in_bin_45` | 0.031 | `sweep_in_bin` | `lifted_level_05` | — |
| `in_bin_50` | 0.031 | `sweep_in_bin` | `lifted_level_05` | — |
| `in_bin_55` | 0.031 | `sweep_in_bin` | `lifted_level_05` | — |
| `in_bin_60` | 0.031 | `sweep_in_bin` | `lifted_level_05` | — |
| `in_bin_65` | 0.031 | `sweep_in_bin` | `lifted_level_05` | — |
| `in_bin_70` | 0.031 | `sweep_in_bin` | `lifted_level_05` | — |
| `in_bin_75` | 0.031 | `sweep_in_bin` | `lifted_level_05` | — |
| `in_bin` | 0.031 | `sweep_in_bin` | `lifted_level_05` | — |

Additional success conditions: `sweep_in_bin`; quality metric: `sweep_quality`; all variants share these checkpoints.

**L3**: 2 goal variants (seed 0, test split)

- Variant 0 (`order-0`): Open the hinged lid of the green wheeled bin on your right, past the dustpan, to at least 60 degrees; it hinges at its far edge and has a handle bar on its near edge. Sweep the scattered coffee beans, peanuts and potato chips into the grey dustpan with the short hand broom from the wooden rack beyond your left arm, holding the dustpan with the other gripper; sweep the coffee bean pile before the peanut, potato chip and coffee bean pile, moving debris only with the broom, as gripped pieces never count. With at least 80% of the debris in the dustpan, empty it into the bin so that at least 80% rests inside, then close the lid fully, to within 5 degrees.
- Variant 1 (`order-1`): Open the hinged lid of the green wheeled bin on your right, past the dustpan, to at least 60 degrees; it hinges at its far edge and has a handle bar on its near edge. Sweep the scattered coffee beans, peanuts and potato chips into the grey dustpan with the short hand broom from the wooden rack beyond your left arm, holding the dustpan with the other gripper; sweep the peanut, potato chip and coffee bean pile before the coffee bean pile, moving debris only with the broom, as gripped pieces never count. With at least 80% of the debris in the dustpan, empty it into the bin so that at least 80% rests inside, then close the lid fully, to within 5 degrees.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `collected_05` | 0.013 | `sweep_collected` | — | — |
| `collected_10` | 0.013 | `sweep_collected` | — | — |
| `collected_15` | 0.013 | `sweep_collected` | — | — |
| `collected_20` | 0.013 | `sweep_collected` | — | — |
| `collected_25` | 0.013 | `sweep_collected` | — | — |
| `collected_30` | 0.013 | `sweep_collected` | — | — |
| `collected_35` | 0.013 | `sweep_collected` | — | — |
| `collected_40` | 0.013 | `sweep_collected` | — | — |
| `collected_45` | 0.013 | `sweep_collected` | — | — |
| `collected_50` | 0.013 | `sweep_collected` | — | — |
| `collected_55` | 0.013 | `sweep_collected` | — | — |
| `collected_60` | 0.013 | `sweep_collected` | — | — |
| `collected_65` | 0.013 | `sweep_collected` | — | — |
| `collected_70` | 0.013 | `sweep_collected` | — | — |
| `collected_75` | 0.013 | `sweep_collected` | — | — |
| `collected` | 0.013 | `sweep_collected` | — | — |
| `lid_opened` | 0.1 | `sweep_lid` | — | — |
| `in_bin_05` | 0.031 | `sweep_in_bin` | `collected_05`, `lid_opened` | — |
| `in_bin_10` | 0.031 | `sweep_in_bin` | `collected_05`, `lid_opened` | — |
| `in_bin_15` | 0.031 | `sweep_in_bin` | `collected_05`, `lid_opened` | — |
| `in_bin_20` | 0.031 | `sweep_in_bin` | `collected_05`, `lid_opened` | — |
| `in_bin_25` | 0.031 | `sweep_in_bin` | `collected_05`, `lid_opened` | — |
| `in_bin_30` | 0.031 | `sweep_in_bin` | `collected_05`, `lid_opened` | — |
| `in_bin_35` | 0.031 | `sweep_in_bin` | `collected_05`, `lid_opened` | — |
| `in_bin_40` | 0.031 | `sweep_in_bin` | `collected_05`, `lid_opened` | — |
| `in_bin_45` | 0.031 | `sweep_in_bin` | `collected_05`, `lid_opened` | — |
| `in_bin_50` | 0.031 | `sweep_in_bin` | `collected_05`, `lid_opened` | — |
| `in_bin_55` | 0.031 | `sweep_in_bin` | `collected_05`, `lid_opened` | — |
| `in_bin_60` | 0.031 | `sweep_in_bin` | `collected_05`, `lid_opened` | — |
| `in_bin_65` | 0.031 | `sweep_in_bin` | `collected_05`, `lid_opened` | — |
| `in_bin_70` | 0.031 | `sweep_in_bin` | `collected_05`, `lid_opened` | — |
| `in_bin_75` | 0.031 | `sweep_in_bin` | `collected_05`, `lid_opened` | — |
| `in_bin` | 0.031 | `sweep_in_bin` | `collected_05`, `lid_opened` | — |
| `lid_closed` | 0.2 | `sweep_lid` | `in_bin_05` | judged at the end only |

Additional success conditions: `sweep_in_bin`, `sweep_lid`; quality metric: `sweep_quality`; all variants share these checkpoints.
<!-- generated:goals end -->

- **Tiered scoring by ratio**: every checkpoint judged by a debris ratio is split into 16 tiers in 5% steps (5%, 10%, ... 80%); each tier takes an equal share of the original checkpoint weight, records its own first-reached time and applies its own time factor. A tier ID is the original name plus the percentage (e.g. `pile_0_collected_60`); the 80% tier keeps the original name (`pile_0_collected`, `pan_level`, `collected`, `lifted_level`, `in_bin`). At 80% the item scores in full, and a lower ratio scores proportionally fewer tiers instead of zero for missing the threshold.
- The two goal variants only swap the sweep order of the two piles (`pile_orders`): at L1 each tier of the second pile has the same tier of the first pile as prerequisite, so the second pile never scores more than the first; there is no `strict_order`, so sweeping the second pile first does not fail, and the two are credited together when the first pile catches up. At L2/L3 the checkpoints do not distinguish piles; the two variants differ only in instruction text and `pile_order`.
- "In the pan": the debris centre, in dustpan coordinates, is more than 12 mm past the lip, between the two inner side walls, below 36 mm, and moving slower than 2 cm/s.
- `sweep_collected`: the fraction in the pan of one pile (L1, parameter `pile`) or of all debris (L2/L3) reaches the tier's `min_ratio`. At L1 the two piles are computed separately, and a surplus in one cannot make up for the other.
- `sweep_level` (the L1 `pan_level` tiers): the broom and dustpan are held by two different hands at that moment; over all sweep intervals the highest height of either lip end above the table is at most 3 mm; and the fraction of all debris in the pan reaches the tier. Each tier has the same tier of the second pile as prerequisite. A sweep interval starts when the brush head touches debris and ends when the bristle underside is more than 15 mm above the table. Once the lip has ever exceeded 3 mm, all of the 30% of `pan_level` is lost.  L2/L3 have no such check: sweeping debris into a dustpan left on the table with one arm still earns `collected`.
- `sweep_lifted` (the L2 `lifted_level` tiers): the dustpan bottom is more than 180 mm above the table (above the basket rim), the tilt is under about 11.5 degrees (dot product of the dustpan's up direction with vertical greater than 0.98), and the in-pan ratio reaches the tier; the prerequisite is the same tier of `collected`. "In the pan" requires debris speed under 2 cm/s, so the dustpan must be held steady to count.
- `sweep_in_bin` (the `in_bin` tiers): the fraction at rest inside the bin reaches the tier. The basket is judged as a frustum along the wall mid-surface, and the waste bin as the cuboid between the inner opening, the bin floor and the rim. At L2 the tiers have `lifted_level_05` (lifted at least once) as prerequisite, so pouring in two trips also accumulates; at L3 the prerequisites are `collected_05` and `lid_opened`.
- `sweep_lid`: with `opened`, the lid's maximum opening angle must have reached 60 degrees; otherwise the current opening angle must be at most 5 degrees (the L3 `lid_closed`, judged only after all other checkpoints are achieved or failed, or at the time limit, and with `in_bin_05` required as a prerequisite: the lid starts closed, so closing it without pouring any debris scores nothing). If less than 80% is in the bin, `lid_closed` is judged at the time limit and scored with the time factor at the limit.
- Success: at L1 at least 80% of each pile in the pan at the end and `pan_level` satisfied; at L2 at least 80% in the bin; at L3 at least 80% in the bin and the lid closed. All tiers must be achieved.
- Debris that has been stably gripped by a gripper (`held_by` reports it held by a hand) never counts again and costs one retry: at L1 it is charged to the 80% tier of its pile (`pile_N_collected`), at L2/L3 to `collected`; once the same checkpoint reaches 4 retries (`max_retry`) it fails, that tier and the tiers that depend on it score nothing, lower tiers still score as usual, but the task cannot succeed. Fingers merely touching debris do not count.
- Quality metric `sweep_quality`: 1 minus the fraction of debris that fell off the table (below 30 mm under the tabletop). Q is 0 while no tier has been achieved (a zero-action episode cannot earn full quality). The swept fraction is already scored by the tiered checkpoints, so Q does not count it again, otherwise sweeping 80% could not reach full marks. The pass line is 0, so Q does not affect success. Additionally reported: the in-pan ratio `collected_ratio`, the L2/L3 in-bin ratio `bin_ratio`, the maximum lip clearance, the two-hand holding state, debris touched or gripped by hands, and at L3 the lid opening angle.

## Randomisation and splits

- The seed determines the two pile centres and the position and orientation of each piece through independent random streams. At L1/L2 the two pile centres are sampled independently and uniformly inside the current safety corridor (inset 30/40 mm from the edges); at L3 each centre axis is perturbed by +/-15 mm. Each candidate is drawn from a mixture of a local normal distribution and a uniform distribution over the scatter area; the uniform component probability is 65%/65%/70% at L1/L2/L3, and the L1 local standard deviation is 55/70 mm. A piece may not cross the boundary or overlap existing debris.
- At L1/L2 the dustpan centre is sampled within x = 0.20-0.30, y = -0.04-0.02 m; the broom and rack are sampled separately within x = 0.10-0.28, y = 0.40-0.54 m, so the relative distance between the tools varies as well. The debris candidate region is x = 0.09-0.37, y = 0.095-0.355 m; the actual boundary stays at least 14 mm in front of the dustpan lip and at least 70 mm in front of the rack edge in that episode, leaving room for putting the brush down and re-grasping. The gathering range reads the rack's measured position. The 35 pieces, the collection ratio and the time limit are kept. Each piece is sampled at most 4000 times; if it cannot be placed, an explicit error is raised and there is no fallback to a fixed layout. The sampled centres, the tool candidate regions and the actual scatter corridor enter `config_hash`; the actual object poses enter `scene_hash`.
- With the larger uniform scatter fraction the larger potato chips occasionally could not be placed once the coffee beans had filled the available contiguous gaps, so L1 places the mixed snacks first and then fills in coffee beans, keeping all 35 pieces and the no-overlap requirement.
- The goal variants still specify the sweep order of the two piles. Train and test use the same debris models; only the pool label differs.

L1 and L2 share the independent layout ranges of tools and debris, requiring debris to be gathered from different relative positions; L2 adds level transport and narrow-mouth pouring, and L3 adds the bin lid. The collection ratio, tool-holding, table-contact and in-bin predicates keep their own task definitions.

## Design notes

- **Rigid broom**: the bristles are not simulated individually; the whole tuft is one rigid block reaching the table, pushing debris just above the table surface. An FEM soft brush head folds behind the head while dragging and diverges numerically at the dustpan lip.
- **Short handle with a top grip**: with the Piper end effector near vertical, it can only reach below about 130 mm above the table, so the broom is shortened to a 140 mm hand brush, gripped at the flat grip on the handle top from above at a 15-35 degree angle. A two-finger pinch on a round handle cannot resist the torsion about the handle axis caused by bristle drag; gripping the middle of the handle from the side lets the broom turn only in one direction, at most about 60 degrees. The grip is wider than the handle and the finger pads press on flats, so turning the broom is done mainly by the end-effector joints.
- **Upright-handle dustpan**: with a flat handle at the height of the back wall, gripping the wide face from above carries the pitch of a loaded dustpan by torsional friction alone, and the dustpan rotates in the gripper when lifted; the upright handle lets the gripper pinch the 8.7 mm thick flat face, with pitch carried by the normal-force couple on the pads. A raised flat handle gripped from the side is beyond the Piper's reach. The lip is thinned to 0.6 mm, with visual and collision geometry matching, so debris can be pushed onto the pan floor.
- **Layout chosen by the left arm's joint margin**: the dustpan sits slightly right of the centreline (y = -0.03 m), so that joint 5 of the left arm does not reach its limit when sweeping to the lip; at x = 0.25 m the turned broom keeps at least 0.2 rad margin across the whole gathering band. The rack is placed outside the left arm base and behind the scatter area: placed straight in front of the base, the broom twists out of the finger pads when leaving the clip; placed too far forward, it blocks the turned brush head.
- **Narrow-mouth basket**: scaled from the original model to a 150 mm opening, narrower than the dustpan mouth, so the debris cannot be poured in with the full width; the dustpan has to be tilted and aimed with a mouth corner. The "lifted" threshold is above the rim, so the dustpan must be raised level over it.
- **Physical hinged lid**: there is no button and no scripted linkage. The lid's centre of mass lies inside the lid shell: pushed past an equilibrium point at about 99 degrees it rests on the 105 degree limit under gravity; closing it means pulling it back past vertical and then pressing it onto the rim.
- **Solver**: in a static-load test with both arms holding tools, the conjugate-gradient solver lets untouched light debris drift continuously, while the Newton solver keeps it still.
- **Scoring**: all three levels use 80% as full credit and the success line (at L1, 20% of each pile may be missed). An earlier all-or-nothing 80% (L1/L3) and 70% (L2) gave 0 to an episode below the threshold even when more than half had been swept, so "swept half" and "did not move" could not be told apart; the score is therefore tiered into 5% checkpoints. Tiers rather than one continuous checkpoint keep the rule that each checkpoint is multiplied by the time factor at its own achievement time. Spilled debris is reflected in Q. The mechanism also reports `continuous_sweeping_grip` (whether the hold is lost during sweeping, judged by a 1 cm/s relative speed), but the normal jitter of a rigid brush head pushing debris also triggers it, so it does not affect success.

## Assets and regeneration

| Asset | Generator |
|---|---|
| `tasks/c3/v2/`: visual GLBs of the dustpan, broom, rack, debris (8 kinds of coffee beans, peanut, potato chip), paper basket and waste bin (body, lid); sizes, collision bodies and hinges are in `manifest.json`, sources in `ATTRIBUTION.md` | `scripts/assets/prepare-c3-assets.py` |

- The inputs are the original Sketchfab models (`tasks/c3/*.glb` under `sources/`). The generator normalises to metres with Z up and splits parts, then modifies the geometry: thinning the dustpan lip, bending the flat handle into an upright handle, shortening the broom handle and adding a grip, and rotating the waste bin lid about the measured hinge to its closed position; collision bodies are generated separately from simplified geometry. The rack is procedural geometry, with the wood grain taken from the chess-box wood grain in the workbench appearance.
- Bristles looked like wooden slats or a continuous solid block: the original model uses flat wood-grain strips, and a coarse filament array lacks bristle fineness and gaps between tufts. The bristles are now closed round filaments of about 0.28 mm diameter, 19 per tuft with a tuft spacing of about 2.2 mm, slightly splayed, tapered and of varying length at the tips; the outer envelope still matches the existing 137 x 37 x 30 mm rigid contact block. The solid volume, for a tufted design with gaps, is checked to be 10-60% of the contact block, along with the silhouette, closedness and non-metallic material; a dark-grey nylon base colour with per-filament roughness variation and a faint dielectric highlight is used for qualitative appearance, with no measured BRDF. The fine filaments are visual only; collision bodies, mass, grasp points and scoring are unchanged. The grip top sometimes looked black and sometimes showed wood grain: the wooden handle's cross-section was coplanar with the rubber cap, and the grip used edge-averaged normals; the wooden handle is now cut into the grip interior and the closed grip uses per-face normals.
- To rebuild only the broom, run `scripts/assets/prepare-c3-assets.py --broom-only`; it keeps the other assets and manifest entries and checks that the broom collision body is unchanged. To rebuild only the dustpan collision body, run `--dustpan-only`: it only rewrites the dustpan manifest entry and checks that the dustpan visual GLB is unchanged.
- Licences: the potato chip model is CC-BY-NC-4.0 (non-commercial); all others are CC-BY-4.0.
- Changing a size requires regenerating and publishing a new asset version ([assets.md](../../../docs/assets.md)) and checking the layout in `task.yaml`.
