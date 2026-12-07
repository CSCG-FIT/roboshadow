# D2 Moving-Cart Pickup

A small tabletop tray cart drives along a preset route in front of the robot arms, carrying a gold goblet. The robot must pinch the goblet's rim while the cart is moving, lift the goblet off the tray, then place it whole and upright on a cork coaster next to it, release the gripper, and keep it stable for 2 seconds. The task tests dynamic behaviour and precision.

## Overview

- The cart is driven by a force-limited PD controller along a reference route and is not a kinematic object: it stops if an arm blocks it and resumes chasing the reference point once released. The goblet is a free rigid body standing on the tray and is not attached to the cart.
- The three levels test anticipation (straight back-and-forth line), pattern finding (figure eight) and fast reaction (a random polyline with sudden stops and reversals).
- In L1/L2 the coaster appears on the left or right at random with planar perturbation; in L3 the coaster is at (0.38, 0.30), on the left-arm side. Merely grasping or lifting the goblet does not end the episode; the goblet must be placed stably on the coaster.
- Success also requires that the relative speed between hand and goblet at the moment of interception is small enough: parking the hand on the route and waiting for the cart to hit it does not count as success, even if the goblet ends up grasped.

## Scene and objects

| Object | Description |
|---|---|
| `carrier` | Low tray cart: 220 x 160 x 100 mm, tray floor 90 mm above the table, four sets of dia 22 mm twin-wheel casters, 0.4 kg; a planar joint allows only x, y translation and rotation about z |
| `toy` | Gold goblet (the rigid-body ID keeps the name `toy`): 100 mm high, about 104 mm at the widest point, 120 g empty; a dynamic object standing on the tray |
| `landing` | Cork coaster: 140 x 140 x 4 mm, sampled independently within the left and right work bands in L1/L2; centred at (0.38, 0.30) in L3, static |

- Drive (`mechanism.py`, gains defined in `trajectory.py`): every substep applies a horizontal force `80 N/m x position error + 8 N s/m x velocity error` to the cart body, capped at 5 N in total, with no active yaw torque. The planar joint carries the vertical support, and the contact between cart body and table is filtered out; the other contacts, such as goblet-tray and arm-cart, are kept.
- Driving-resistance model `planar_rolling_v1` (`layout.carrier_support`): passive rolling resistance `F = -0.08 v / max(|v|, 0.005)` N, opposite to the actual planar velocity and going continuously to zero at rest, plus a yaw damping of 0.002 N m s. The rolling-resistance parameters are estimates, not calibrated on a real cart; the casters are rigid contact parts on the cart body with no independent axle and steering dynamics, and the rolling and steering are only an appearance animation generated from the measured cart motion.
- The goblet comes from a user-supplied model (author Aleksei Rozumnyi, CC BY 4.0), keeps the original metal PBR and is uniformly scaled to 100 mm high. Collision consists of 94 convex pieces: solid segments for stem and base, plus thin slices for the bowl wall, with the rim and the cavity left open. The centre of mass and the inertia are integrated at uniform density over the original metal shell and exclude the cavity inside the cup.
- Grasp points are 6 positions on the rim: the rim is pinched from above with one finger inside the bowl and one outside. The widest part of the bowl exceeds the gripper's 70 mm maximum opening, so the bowl cannot be gripped across. The asset specifies a preload of 3 N and a release force of 6 N, and the actuator keeps the grip pressure between the two.
- The arms use the real V100 actuation (arm kp 3000/1500, see [robot.md](../../../docs/robot.md)); the rest of the physics follows the `mujoco` tier.
- All layout and route parameters are in [task.yaml](task.yaml); the expanded initial scenes are in [scenes/](scenes/).

## Levels

<!-- generated:levels begin -->
| Level | Name | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|---|
| L1 | Straight back-and-forth · 3 cm/s | 15 mm | 14.9° | 105 s | 84 s | dynamic | 1 ms | 0.5 |
| L2 | Figure-eight route · 6 cm/s | 15 mm | 14.9° | 100 s | 80 s | dynamic | 1 ms | 0.5 |
| L3 | Random zigzag with sudden stops · 8 cm/s | 15 mm | 14.9° | 95 s | 76 s | dynamic | 1 ms | 0.5 |

L1 has one goal, set by the scene itself; there are no variants.
L2 has one goal, set by the scene itself; there are no variants.
L3 has one goal, set by the scene itself; there are no variants.
<!-- generated:levels end -->

Difficulty ladder (speeds are reference speeds along the route):

| Level | Route (`trajectory`) | Tests | Interception window |
|---|---|---|---|
| L1 | `line`: back and forth along y between +/-0.09 m at x = 0.30 m, 3 cm/s, with random centre, direction, start phase and travel direction, one round trip 12 s | The trajectory can be extrapolated directly | 30 s |
| L2 | `figure_eight`: `(0.25 + 0.09 sin u, 0.09 sin 2u)`, 18 x 18 cm, constant 6 cm/s along the route, random start phase, 0.85 m per lap, about 14 s | Observe for a while, find the pattern, then anticipate | 25 s |
| L3 | `random_polyline`: a polyline through 40 random corner points within x 0.16-0.34 m, y -0.10-0.12 m (18 x 22 cm), 8 cm/s, driven in a loop | Cannot be anticipated, only fast reaction | 20 s |

- The route extent never shrinks with level: L1 spans 18 cm along y, L2 18 x 18 cm, L3 18 x 22 cm. The centres of the L2 and L3 routes are 5 cm closer to the robot than L1 (x 0.25 m) (see design notes). All routes must lie within `path_bounds_xy_m` (x 0.13-0.37 m, |y| <= 0.12 m), otherwise scene generation reports an error.
- In the L3 polyline the corner points with index 4, 12, 20 ... coincide with the two preceding corner points, so the cart doubles back along the segment it just drove; each corner stops suddenly for 0.15-0.45 s with probability 0.35, and there is in addition one fixed 0.3 s stop (`fixed_stop`).
- Time limit = interception window + a placement budget of 75 s (`placement_budget_s`), i.e. 105 / 100 / 95 s; the time limit and the interception window are written separately in `task.yaml`, and changing one requires updating the other. The interception window `intercept_timeout_s` is the reference time budget for catching the cart, and scoring only looks at the time limit (timing rules in [evaluation.md](../../../docs/evaluation.md)).
- The position and orientation tolerances in the table are not used in D2 decisions.

## Goals and scoring

<!-- generated:goals begin -->
**L1**: 1 goal variant (seed 0, test split)

- Variant 0 (`goblet_to_coaster`): A small tray cart carrying a gold goblet drives back and forth along a straight line in front of you. Take the goblet off the cart: its bowl is 104 mm wide, too wide to grip across, so pinch the rim from above with one finger inside the bowl and one outside. Move your hand with the cart so that your fingers first touch the goblet at less than 9 mm/s relative speed, and lift it at least 5 cm above the cart's tray. Then stand it upright, tilted less than 5 degrees, entirely on the square cork coaster on your right, release it and keep clear while it stays still for 2 s.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `approach` | 0.1 | `carrier_approach` | — | — |
| `contact` | 0.1 | `toy_contact` | — | — |
| `grasp` | 0.2 | `held` | — | — |
| `lift` | 0.2 | `toy_lift` | — | — |
| `placed` | 0.4 | `cup_on_pad` | `grasp`, `lift` | judged at the end only |

Additional success conditions: `cup_on_pad`; quality metric: `relative_contact_speed`.

**L2**: 1 goal variant (seed 0, test split)

- Variant 0 (`goblet_to_coaster`): A small tray cart carrying a gold goblet drives continuously around a repeating looped path in front of you. Take the goblet off the cart: its bowl is 104 mm wide, too wide to grip across, so pinch the rim from above with one finger inside the bowl and one outside. Move your hand with the cart so that your fingers first touch the goblet at less than 18 mm/s relative speed, and lift it at least 5 cm above the cart's tray. Then stand it upright, tilted less than 5 degrees, entirely on the square cork coaster on your left, release it and keep clear while it stays still for 2 s.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `approach` | 0.1 | `carrier_approach` | — | — |
| `contact` | 0.1 | `toy_contact` | — | — |
| `grasp` | 0.2 | `held` | — | — |
| `lift` | 0.2 | `toy_lift` | — | — |
| `placed` | 0.4 | `cup_on_pad` | `grasp`, `lift` | judged at the end only |

Additional success conditions: `cup_on_pad`; quality metric: `relative_contact_speed`.

**L3**: 1 goal variant (seed 0, test split)

- Variant 0 (`goblet_to_coaster`): A small tray cart carrying a gold goblet drives along a random zigzag path with sudden stops and reversals in front of you. Take the goblet off the cart: its bowl is 104 mm wide, too wide to grip across, so pinch the rim from above with one finger inside the bowl and one outside. Move your hand with the cart so that your fingers first touch the goblet at less than 24 mm/s relative speed, and lift it at least 5 cm above the cart's tray. Then stand it upright, tilted less than 5 degrees, entirely on the square cork coaster on your left, release it and keep clear while it stays still for 2 s.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `approach` | 0.1 | `carrier_approach` | — | — |
| `contact` | 0.1 | `toy_contact` | — | — |
| `grasp` | 0.2 | `held` | — | — |
| `lift` | 0.2 | `toy_lift` | — | — |
| `placed` | 0.4 | `cup_on_pad` | `grasp`, `lift` | judged at the end only |

Additional success conditions: `cup_on_pad`; quality metric: `relative_contact_speed`.
<!-- generated:goals end -->

- `approach`: either gripper (midpoint of the two fingers) comes within 0.1 m of the goblet.
- `contact`: any robot link touches the goblet.
- `grasp`: predicate `held`; a hand has a closing command, both fingers touch the goblet with force, and its speed relative to the goblet is below 1 cm/s.
- `lift`: the goblet's height relative to the cart is more than 50 mm above its initial height, and the goblet is being held.
- `placed`: predicate `cup_on_pad`, with prerequisites `grasp` and `lift`. It is evaluated only at the end: checking begins once the other checkpoints are met (or time runs out). `cup_on_pad` is also a live additional success condition, so picking the goblet up again after placing it does not count as completed.
- `cup_on_pad` must hold continuously for the last 2 s: the angle between the goblet axis and the coaster-surface normal <= 5 degrees; the horizontal projection of the goblet's whole collision shape lies inside the coaster edge by at least 1 mm; the height difference between the lowest point and the coaster surface <= 2 mm; the robot does not touch the goblet (checked per substep); the upward support force integrated over the substeps on the coaster exceeds half the goblet weight; and the goblet moves less than 2 mm / 2 degrees. Yaw is not constrained.
- Quality metric `relative_contact_speed`: the relative speed between the TCP on that side and the goblet in the substep before the first forceful finger contact. The tolerance is 30% of this level's reference speed (9 / 18 / 24 mm/s); beyond it the score falls linearly and reaches 0 at 60%; with no finger contact Q = 0. Success requires Q = 1. If the hand waits still for the cart to hit it, the relative speed is about the cart speed and Q = 0. Q does not change after the first contact, so an episode with Q < 1 ends with `outcome_decided` once all checkpoints are met and does not run to the time limit ([evaluation.md](../../../docs/evaluation.md#success-and-termination)).
- Stopping the cart with an arm and then taking the goblet is allowed; but contact between the cart and any link other than the fingers for more than 0.5 s counts as one contact incident and loses points.
- Each level has only one goal (`goal_mode: scene_objective`): the coaster position and route are determined by the seed. The English instruction describes how the cart moves (`layout.motion`), on which side the coaster is, the width of the goblet bowl (read from the goblet asset), the upper limit of relative speed at first contact (`CONTACT_SPEED_FRACTION` x route speed, the same constant as the quality metric), the lift height (`LIFT_M`), and the tilt and stillness time (`MAX_TILT_DEG`, `STILL_S` in `placement.py`). "Pinch the rim" is a suggestion; `held` does not restrict the grasp location.

## Randomisation and splits

- In L1/L2 the coaster is placed at random on the left or right, x in [0.30, 0.44] m, |y| in [0.26, 0.40] m; against this episode's whole route and the rotated outline of the cart, the coaster keeps at least 10 mm (`pad_path_clearance_m`) from the area swept by the cart, with at most 256 attempts and an explicit error on failure. The fixed L3 coaster is checked by the same rule and an error is raised if it fails: every L3 seed leaves at least 30 mm. The placement target changes with the coaster. The route centre is perturbed independently in the plane by +/-10 mm and the direction angle by +/-10 degrees, and the start phase and travel direction are determined by the seed. Cart and goblet are translated and turned together; the goblet remains a free rigid body.
- The L2 figure-eight route also keeps the centre +/-10 mm, direction angle +/-10 degrees, random travel direction and start phase; the coaster is sampled independently in the same left-right work bands.
- In L3 the seed determines all corner points, reversals and stop durations, and the cart departs from the first corner point. Speeds and time limits are the same at all three levels.
- Phase, route geometry and layout use independent random streams; the complete reference-route parameters, the L3 corner points and the stops are written into the scene configuration, and the mechanism rebuilds from the same record.
- The train/test split makes no difference to D2: both splits use the same cart, goblet and coaster.

## Design notes

- **Force-driven cart**: the drive force is capped at 5 N and has no active yaw torque, so an arm can really block the cart and it behaves like a real cart; taking the goblet after stopping the cart also counts as completion, and stopping a moving cart itself requires reaction.
- **Planar joint plus filtered cart-table contact**: when the cart body height is locked by the planar joint, the fixed caster convex pieces lying exactly on the table produce degenerate redundant contacts whose lateral reaction force is enough to cancel the 5 N drive force and stall the cart. Filtering the cart-table contact and adding smooth passive rolling resistance lets the cart follow the reference route and also resume tracking after being blocked.
- **Quality looks at the relative speed at interception**: it directly rewards keeping up with the cart before closing the gripper, rather than parking the hand on the route and waiting for the cart to hit it.
- **Placement is part of success**: the placement check uses the coaster support force integrated over substeps, because native contact occasionally reports zero support in the last substep even when the goblet stands still.
- **Coaster large enough**: the 140 mm coaster holds the projection of the whole goblet (about 104 mm), with yaw unconstrained.
- **Route extent never shrinks with level and grows toward the robot**: the L2 figure eight was originally only 14 x 14 cm, smaller than the 18 cm of L1 along y, and L3 was only 14 x 18 cm, so the extent did not grow with difficulty; the fixed L3 coaster was closest to the area swept by the cart at 0 mm over 256 seeds (median 4.3 mm), and most seeds did not reach the 10 mm required in L1/L2. How much a route can be enlarged is limited by the arms, not by the cart: the bounded PD drive keeps the same tracking error on the new routes (L2 <= 2.7 mm, L3 <= 5.9 mm; the 5 N cap never saturates and the error depends only on speed and corners); the near side of the cart body reaches x of about 0.02 m (L2), still about 7 cm from an arm in its initial configuration, and the mounting plate only reaches x = -0.03 m; the top camera still sees the goblet rim (in the middle of the image) at x = 0.14 m. The routes are therefore L2 with centre x 0.25 m and amplitude 0.09 m (18 x 18 cm), and L3 with x 0.16-0.34 m, y -0.10-0.12 m (18 x 22 cm, 2 cm more on the left-arm side); the L3 coaster is placed at (0.38, 0.30), at least 30 mm from the swept area, and the fixed coaster is also checked against `pad_path_clearance_m`. Speeds, time limits and interception windows are unchanged; one L2 lap takes 14 s, and the 25 s window still holds 1.8 laps.
- **Uniform finishing budget**: carrying, setting down and the 2 s stillness get 75 s at all three levels, so the levels differ only in the interception window.

## Assets and regeneration

| Asset | Generator |
|---|---|
| `tasks/e1/low-tray-cart-v2/`: cart appearance (body, 4 wheel forks, 4 wheel sets), collision and caster animation parameters | `scripts/assets/prepare-e1-cart.py` |
| `tasks/e1/cup-v1/`: goblet appearance, collision, mass properties and attribution | `scripts/assets/import-e1-cup.py` |
| `tasks/e1/cork-pad-v2/`: cork coaster appearance | `scripts/assets/prepare-e1-cork-pad.py` |

- The stem grasp points in `cup-v1/manifest.json` (`grasp.cup_stem`) are not used by the code; the actual rim grasp points are defined in `cup.py`.
- The cart is modelled in-house from a reference image found online, with no third-party model or texture imported; the goblet attribution and modification notes are in `cup-v1/ATTRIBUTION.md`; the coaster texture comes from ambientCG Cork004 (CC0). The original `cup.glb` and the Cork004 textures are inputs of the generators and are kept in `sources/`.
- After changes, regenerate and publish a new asset version ([assets.md](../../../docs/assets.md)).
