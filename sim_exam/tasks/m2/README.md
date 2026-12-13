# M2 Shell Game

At the start the cups are lifted to show a coloured ball, then several identical upside-down paper cups swap places on the table. When the shuffle ends, the arm must lift the cup hiding the ball on the first try and then put the ball into the glass bowl beside the cups. Abilities tested: dynamic observation, short-term memory and visual tracking.

## Overview

- Three, five or six identical paper cups stand upside down on the table, and one of them covers a red ball. For the first 1 s all cups are raised 80 mm to show the ball, from 1 to 2 s they are lowered at a steady speed, and from 2 s on they swap in pairs according to the shuffle plan (the 2 s display phase is written in `mechanism.py` and `shuffle_plan`, not in `task.yaml`).
- During the display and the shuffle, the cups and the ball are driven kinematically by the task mechanism; when the shuffle ends they become dynamic bodies and can afterwards be moved only by robot contact.
- Only the **first** cup lifted counts: after a wrong lift that item can never be earned again, but the episode continues, and the rest of the score can still be earned by grasping and placing the ball.
- The ball is visible only during the first 2 s; afterwards its location under a cup has to be remembered by tracking the swaps.

## Scene and objects

| Object | Description |
|---|---|
| `cup_0` ... `cup_2` (to `cup_4` at L2, to `cup_5` at L3) | Upside-down paper cups, 70 mm diameter x 92 mm, 90 g, identical in appearance and unmarked |
| `ball` | Red ball, 25 mm diameter, 12 g, initially hidden under one cup; it moves with that cup during the shuffle |
| `bowl` | Glass receiving bowl, 140 x 49 mm, static, centre (0.23, 0.24) |

- Cup positions (`slots_xy_m`): at L1 the three cups are at x = 0.30 m, y = -0.11 / 0 / 0.11 m; at L2 the five cups are on the vertices of a regular pentagon centred at (0.30, -0.02) with radius 0.125 m (adjacent centres 147 mm apart, one toward the robot); at L3 the six cups are on the vertices of a regular hexagon centred at (0.30, -0.04) with radius 0.13 m (adjacent centres 130 mm apart, one edge toward the robot). The centre of the ring is empty, so two non-adjacent cups can swap by passing through the middle.
- The contact bodies are cut from the real-size visual meshes: 96 convex pieces for the paper cup and 97 for the bowl, both keeping their cavities; the scanned red ball uses the convex hull of 128 surface vertices, keeping the asymmetry of its shape. The maximum sampling error between the convex pieces and the visual surface is about 1.2 / 1.7 / 0.4 mm (cup / bowl / ball).
- The paper cups are modelled as rigid bodies; paper deformation is not simulated. The cup body is as wide as the gripper's maximum opening (70 mm); the grasp point is the upward-facing cup bottom rim `paper_bottom_rim`: local height 49 mm, grip width 47.5 mm, tilt 35-50 degrees, preload 2 N.
- Both arms use the workbench's real-rig V100 model (see [robot.md](../../../docs/robot.md)); the physics is the `rigid` tier with a 1 ms substep.
- All layout parameters are in [task.yaml](task.yaml); the expanded initial scenes are in [scenes/](scenes/).

The glass bowl keeps its source mesh, roughness, 95% transmission and IOR 1.45. M2's render project sets the global path-depth limit to 8 so that refracted rays pass through the bowl wall and reach the surface behind it; the default depth of 1 cuts this path short and blackens the bowl interior. Direct light D1, indirect light I4 and the four warm-up frames on first capture are unchanged. This setting affects rendering only and does not modify contact, mass or measured poses.

## Levels

<!-- generated:levels begin -->
| Level | Name | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|---|
| L1 | 3 cups · 1 swap | 25 mm | 14.9° | 120 s | see below | dynamic | 1 ms | 0.5 |
| L2 | 5 cups · 6 swaps | 25 mm | 14.9° | 120 s | see below | dynamic | 1 ms | 0.5 |
| L3 | 6 cups · 6 swaps · two pairs at once | 25 mm | 14.9° | 120 s | see below | dynamic | 1 ms | 0.5 |

L1 has one goal, set by the scene itself; there are no variants.
L2 has one goal, set by the scene itself; there are no variants.
L3 has one goal, set by the scene itself; there are no variants.
The standard time follows the task's own rule and need not be 80 % of the time limit; see [evaluation.md](../../../docs/evaluation.md#scoring).
<!-- generated:levels end -->

Difficulty ladder: L1 has three cups in a row and 1 swap at 5 cm/s; L2 has five cups in a ring and 6 swaps at 10 cm/s; L3 has six cups in a ring and 6 swaps at 15 cm/s, and at the 2nd, 4th and 6th swaps another random pair from the remaining four cups swaps at the same time, so four cups move together. There is a pause of 0.2-0.6 s after each swap.

The probability of success of a random first lift (the guess rate) is 1 / number of cups: 33% at L1, 20% at L2 and 17% at L3. The hiding cup is uniformly random and independent of the swaps, so a policy that did not watch the display can do no better than this probability; a policy that saw the display but does not track the swaps and simply lifts the cup where the ball started achieves 33%, 21% and 17% according to 200,000 simulations (at L2 the ball is still at its original position after six swaps with probability about 21%).

The 120 s time limit in the table does not take effect: the actual limit is the end time of the shuffle plus the level's execution budget (`layout.timeout_after_shuffle_s`), 90 s at L1/L2 and 135 s at L3. The shuffle itself takes about 5-12 s at L1, 30-40 s at L2 and 25-35 s at L3. The bonus time is still 30 s after the episode starts and includes the shuffle time; every scene snapshot and `scene.json` records the actual time limit of that seed.

## Goals and scoring

<!-- generated:goals begin -->
**L1**: 1 goal variant (seed 0, test split)

- Variant 0 (`hidden_ball_to_bowl`): Find the red ball hidden under one of the 3 identical upside-down paper cups and put it into the glass bowl beside them. At the start the cups are briefly raised to show the ball, then lowered and shuffled automatically; follow the cup that covers the ball and wait until the cups have stopped moving before touching them. Only the first cup you lift more than 2 cm counts as your guess. Then pick up the ball with a gripper and release it in the bowl so that it rests still within 25 mm of the bowl centre for 1 s, all within 90 s after the shuffle ends.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `first_lift_correct` | 0.5 | `first_lift_correct` | — | — |
| `ball_grasped` | 0.2 | `held` | `first_lift_correct` | — |
| `ball_in_bowl` | 0.3 | `ball_in_bowl` | `first_lift_correct` | — |

Additional success conditions: none; quality metric: `ball_placement_quality`.

**L2**: 1 goal variant (seed 0, test split)

- Variant 0 (`hidden_ball_to_bowl`): Find the red ball hidden under one of the 5 identical upside-down paper cups and put it into the glass bowl beside them. At the start the cups are briefly raised to show the ball, then lowered and shuffled automatically; follow the cup that covers the ball and wait until the cups have stopped moving before touching them. Only the first cup you lift more than 2 cm counts as your guess. Then pick up the ball with a gripper and release it in the bowl so that it rests still within 25 mm of the bowl centre for 1 s, all within 90 s after the shuffle ends.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `first_lift_correct` | 0.5 | `first_lift_correct` | — | — |
| `ball_grasped` | 0.2 | `held` | `first_lift_correct` | — |
| `ball_in_bowl` | 0.3 | `ball_in_bowl` | `first_lift_correct` | — |

Additional success conditions: none; quality metric: `ball_placement_quality`.

**L3**: 1 goal variant (seed 0, test split)

- Variant 0 (`hidden_ball_to_bowl`): Find the red ball hidden under one of the 6 identical upside-down paper cups and put it into the glass bowl beside them. At the start the cups are briefly raised to show the ball, then lowered and shuffled automatically; follow the cup that covers the ball and wait until the cups have stopped moving before touching them. Only the first cup you lift more than 2 cm counts as your guess. Then pick up the ball with a gripper and release it in the bowl so that it rests still within 25 mm of the bowl centre for 1 s, all within 135 s after the shuffle ends.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `first_lift_correct` | 0.5 | `first_lift_correct` | — | — |
| `ball_grasped` | 0.2 | `held` | `first_lift_correct` | — |
| `ball_in_bowl` | 0.3 | `ball_in_bowl` | `first_lift_correct` | — |

Additional success conditions: none; quality metric: `ball_placement_quality`.
<!-- generated:goals end -->

- `first_lift_correct` (0.5): after the cups turn dynamic, the mechanism records the first cup raised at least 20 mm above its rest height; it must be the cup hiding the ball (`hidden_cup`). Only the first lift counts, which defeats strategies that lift every cup in turn.
- `ball_grasped` (0.2, generic predicate `held`): the ball is stably held by either hand; its prerequisite is `first_lift_correct`. After a wrong lift, searching cup by cup for the ball used to earn up to 50 points for `ball_grasped` and `ball_in_bowl`, and at L3 the wider post-shuffle budget (135 s) made this even easier than at L2. Both items therefore require a correct lift first: a wrong lift scores 0, and `outcome_decided` ends the episode early.
- `ball_in_bowl` (0.3): the ball is in the bowl (horizontal distance from the bowl centre < 53.5 mm and below the bowl rim), not held, and at rest for 1 s without robot contact.
- Quality metric `ball_placement_quality`: the horizontal distance from the ball centre to the bowl centre is scored with the level's position tolerance (25 mm) as tolerance kernel (1 within 25 mm, falling to 0 at 50 mm); the report also carries the random-guess baseline `random_baseline` (1 / number of cups: 1/3, 1/5, 1/6).
- An episode with a wrong first lift scores 0: for a policy that can operate the arms but merely guesses, the expected SR and P are both 1 / number of cups.
- Success requires all three checkpoints and quality 1, that is, the ball finally rests within 25 mm of the bowl centre; `ball_in_bowl` allows about 53.5 mm, so a ball resting off-centre in the bowl gives P = 1 without success and the episode runs to the time limit.

## Randomisation and splits

- At L2 the five cup positions are independently perturbed by +/-20 mm per axis and the receiving bowl by +/-30 mm per axis; the initial state first satisfies the existing cup-to-cup and cup-to-bowl clearances, then the full swap paths are planned for the actual bowl position, with at most 256 samples.
- The seed determines the hiding cup, the swapped pairs and pauses, the detour direction of each swap and the path shapes, using independent random streams. At L1/L2 the receiving bowl is randomly swapped left-right, and the cup positions, the clearance-checked full shuffle paths, the targets and the parking positions for lifted cups are mirrored with it; level speeds are unchanged.
- At all three levels detour curves are first generated at random and then optimised for clearance while keeping their shape as the target. The whole route is retimed by its actual length; the full path nodes, times and final cup positions are written into the scene configuration, so a replay rebuilds the same shuffle plan directly.
- Each level has a single goal (`goal_mode: scene_objective`): the hiding cup and the bowl position are determined by the scene. The English instruction gives the number of cups, the lift height that counts as lifting a cup, the ball-to-bowl-centre tolerance, the rest time and the post-shuffle time limit, with values taken from the scoring constants `FIRST_LIFT_Z_M - CUP_REST_Z_M`, the level's position tolerance `tolerance_m`, `BALL_SETTLE_S` and `timeout_after_shuffle_s`.
- Train and test do not differ: all assets are in the `fixture` pool, and the scenes and `scene_hash` of the two splits are identical.

## Design notes

- **The mechanism only "deals"**: during the display and shuffle, `mechanism.py` writes the planned pose and velocity of cups and ball at every substep; the rigid-body solver uses reduced coordinates, so writing only rigid-body transforms would be overwritten by forward kinematics, and the free-joint state is written as well. The ball always shares the horizontal position of the cup hiding it, so its identity is never lost. At the end of the shuffle everything switches to dynamic bodies in one step and the mechanism stops moving them (the scene metadata `external_script_permission` records this scope).
- **Continuous clearance and random swap paths**: two pairs of cups walking half-circles at the same time collide in the middle, and two non-adjacent cups of the ring walking a half-circle around their midpoint sweep through other cups of the ring. `shuffle_paths.py` discretises each swap into 12 segments. It first samples the detour direction, radial bend and node perturbations, then uses SLSQP to balance smoothness against deviation from the random curve, constraining the cup-centre distance to >= 78 mm during every continuous motion, the cup-to-bowl-centre distance to >= 110 mm, and the cup centres to x 0.13-0.53 m and y -0.23-0.20 m; it then retimes each segment to the level speed so no cup exceeds it. The longer the path, the longer the shuffle. The initial guess first tries 12 outward half-circles; if they all fail, arcs with a mid-way radius of 0.4, 0.6 and 1.5 times half the distance are tried according to `retry_radius_scales` (passing inward through the empty ring centre, or detouring more widely), with 4 direction combinations each.
- **Re-drawing when a few swaps find no path**: in the test scenes of seeds 0-31, all 192 swaps at L2 solve directly; at L3, 4 of the 96 simultaneous two-pair swaps (one in each of 4 scenes) cannot be solved, while all single-pair swaps solve. Then the same number of cup pairs and path seeds is re-drawn from the independent random stream `exchange_retry`, at most 8 times per swap, and scene generation raises an error (`No collision-free M2 exchange path found`) if it still fails. Re-drawing biases the actual swaps slightly toward solvable pairs but is independent of the hiding cup, so the guess rate is unchanged; the actual swaps are written to `stages[].pairs` and the metadata `swaps`. Plans that never fail (including all L1 seeds) are unaffected.
- **Solver fixed to one thread**: SLSQP's least-squares step runs in BLAS, and a different thread count changes rounding and hence the paths, the shuffle time limit and the scene hash; BLAS is limited to a single thread during planning so that scenes agree on every machine.
- **Contact buffer**: a composite paper cup has many contact pieces, and when a hand closes on a cup the broad-phase candidates approach or exceed `nconmax`; the rigid-body solver's convex CCD kernel iterates candidates by the broad-phase count while the candidate array has only `nconmax` rows, so an excess reads out of bounds and aborts the episode with `Warp CUDA error 700: an illegal memory access` ([architecture.md](../../../docs/architecture.md#known-physics-and-contact-behaviour)). All three levels therefore set `nconmax` to 16384, the upper limit allowed by the Newton contact buffer `rigid_contact_max`, which keeps all candidates; the separate constraint capacity, contact geometry, materials, force thresholds and scoring are unchanged. 16384 is not an absolute bound: the number of geometry pairs that can enter the broad phase was 74,995 with three cups and 116,947 with four cups (measured before L2/L3 were changed to five and six cups), and grows with the number of cups.
- **What counts as lifting a cup**: raising by >= 20 mm counts; pushing the cup over or knocking it askew does not.
- **Bowl position**: the receiving bowl is at the side of the cup area, nearer the robot, and swaps left-right at L1/L2 by seed; planned paths stay at least 110 mm from the bowl centre (bowl radius plus cup radius is 105 mm). A cup lifted off the ball can be set down near the hiding cup, on the side away from the bowl, so it does not pass over the bowl.

## Assets and regeneration

| Asset | Generator |
|---|---|
| `tasks/e4/paper_cup/`, `red_ball/`, `glass_bowl/`: `visual.glb` and `manifest.json` (source file names and sha256, normalisation, material-conversion record) | `scripts/assets/import-e4-props.py <attachments directory>` |
| `collision.json` in the same directories: convex contact pieces, cavity probes and sampling error | `scripts/assets/prepare-e4-contact-assets.py` |

- The paper cup, red ball and glass bowl come from externally supplied files with no licence attached (the manifest records "not provided"), so they should be treated as restricted to internal use.
- The bowl's transmission of 0.95 and index of refraction of 1.45 are written into the asset's material extensions by `appearance.py`; they are a visual approximation and not calibrated against the real object.
- `appearance.py` checks the sizes and offsets recorded in `collision.json`: if the appearance scale or offset is changed without rerunning the contact generator, scene generation fails immediately. The contact generator rejects results that extend outside the visual bounding box, fill the cavity, or have a sampling error above 2 mm.
- The original attachments are kept in the same-named directory of the generator inputs (sources). To publish a new asset version see [assets.md](../../../docs/assets.md).
