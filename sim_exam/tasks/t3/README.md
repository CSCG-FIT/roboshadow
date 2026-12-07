# T3 Bimanual Coordination

Two arms cooperate on things a single hand cannot do: one arm picks up an item on its side, and the other places or assembles it; at L1/L2 the left and right roles are swapped randomly by seed. L1 hands a water bottle over in mid-air, L2 inserts a network-cable RJ45 plug into a switch held in the other hand while both are in the air, and L3 has the left hand throw a ball and the right hand catch it. Abilities tested: bimanual coordination (bimanual), precise alignment (precision), dynamic control (dynamic) and soft-body manipulation (soft_body, the L2 cable).

## Overview

- At L1 the bottle and the coaster are sampled independently in the outer work bands of the sending arm and the receiving arm, and the left/right roles are swapped by seed. All corners of each work band keep the opposite arm's URDF link-length exclusion condition, the target also counts the 20 mm placement tolerance, and the object stays at least 20 px from the edge of the top camera image at any yaw (`tests/tasks/test_t3_layout.py`); the handover zone reachable by both arms is still x 0.25-0.40 m, |y| <= 0.05 m, 80-150 mm above the table. L2 likewise uses independent left and right work bands set for the current calibrated bases, with all corners checked; at L3 the source bowl is near y = 0.53 m and the target bowl near y = -0.47 m, keeping the distance constraint that the opposite arm cannot reach them.
- All three levels exclude single-hand completion or relaying through the table: at L1 the handover must happen in the air, and putting the bottle on the table and picking it up again does not count; at L2 both parts must be held in hand and joined in the air; at L3 the ball must fly freely for some time before being caught.
- Gripping, handover, insertion and catching rely only on finger contact; there are no weld constraints and no poses are rewritten. The `cooperation` mechanism observes contact and velocity at each substep and records evidence of handover, release, catch and self-collision, applying no force.
- A contact above 1 N between the links of the two arms counts as self-collision: quality is zeroed and the episode cannot succeed, while progress already earned is kept.

## Scene and objects

| Level | Object | Description |
|---|---|---|
| L1 | `bottle` | Thermos water bottle: body 50 mm diameter, 168 mm tall, 120 g, carry loop toward the bottle's +x; sampled at random in the sending arm's outer work band |
| L1 | `coaster` | Woven rattan coaster (static): 110 mm diameter x 2.5 mm, sampled independently at random in the receiving arm's outer work band |
| L2 | `plug` | RJ45 plug: body 22.2 x 11.7 x 7.9 mm, 8 g, lying on its side in the sending arm's work band: on the left x in [0.20, 0.43] m, y in [0.54, 0.63] m, on the right x in [0.31, 0.45] m, y in [-0.53, -0.42] m; latch toward the side |
| L2 | `socket` | The Netgear GS105 switch to be connected: housing 100 x 26 x 94 mm, 0.24 kg, standing on its edge in the receiving arm's work band: on the left x in [0.36, 0.46] m, y in [0.49, 0.57] m, on the right x in [0.38, 0.48] m, y in [-0.45, -0.40] m; five ports stacked vertically at 15.9 mm spacing |
| L2 | `fixed_switch`, `cable_end_plug` | Another GS105 lying flat at (0.54, +/-0.25) (switching sides with the sending arm), with the plug at the other end of the cable already fully inserted; both are static scene fixtures |
| L2 | Network cable (mechanism `soft_cable`) | 0.8 m flat cable, stadium cross-section 8.8 x 2.5 mm; 161 cross-sections x 3 columns of XPBD particles (483 in all, 20 g), with springs connecting both ends to the cable outlets of the two plugs; the initial slack lies bent on the table |
| L3 | `ball` | Red ball: 50 mm diameter, 25 g, an analytic rigid sphere; resting in `source_bowl` |
| L3 | `source_bowl`, `tray_0` | Two glass bowls (static): 150 mm diameter x 52.5 mm, near (0.28, 0.53) and (0.30, -0.47), perturbed by +/-10 mm per axis |

- The five port cavities of the switch are procedurally generated keyed holes: 0.25 mm clearance on every face, a 1 mm chamfer at the mouth, 20 mm deep, with the same hole walls used for visuals and physics (`geometry.py`). The plug goes in only when its latch lines up with the keyway; turned 180 degrees it does not go in. The depression and rebound of the latch are not simulated, and insertion is judged by geometric alignment and depth.
- The cable's collision is a particle approximation: three columns of particles of 1.25 mm radius, with a gap of about 0.65 mm between laterally adjacent particles and about 5 mm between cross-sections; longitudinal, lateral, shear and bending springs maintain the flat-ribbon shape (`cable.py`). Each column's end connection is 100 N/m with a 1 N limit, and both force and moment act back on the plug. The cable is heavier than the plug (20 g against 8 g).
- Simplifications: the red ball is rigid, with no deformation or energy absorption of a soft ball; the cable is a particle approximation and cannot be used for sub-millimetre cable-skin contact. Both arms use the workbench's real-rig V100 model (fingertip 0.4 mm in front of the TCP, [robot.md](../../../docs/robot.md#collision-model)).
- Physics: all three levels use the shared `mujoco` tier with an additional robot contact stiffness of 2 x 10^5 and damping of 1000; L1/L3 use a 1 ms substep; the L2 solver is `mujoco_xpbd` (MuJoCo rigid bodies plus the XPBD cable) with a 0.5 ms substep.
- All layout parameters are in [task.yaml](task.yaml); the expanded initial scenes are in [scenes/](scenes/).

## Levels

<!-- generated:levels begin -->
| Level | Name | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|---|
| L1 | Mid-air handover | 20 mm | 8.6° | 160 s | 128 s | static | 1 ms | 0.5 |
| L2 | Two-handed plug insertion | 20 mm | 8.6° | 200 s | 160 s | static | 0.5 ms | 0.5 |
| L3 | Throw and catch | 20 mm | 8.6° | 80 s | 64 s | dynamic | 1 ms | 0.5 |
<!-- generated:levels end -->

Difficulty ladder: L1 is the basic mid-air handover; L2 requires a sub-millimetre insertion in the air (lateral deviation < 1 mm, angle < 5 degrees, inserted 20 mm deep) with a 200 s time limit; L3 is throw-and-catch, with the dynamic time mode (meaning in [evaluation.md](../../../docs/evaluation.md)). The position tolerance is 20 mm at all three levels.

## Goals and scoring

<!-- generated:goals begin -->
**L1**: 2 goal variants (seed 0, test split)

- Variant 0 (`destination-0`): Pick up the water bottle with your left hand, pass it in mid-air to your right hand and stand it upright on the round woven coaster on your right. Hand it over above the table's centre line (within 5 cm of it), 34 to 49 cm in front of the arm bases, with the middle of the bottle 8 to 15 cm above the tabletop: both grippers hold it at once, then your left hand lets go. Do not jolt it (no sudden speed change above 0.15 m/s) and never let the two arms touch. On the coaster, the carry loop, which now points away from you, must point 30 degrees to your right of straight toward you, within 15 degrees. Done when the released bottle stands still for 1 s.
- Variant 1 (`destination-1`): Pick up the water bottle with your left hand, pass it in mid-air to your right hand and stand it upright on the round woven coaster on your right. Hand it over above the table's centre line (within 5 cm of it), 34 to 49 cm in front of the arm bases, with the middle of the bottle 8 to 15 cm above the tabletop: both grippers hold it at once, then your left hand lets go. Do not jolt it (no sudden speed change above 0.15 m/s) and never let the two arms touch. On the coaster, the carry loop, which now points away from you, must point 60 degrees to your right of straight toward you, within 15 degrees. Done when the released bottle stands still for 1 s.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `donor_pick` | 0.2 | `side_held` | — | — |
| `air_handoff` | 0.4 | `cooperation_event` | `donor_pick` | — |
| `receiver_place` | 0.4 | `f2_placed` | `air_handoff` | — |

Additional success conditions: none; quality metric: `f2_quality`; all variants share these checkpoints.

**L2**: 2 goal variants (seed 0, test split)

- Variant 0 (`destination-0`): Connect the two network switches with the 0.8 m flat cable whose other end is already plugged into the switch fixed flat on the table. Pick up the free RJ45 plug with your left hand and the switch standing on its edge with your right hand. With both held in the air at least 5 cm above the table, push the plug, latch lined up with the notch of the port, fully 20 mm into the third of the switch's 5 stacked ports, counted from the top as it stands now; keep that switch upright. The plug and switch may touch only each other and your grippers, the two arms must not touch, and both parts must still be held when the plug is fully seated.
- Variant 1 (`destination-1`): Connect the two network switches with the 0.8 m flat cable whose other end is already plugged into the switch fixed flat on the table. Pick up the free RJ45 plug with your left hand and the switch standing on its edge with your right hand. With both held in the air at least 5 cm above the table, push the plug, latch lined up with the notch of the port, fully 20 mm into the fourth of the switch's 5 stacked ports, counted from the top as it stands now; keep that switch upright. The plug and switch may touch only each other and your grippers, the two arms must not touch, and both parts must still be held when the plug is fully seated.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `plug_picked` | 0.15 | `side_held` | — | — |
| `socket_picked` | 0.15 | `side_held` | — | — |
| `aligned` | 0.2 | `insertion` | — | — |
| `mated` | 0.5 | `insertion` | — | — |

Additional success conditions: none; quality metric: `f2_quality`; all variants share these checkpoints.

**L3**: 2 goal variants (seed 0, test split)

- Variant 0 (`destination-0`): With your left hand, take the red ball out of the glass bowl on your left and throw it toward your right hand; catch it in mid-air with the right gripper and put it into the glass bowl on your right. The ball must fly free for at least 0.2 s and touch nothing but your right hand until it is in that bowl, and the two arms must never touch. Done when the released ball rests still within 2 cm of that bowl's centre for 1 s.
- Variant 1 (`destination-1`): With your left hand, take the red ball out of the glass bowl on your left and throw it toward your right hand; catch it in mid-air with the right gripper and put it into the glass bowl on your right. The ball must fly free for at least 0.2 s and touch nothing but your right hand until it is in that bowl, and the two arms must never touch. Done when the released ball rests still within 2 cm of that bowl's centre for 1 s. After that, move your right arm back to its starting pose, with the wrist within 3 cm of where it started.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `ball_released` | 0.2 | `cooperation_event` | — | — |
| `ball_caught` | 0.5 | `cooperation_event` | `ball_released` | — |
| `ball_in_bowl` | 0.3 | `f2_placed` | `ball_caught` | — |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `ball_released` | 0.2 | `cooperation_event` | — | — |
| `ball_caught` | 0.4 | `cooperation_event` | `ball_released` | — |
| `ball_in_bowl` | 0.25 | `f2_placed` | `ball_caught` | — |
| `right_home` | 0.15 | `arm_home` | `ball_in_bowl` | — |

Additional success conditions: none; quality metric: `f2_quality`.
<!-- generated:goals end -->

- The English instruction states all success conditions, with numbers taken from the scoring constants and level data (`HANDOFF_ZONE_*`, `HANDOFF_DV_MPS`, `IN_AIR_M`, `MIN_FLIGHT_S`, `PLACE_SETTLE_S` and `HOME_RADIUS_M` in `__init__.py`, `geometry.CAVITY_DEPTH`, `cable_length_m`, and the level position tolerance). The L1 yaw is written as "the direction toward the arm is offset 30 / 60 degrees toward the receiving side, tolerance 15 degrees", computed from the goal quaternion and changing with the left/right swap; the L2 port is written as an ordinal (`layout.ordinals`), counted from the top of the switch's current upright pose; L3 states on which side each of the two bowls lies.
- Goal variants: at L1 the final yaw of the carry loop on the coaster (210 or 240 degrees, tolerance 15 degrees); at L2 the third or fourth port from the top of the hand-held switch; at L3 either only putting the ball into the bowl, or putting it into the bowl and then returning the right arm to its start position (one more checkpoint, `right_home`, with the other weights reduced accordingly).
- `side_held`: the two fingers of the specified hand stably grip the object (L1 left hand holds the bottle; L2 holds the plug and the switch with the hands assigned by this episode's roles).
- `cooperation_event` reads the evidence of the `cooperation` mechanism:
  - `air_handoff`: with the bottle in the handover zone and unsupported by the table or other objects, it is first contacted by four fingers of both hands at once, and afterwards the sending hand no longer has two-finger contact while the receiving hand still does. Leaving the handover zone, touching the table or other objects, or both hands letting go restarts the count. Palm or wrist rubbing is recorded as `handoff_hand_contact` and does not count as external support.
  - `ball_released`: after the left hand has touched the ball, the ball has no contact with either hand or any other object and flies off toward -y at more than 0.05 m/s.
  - `ball_caught`: after at least 0.2 s of free flight, two fingers of the right hand touch the ball at the same time, with no contact on the way with the table, bowl or any other external object; the right palm blocking the ball first does not count. Touching anything other than the target bowl after the catch is judged a ground landing (`ball_ground_failure`), and a rebound cannot be counted as free flight again.
- `f2_placed`: the object is within 20 mm of the target (L1 also requires the carry-loop yaw error within 15 degrees), is not gripped, and has been still for 1 s continuously with no robot contact. The L3 target is the ball at rest at the centre of the target bowl; the bottom of the bowl is flat in the middle, so the ball centre can stop at most about 25 mm from the bowl centre (against the wall), and a ball beyond 20 mm does not count even though it is in the bowl.
- `insertion`: both parts are more than 50 mm above the table and held by the left and right hand respectively, the plug axis has lateral deviation < 1 mm and angle < 5 degrees, and there is no contact other than the fingers of the two hands and each other. `aligned` additionally requires the plug end face to be less than 10 mm from the port mouth, and `mated` requires an insertion depth of 80% (16 mm). The instruction says to join them "in the air in the handover zone", but scoring only checks that both parts are more than 50 mm above the table, not their position.
- `arm_home`: the right wrist (`link6`) is back within 30 mm of its initial position.
- Quality metric `f2_quality`: 0 when a self-collision occurs or the ball lands on the ground. At L1 it is the mean of a tolerance kernel of the placement error (tau = 20 mm) and a tolerance kernel (tau = 0.15 m/s) of the largest adjacent-substep velocity change |dv| of the bottle during the handover; at L2 it is the insertion depth ratio (0 when the conditions of `insertion` do not hold); at L3 it is a tolerance kernel of the ball-to-bowl-centre distance (tau = 20 mm).
- T3 has no additional success conditions, and the pass line keeps the default Q = 1. Success therefore also implies: no self-collision and the ball does not land on the ground; at L1 |dv| <= 0.15 m/s during the handover; at L2 the plug must be inserted all the way (20 mm), the 80% of `mated` counting only as progress.
- The `cooperation` mechanism also records the handover duration, the dwell time in the handover zone, the number of alignments (L2) and the flight time (L3); at L1/L3 these quantities are written into the report's `extra_metrics` together with the quality metric.
- The coupling forces of the L2 cable on the robot links also count as contacts: pressing on the cable too hard with the arm body triggers a protective stop, non-finger links touching it for more than 0.5 s are penalised, and pressing too hard with the hand is recorded as hand pressure and stops the episode after 1 s ([evaluation.md](../../../docs/evaluation.md)).

## Randomisation and splits

- At L1 the bottle and coaster are sampled independently, and the left/right sending and receiving hands are swapped at random. On the left the bottle has x in [0.32, 0.44] m, y in [0.47, 0.53] m, and the coaster x in [0.32, 0.42] m, y in [0.51, 0.59] m; on the right the bottle has x in [0.36, 0.44] m, y in [-0.41, -0.38] m, and the coaster x in [0.37, 0.47] m, y in [-0.48, -0.43] m. The front-to-back order of the two objects can flip and their spacing varies; it is not a rigid translation of the whole. The left and right work bands are set separately for the real-rig bases (left y 0.34, right y -0.27), keeping the objects non-overlapping, out of the opposite arm's reach and fully inside the top image.
- At L1 the handover point varies within +/-20/12 mm in x/y, and the yaw and return direction change with the roles. The instruction, the pick-up checkpoint and the handover contact history all read this episode's roles. At L2 the arm roles of holding the plug and the switch are swapped at random, and the two parts are sampled independently in the left/right work bands of the table above; the fixed switch keeps +/-10 mm perturbation per axis and switches sides with the roles, and the insertion point is perturbed by +/-20/12 mm per axis. At L3 the source bowl and target bowl keep +/-10 mm perturbation per axis and their original roles. Each object uses an independent random stream, and the actual positions are written into the scene configuration.
- At L2 the initial state and slack of the flexible cable are recomputed from the perturbed ends; at L3 the source ball moves with the source bowl. The same seed and variant rebuild the same initial state; the `--variant` of the run command still defaults to 0.
- Train/test: the bottle, plug, switch and red ball take different asset IDs by split (`f2-train-*`, `f2-test-*`) with identical geometry; the coaster and bowls belong to `fixture`. The two splits are effectively the same.

## Design notes

- **Grading**: a plain hand-over is placed only at L1; L2 and L3 can only be done with both hands exerting force at once. The L3 throw-and-catch places high demands on inference latency and closed-loop control.
- **Embracing handover (L1)**: the sending hand grips the upper part of the bottle body from its own base side (40 mm above the bottle centre) and the receiving hand grips the lower part from the other side (50 mm below the bottle centre), the two hands staggered vertically without crossing. The bottle yaw is -60 degrees when the left hand sends and +60 degrees when the right hand sends, so the sending hand can still follow a straight Cartesian path. With a larger yaw only joint-space paths are possible, and large wrist rotation makes the bottle slip. A 35 degree tilt is preferred for the receiving hand: flatter hands such as 50 or 65 degrees leave the palm resting on the bottle after release, which breaks the placement's stillness criterion.
- **Initial-state variation looked too small (L1)**: a +/-35 mm perturbation per axis around a fixed centre is not noticeable in the full-table image, so the two objects are now sampled separately in outer work bands with a 180 mm depth span, the left and right bands set separately for the measured bases; the relative depth span and an opposite-side reachability bound over all corners prevent falling back to a rigid translation or breaking the bimanual task.
- **Bimanual layout after calibration (L2/L3)**: once the measured base spacing shortened, the old left work band could be reached by the right arm, breaking the task constraint that the opposite arm cannot reach; the L2 left and right work bands are therefore set separately for the measured bases with all corners checked (later narrowed again for the top image), and the L3 source bowl centre moved to y = 0.53 m. Opposite-side unreachability is verified with the current URDF link lengths, object radii and the original scoring tolerances.
- **Objects leaving the top image (L1/L2)**: the real rig's top camera is centred at y of about 0.06 m, and the visible table spans y of about -0.56 to 0.69 m (narrower for taller objects); the old work bands (to y = -0.64 m on the right, 0.71 m on the left) let the coaster, bottle and switch reach the image edge, and the fixed switch at x = 0.62 m crossed the top edge of the image. Each work band now satisfies three conditions at once: the opposite arm still cannot reach it according to the URDF link-length upper bound, the object stays at least 20 px from the image edge at any yaw, and it is no more than 0.60 m from its own base. These are compatible only farther from the robot (larger x), so the work bands are narrower (bottle 12 x 6 cm on the left, 8 x 3 cm on the right); the L1 coaster is no wider than the L2 switch, so L2 has no less spatial variation than L1; the fixed switch moved to x = 0.54 m.
- **Plug trailing edge**: the finger pads extend forward of the TCP along the insertion direction (finger dimensions in [robot.md](../../../docs/robot.md)); gripped at the middle of the head, the fingers would hit the port face first and the head could not be inserted. The plug is therefore gripped at its trailing edge, with both pads covering exposed plastic and leaving clearance for the fully inserted switch. The plug's initial state is rotated an extra 180 degrees about the vertical axis so that the same grasp is reachable both at the pick-up location and at the insertion location (the wrist leans in opposite directions at the two places).
- **Cable drags the plug**: as the hand approaches, the cable drags the lighter plug and makes it creep on the table. At insertion the openings of the two parts face each other across the handover zone, with the port facing the hand holding the plug in this episode; the insertion point is sampled independently near (0.27, 0, 0.10). The slack of the cable bends toward the work area shared by both arms and is regenerated with the same length after a side swap. The left and right bases are calibrated separately, so a simple extra 180 degree rotation is not equivalent for reachability.
- **Switch rotates slowly in the fingers**: the contact centre of the pads lies behind the switch's centre of gravity, so gravity applies a continuous torque and the measured grip relation rotates about the closing axis by about 6 degrees over 40 s; contact centres on the same pair of large faces should therefore be aligned with the centre of gravity in the X direction, calibrated to the real centre of the published pads.
- **Fourth port**: for the same insertion point, the switch centre is 15.9 mm higher than for the third port, which puts the upper-rim grip beyond the wrist range, so a lower grip on the same pair of large housing faces is needed.
- **Throw-and-catch physics (L3)**: the ball is released at about 0.61 m/s, ramped up in steps because a single-step speed jump larger than about 0.15 m/s makes the gripped ball slip. Both hands are tilted, so gravity carries the ball out of the thrower's palm and into the gap between the two vertical finger plates of the catching hand. The V100 finger drive provides only about 0.5 N/mm per finger ([robot.md](../../../docs/robot.md)), so with a 7 N preload the commanded opening is about 14 mm smaller than the measured opening, and a release command takes a 0.15 s ramp before the ball is let go; the finger also lags its command by about 15 ms. The ball falls at about 1.8 m/s and about 11 degrees off vertical and crosses the finger plates in only about 20 ms; the gripper's clamping force grows slowly on closing, friction needs about 20 mm of travel to stop the ball, and the inner face of the finger plate is flat only within about 20 mm behind the fingertip, where the plate is 26 mm wide.
- **Release pose over the bowl (L3)**: the right base is farther from and lower than the target bowl (the bowl centre is 0.445 m horizontally from the right base), so a vertical top-down hand needs joint 5 beyond its limit; the hand is therefore tilted outward before release, with the closing direction horizontal and the finger plates vertical so that the open fingers do not cradle the ball from below.
- **Red ball (L3)**: analytic sphere collision, with a deviation of under 1 mm between the scanned shape and the sphere; with a convex hull, the pinched ball rolling over an edge would produce impulsive finger-force spikes. Preload is 7 N (the hand accelerates in 0.1 s velocity steps during the throw, so the ball is held by friction alone), gripped on a ring 6 mm above the equator: still within the friction cone, with the fingertip clear of the bowl wall.

## Assets and regeneration

| Asset | Generator |
|---|---|
| `tasks/f2/bottle-v1/`: water bottle (Sketchfab model by Berk Gedik, CC-BY-4.0), merged into a single mesh, collision as 8 convex revolved bands plus a convex hull of the carry loop | `scripts/assets/import-f2-bottle.py` |
| `tasks/f2/coaster-v1/`: coaster (Sketchfab model by eeelabvisual, CC-BY-4.0), collision as a uniform-thickness disc | `scripts/assets/import-f2-coaster.py` |
| `tasks/f2/plug-flat-v4/`, `tasks/f2/switch-v1/`: appearance and collision of the plug (IGES) and the GS105 (STEP); the cable cross-section parameters are in the `cable` entry of the plug manifest | first mesh with `scripts/assets/cad-to-json.cjs`, then run `scripts/assets/import-f2-connectors.py` |
| `tasks/f2/cable-pvc-v1/`: procedurally generated PVC cable-skin texture | `scripts/assets/prepare-f2-cable-materials.py` |
| `tasks/f2/red-ball-v1/`, `tasks/f2/glass-bowl-v1/`: reuse the red ball and glass bowl scans of M2, with collision refitted to 50 mm and 150 mm | `scripts/assets/prepare-f2-l3-props.py` |

- The cavity geometry is in `geometry.py` and is shared by visuals and physics; changing the cavity or the plug dimensions requires regenerating the appearance of the switch and plug and then publishing a new asset version ([assets.md](../../../docs/assets.md)).
- The cable's shape in the initial state and in reference images is generated by `cable_geometry.py` by arc length and is only illustrative; during physics runs the particles are never pulled back to this curve. Offline rendering rebuilds the cable body from measured cross-sections ([rendering.md](../../../docs/rendering.md)).
- The plug, switch, red ball and glass bowl come from user-supplied attachments, and their manifests all record "no licence supplied", so they are for internal use only ([assets.md](../../../docs/assets.md#provenance-and-licences)).
