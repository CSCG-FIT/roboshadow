# T2 Tea Making

An arm grips the stiff tag of a tea bag, puts the soft tea bag into a teacup, and then moves the cup onto a specified saucer. From L2 the cup is stored in a cabinet with a door, and at L3 a top-handled kettle must also pour about 60 mL of water into the cup. Abilities tested: multi-step long horizon (long_horizon), articulated-object manipulation (articulation) and soft-body manipulation (soft_body).

## Overview

- The three levels are a "heterogeneous prefix": each level sets out only the utensils it uses. L1 has the teacup and the tea bag hanger on the table; L2 stores the cup in a tea cabinet, so the door must be opened to take the cup and closed at the end; L3 adds a top-handled kettle holding 300 mL of water.
- The tea bag is a real soft body: a 189-node tetrahedral FEM bag, a 19-particle flexible string and a free rigid tag. The robot can only grip the tag by finger contact; entering the cup is judged on all the material points of the bag, and the tag position cannot stand in for the tea bag.
- The string-to-tag and string-to-bag connections are elastic links of finite stiffness, part of the tea bag model itself. Gripping, carrying, opening the door and pouring all rely on physical contact; there are no weld constraints and no object poses are rewritten.
- The L3 water is IISPH particles in the same Newton state as the XPBD tea bag, but there is no force between them: the tea bag feels no buoyancy or drag and absorbs no water.
- The English instruction states all success conditions: the saucer is described geometrically (see "Randomisation and splits" below); L2/L3 state that the door must be opened at least 80 degrees and closed to within 3 degrees; L3 states the water range, the spill limit and the kettle's upright angle. The numbers come from the scoring constants `DOOR_OPEN_DEG`, `DOOR_CLOSED_DEG` and `CUP_SETTLE_S` and the `water_*` fields of the goal. L1 gives gripping the two flat faces of the tag as a suggestion; the order at L2 and L3 is free.

## Scene and objects

| Object | Description |
|---|---|
| `cup` | Blue-and-white porcelain teacup (with handle): 92 x 73 x 43 mm, 120 g, capacity about 89 mL. At L1 it starts on the table at (0.33, 0.03) by default; at L2/L3 it sits on the 18 mm thick floor board of the tea cabinet at (0.47, 0) |
| `teabag` | Stiff tag: a 34 x 3 x 18 mm laminated polypropylene card (900 kg/m^3, about 1.65 g), its two bottom ends resting on the tops of the hanger's two posts, its centre 100 mm above the table |
| Tea bag (mechanism `soft_teabag`) | A 24 x 8 x 32 mm FEM bag (6 x 2 x 8 cells of 4 mm, E = 3 kPa, nu = 0.35, 700 kg/m^3) hanging in the hanger's small cup; a 52 mm string attached 9 mm below the tag centre, with a link force limit of 0.4 N. These material parameters are written in the scene's `soft_teabag` mechanism, and `soft_teabag.py` models the bag accordingly |
| `teabag_box` | Tea bag hanger (static): a small 64 mm diameter x 20 mm cup plus two 5 x 12 x 81 mm posts (x = +/-18 mm, 31 mm clear width between them). Default at (0.38, 0.17) at L1, and at (0.05, -0.14) at L2/L3 |
| `saucer_0`, `saucer_1` | Two saucers (static): 104 mm diameter x 15 mm; at L1 at (0.28, -0.31) and (0.39, -0.25), at L2/L3 at (0.28, -0.35) and (0.34, -0.25), mirrored with the left/right layout; the target is the cup foot settling into the saucer's central well |
| `tea_cabinet` (L2/L3) | Oak tea cabinet (static): 220 mm deep, 350 mm wide, 280 mm tall, 18 mm boards, 244 mm interior height; the front edge of the opening is at x = 0.41 m |
| `tea_door` (L2/L3) | Door panel 330 x 244 x 14 mm, 0.30 kg. The hinge is 9 mm in front of the cabinet opening; at L2 it is on the +/-y side following the left/right layout, at L3 on the +y side; the door opens outward toward the arm side, over a range of 0-110 degrees; the vertical handle is 280 mm from the hinge. A door latch applies a 0.15 N m closing torque in the last 5 degrees (`mechanisms.py`) |
| `kettle` (L3) | Top-handled kettle: 124 x 97 x 107 mm, body 0.10 kg (estimated), 384 mL capacity to the lid seat, filled with 300 mL of water; the handle crossbar is 87 x 12 x 11 mm, its centre 101.5 mm above the kettle bottom. Placed at (0.25, -0.50), spout toward +x |
| Water (mechanism `tea_water`, L3) | IISPH (density and viscosity from `sph_density` and `sph_viscosity`; the water shell is frictionless, and the table, cup and saucer use their own friction coefficients), 3 mm sampling spacing, about 10,500 samples for 300 mL; the millilitres in the kettle, in the cup, in transit and spilled are counted separately from the kettle and cup cavity profiles |

- The collision shapes of the cup, saucer and kettle are separately authored convex approximations. The cup consists of a solid base, hollow wall sectors and an open handle, and the same collision bodies act on the robot, tag, tea bag and water; the kettle's rigid contact uses solid convex blocks, and the water only contacts a separate hollow kettle-shell triangle mesh.
- The cup and kettle cavity profiles (`[z, r_in, r_out]`) are used for the in-cup judgement, for water accounting and for initialising the pour.
- T2 does not use a shared physics tier: rigid bodies are solved by MuJoCo, the tea bag and string by XPBD, in the same Newton state (`mujoco_xpbd` at L1/L2, `mujoco_xpbd_sph` at L3). All three levels use a 0.5 ms substep with one CUDA graph per substep, and arm actions use linear interpolation (see [task-config.md](../../../docs/task-config.md)).
- Both arms use the workbench's real-rig V100 model (fingertip 0.4 mm in front of the TCP, [robot.md](../../../docs/robot.md#collision-model)); the V100 drive comes from `real-rig.json`.
- The full finger-pad outline uses convex-mesh collision; native contacts at L1/L2 enable `mujoco_enable_multiccd`, so a planar geometry pair can produce up to four contact points, representing the area and moment support of a real contact patch. With single-point contacts, the tag could keep two-finger pressure yet roll quickly and slide down in the hand, and cup carrying would also drift. L3 still generates rigid contacts with Newton and does not switch backend.
- All layout parameters are in [task.yaml](task.yaml); the expanded initial scenes are in [scenes/](scenes/).
- At L2/L3 the tea bag hanger sits at x = 0.05 m along +x in front of the arm; the tag, hanger and soft tea bag initial states are generated together with fixed relative positions. The cabinet opening and the cup inside it are shifted 30 mm along +x so that the outward-opening door does not occupy the approach space in front of the arm; the cup stays 60 mm behind the opening, standing on the floor board. The door size, hinge, scoring and time limits are the same at all levels, and the L1 layout has no cabinet.

## Levels

<!-- generated:levels begin -->
| Level | Name | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|---|
| L1 | Tea bag into the cup, serve the cup | 15 mm | 11.5° | 200 s | 160 s | static | 0.5 ms | 0.5 |
| L2 | Take the cup from the cabinet, close the door | 15 mm | 11.5° | 630 s | 504 s | static | 0.5 ms | 0.5 |
| L3 | Pour a measured amount of water | 15 mm | 11.5° | 770 s | 616 s | dynamic | 0.5 ms | 0.5 |
<!-- generated:levels end -->

Difficulty ladder: L1 tests only the pick-and-place of a small soft object and serving the cup; L2 adds articulated manipulation, opening the cabinet door, taking the cup out of a 244 mm tall cabinet, and closing the door at the end; L3 adds metered pouring, with the dynamic time mode (meaning in [evaluation.md](../../../docs/evaluation.md)). The position tolerance is 15 mm at all three levels. L1/L2 use MuJoCo's native rigid contacts (`mujoco_native_contacts: true`), while L3's rigid contacts are produced by Newton's collision pipeline; the L3 water uses IISPH with a 0.5 ms fluid step and a fixed 6 Jacobi iterations.

## Goals and scoring

<!-- generated:goals begin -->
**L1**: 2 goal variants (seed 0, test split)

- Variant 0 (`saucer-0`): Put the tea bag into the blue-and-white teacup on the table, then move the cup onto one of the two saucers on your right: the one nearer to you (and farther out to the side). Pick the bag up only by its small stiff tag, which rests on the two posts of the wooden stand, lower the bag into the cup and release the tag; a horizontal pinch on the two flat faces of the tag works well. Done when the whole bag is inside the cup, the tag is released and the cup stands in that saucer's well, untouched, for 1 s.
- Variant 1 (`saucer-1`): Put the tea bag into the blue-and-white teacup on the table, then move the cup onto one of the two saucers on your right: the one farther from you (and closer to the middle of the table). Pick the bag up only by its small stiff tag, which rests on the two posts of the wooden stand, lower the bag into the cup and release the tag; a horizontal pinch on the two flat faces of the tag works well. Done when the whole bag is inside the cup, the tag is released and the cup stands in that saucer's well, untouched, for 1 s.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `teabag_grasped` | 0.2 | `held` | — | — |
| `teabag_in_cup` | 0.5 | `bag_inside` | `teabag_grasped` | — |
| `cup_on_saucer` | 0.3 | `cup_served` | `teabag_in_cup` | — |

Additional success conditions: `bag_inside`, `cup_served`; quality metric: `tea_quality`; all variants share these checkpoints.

**L2**: 2 goal variants (seed 0, test split)

- Variant 0 (`saucer-0`): Make a cup of tea. The blue-and-white teacup is inside the wooden tea cabinet in front of you: swing the cabinet door open by at least 80 degrees, then take the cup out. Put the tea bag into the cup by holding only its small stiff tag, which rests on the posts of the wooden stand, and release the tag once the bag is inside. Move the cup onto one of the two saucers on your left: the one nearer to you (and farther out to the side). Then close the door to within 3 degrees. Done when the bag is in the cup, the cup stands untouched in that saucer's well for 1 s and the door is closed.
- Variant 1 (`saucer-1`): Make a cup of tea. The blue-and-white teacup is inside the wooden tea cabinet in front of you: swing the cabinet door open by at least 80 degrees, then take the cup out. Put the tea bag into the cup by holding only its small stiff tag, which rests on the posts of the wooden stand, and release the tag once the bag is inside. Move the cup onto one of the two saucers on your left: the one farther from you (and closer to the middle of the table). Then close the door to within 3 degrees. Done when the bag is in the cup, the cup stands untouched in that saucer's well for 1 s and the door is closed.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `door_opened` | 0.1 | `tea_door` | — | — |
| `cup_retrieved` | 0.2 | `held` | `door_opened` | — |
| `teabag_in_cup` | 0.3 | `bag_inside` | `cup_retrieved` | — |
| `cup_on_saucer` | 0.2 | `cup_served` | `teabag_in_cup` | — |
| `door_closed` | 0.2 | `tea_door` | `door_opened` | judged at the end only |

Additional success conditions: `bag_inside`, `cup_served`, `tea_door`; quality metric: `tea_quality`; all variants share these checkpoints.

**L3**: 2 goal variants (seed 0, test split)

- Variant 0 (`saucer-0`): Make a cup of tea. Swing the wooden tea cabinet door open by at least 80 degrees and take out the blue-and-white teacup. Put the tea bag in by holding only its small stiff tag on the wooden stand, then release the tag. With the small metal kettle that has a handle on top, pour 60 mL of water (51 to 69 mL) into the cup, spilling at most 3 mL, and bring the kettle back to within 10 degrees of upright. Move the cup onto one of the two saucers on your right, the one nearer to you (and farther out to the side), and close the door to within 3 degrees. All of this must hold at once, with the cup standing untouched for 1 s.
- Variant 1 (`saucer-1`): Make a cup of tea. Swing the wooden tea cabinet door open by at least 80 degrees and take out the blue-and-white teacup. Put the tea bag in by holding only its small stiff tag on the wooden stand, then release the tag. With the small metal kettle that has a handle on top, pour 60 mL of water (51 to 69 mL) into the cup, spilling at most 3 mL, and bring the kettle back to within 10 degrees of upright. Move the cup onto one of the two saucers on your right, the one farther from you (and closer to the middle of the table), and close the door to within 3 degrees. All of this must hold at once, with the cup standing untouched for 1 s.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `door_opened` | 0.05 | `tea_door` | — | — |
| `cup_retrieved` | 0.15 | `held` | `door_opened` | — |
| `teabag_in_cup` | 0.2 | `bag_inside` | `cup_retrieved` | — |
| `cup_on_saucer` | 0.15 | `cup_served` | `teabag_in_cup` | — |
| `door_closed` | 0.15 | `tea_door` | `door_opened` | judged at the end only |
| `water_level_ok` | 0.3 | `water_level` | — | — |

Additional success conditions: `bag_inside`, `cup_served`, `tea_door`, `water_level`, `water_spill`; quality metric: `tea_quality`; all variants share these checkpoints.
<!-- generated:goals end -->

- The two goal variants differ only in which saucer the cup goes to. Getting the tea bag into the cup has the largest weight (L1 0.5, L2 0.3), and L3 gives the 0.3 to the water amount. `door_closed` is judged only after all other checkpoints are achieved or failed (or at timeout), and requires `door_opened` as a prerequisite: the cabinet door starts closed, so never having opened it scores nothing.
- `held` (`teabag_grasped`, `cup_retrieved`): the two fingers of one hand stably grip the tag or the teacup.
- `bag_inside`: all 189 material points of the bag lie inside the measured cup cavity (between the top of the profile and the rim plane, the inner radius of the top row is used), and the tag is not being gripped; the tag itself need not be inside the cup.
- `cup_served`: the cup is within the level's position tolerance (15 mm) of the target and has been still for 1 s continuously, with no robot contact.
- The tag's goal position is directly above the cup's **initial** position (116 mm above the table) and is used only for drawing reference images, where the tag hangs where the cup originally was (at the cabinet at L2/L3); scoring does not use it.
- `tea_door`: when opening, whether the door's historical maximum angle has reached 80 degrees; closing requires the angle to be at most 3 degrees.
- `water_level`: the water in the cup is within 60 mL +/-15%, and the kettle has been returned to within 10 degrees of upright. No water flows after it is upright, so the amount at that moment is the final value; the kettle need not be put back where it was. `water_spill`: the spilled amount does not exceed 1% of the total water (3 mL); water that has left both containers and fallen below 20 mm above the table counts as spilled.
- Quality metric `tea_quality`: at L1/L2 a tolerance kernel of the cup-to-target distance (tau = 15 mm), with the default pass line Q = 1, equivalent to `cup_served`; at L3 a tolerance kernel of the relative water error (tau = 15%) times (1 - spill fraction), with a pass line of 0. Spills only reduce Q and Score proportionally; whether the task succeeds is decided by `water_spill`, so a single splashed sample does not turn a good pour into a failure.
- Success is declared and the episode ends the moment all conditions hold. At L3 this is usually during the pour-back, at the instant the kettle rotates back within 10 degrees, when it may still be in the hand.
- The coupling forces of the tea bag and string on the robot links also count as contacts: pressing too hard with the arm body triggers a protective stop, non-finger links touching for more than 0.5 s are penalised, and pressing too hard with the hand is recorded as hand pressure and stops the episode after 1 s ([evaluation.md](../../../docs/evaluation.md)).

## Randomisation and splits

- At L1 the tea bag hanger and the saucers are randomly swapped left and right; the cup, hanger, tag and soft-body initial states are generated for the new layout, with position perturbation of up to +/-15 mm per axis. At L1 the tag is approached from the side at a level or shallow 5-10 degree tilt from horizontal and gripped on both faces, with the bag hanging naturally; grasping still relies on physical contact.
- The 3 mm stiff tag uses direct contact references and six-dimensional friction: the original four-dimensional contact only constrains sliding and normal spin, and the pull of the string would make the light tag swing rapidly about the pad's tangential axis. Six-dimensional contact lets the finger pad resist this rolling with 6 mm of pad rolling friction (`robot_contact.finger_rolling_friction`); the tag itself keeps the default 0.1 mm, so it is not propped up by rolling friction when hung on the posts or lying on the table (see "Rolling friction" in [architecture.md](../../../docs/architecture.md)).
- The L1 native contact buffer reserves 4096 candidates and 32768 constraint rows, covering up to six rows per contact plus joint constraints. The earlier 2048-candidate, 8192-row configuration triggered a CUDA out-of-bounds access repeatedly when releasing the cup in the mirrored layout.
- At L2 the sides of the tea bag hanger, the operating table and the saucers are randomly swapped left and right; the cup, hanger, table and saucers are each perturbed independently by +/-15 mm per axis, with the cabinet kept centred, and the door hinge, opening direction and door latch switch sides in the same closed local frame; both sides of the cup rim offer grasp points. At L3 the cup, tea bag hanger, two saucers and kettle keep +/-5 mm perturbation and a fixed table. The linked tag, soft tea bag and string are initialised with the hanger, and the water with its containers.
- Each kind of object uses an independent random stream, and the sampled results are written into the scene configuration. The goal follows the actual saucer; the same seed and variant rebuild the same initial state. The `--variant` of the run command still defaults to 0.
- Goal variants: two per level, serving the cup to `saucer_0` or `saucer_1`. The instruction describes them by `layout.saucer_names`: `saucer_0` is always the one nearer the arm and farther from the table centreline, `saucer_1` is farther and closer to the centreline; this relation is preserved under left/right mirroring, whereas ordering by left/right would flip, so left/right labels are not used (`tests/tasks/test_t2_teaware.py` checks 16 seeds per level). The instruction also says on which side the two saucers lie.
- Train/test: the cup, tag and kettle take different asset IDs by split (`f1-train-*`, `f1-test-*`) with identical geometry, and the other objects belong to `fixture`, so the two splits are effectively the same.

## Design notes

- **Grip the stiff tag, not the tea bag**: the bag is soft and small, and a gripper closing directly on it has no reliable grasp window. At L1 the tag is approached from the side at a level or shallow 5-10 degree tilt and gripped on its 3 mm thick faces; at L2/L3 the 3 mm faces are preferred, with the fingertip 4.5 mm below the tag centre so the pad extending upward covers the large face. A shallow grip point 4.5 mm above slipped during carrying, so a brief hover is not treated as stable carrying. The tag has no scoring orientation requirement, and carrying and placing keep the measured orientation without rotating the thin card.
- **Tag grasp geometry**: the finger pad extends upward from the fingertip, clearing the posts below the two ends of the tag ([robot.md](../../../docs/robot.md)). The tag standing on the posts slowly rolls in its own plane, so candidate grasps allow a tilted closing direction (`grasp_closing_max_z = 0.5`) and the torsional friction is 0.02; at 0.003 the tag rotated by about 20 degrees while the door was opened and closed at L2. Collision-free open fingers are not enough: a tilted tag's central grasp point makes a finger hit a post when closed to about 45-20 mm, pressing on only one side, so the full closing stroke matters. The pre-grasp distance is 30 mm: at 45 mm the right arm cannot reach the L2/L3 hanger.
- **Hanger and string**: the posts' clear width of 31 mm is wider than the 24 mm bag, so the initial bag is not pinched by the posts. Each end of the tag rests only 1.5 mm on a post top; during door operation at L2/L3 the tag creeps slowly along its width, and past the overlap one end slips off its post, the tag tilting about the other post and sinking a few millimetres. The string's rest nodes are written in the scene and are not recomputed from the tag pose. At L2/L3 the hanger, tag and soft-body initial state are placed together at (0.05, -0.14), outside the door's sweep and clear of the forearm path of the right arm reaching into the cabinet; at (0.14, -0.14) the arm sweeps the hanging bag off. The bag stays below the 83 mm high post tops after a general 35 mm lift, but lifting it entirely vertically over the post tops would exceed the wrist joint limits; the bag's material points, not the rigid tag height, determine whether the soft body has cleared the hanger.
- **Height of the tea bag over the cup**: the tag centre is placed 6 + 32 + 52 + 9 mm above the cup floor (clearance from the cup floor + bag height + string length + string end to tag centre), so the bag hangs about 6 mm above the cup floor when released.
- **Door and handle**: the door's full arc is beyond what a single grasp covers (wrist travel is insufficient), and a single grasp has slipped at about 43 degrees. The vertical handle can be pulled by gripping its front and back faces, so the swing load falls on the pad normal; beyond that the 14 mm thick door panel's top edge can be pinched from above, because past about 45 degrees the door's outer surface sweeps into the arm holding the handle.
- **Why a top-handled kettle**: gripping a side handle with one hand puts the whole kettle's water moment on the torsional friction of the finger pads, which is far from enough; a thin tall handleless cup needs a large tilt before water comes out and the water overflows beside the spout. A top-handled kettle is gripped by the crossbar from above, with the kettle hanging below the grip point; filled to 300 mL it pours at a small tilt, so the torque the pads must carry is small. The spout points toward +x (away from the arm): pouring toward -x puts the wrist in the singular region at about 28 degrees.
- **Crossbar grip**: with default soft contact, a 7 cm lift made the crossbar ratchet 11 mm through the pads. The crossbar now uses a hard contact reference `mujoco_solref [0.005, 1]`, friction 1.0, torsional friction 0.02 and a 9.5 N preload, with the fingertip 22 mm below the bar centre.
- **Rigid contact capacity**: at L3 during cup carrying, 2049-2708 Newton rigid contacts arise, more than the former 2048 MuJoCo-Warp slots, with truncation reported continuously and the resting kettle later sinking and popping off the table; L3 contact capacity is therefore 4096. Fluid contacts have their own separate capacity, so a rigid-contact overflow must not be mistaken for a need to relax the water parameters. L2 uses the same MuJoCo native multi-point convex contacts as L1 (still `mujoco_xpbd`, 0.5 ms substep, soft body and string advanced by XPBD) because Newton's single-point rigid contacts cannot hold the contact area of a thin card on a full finger face, and cup-wall contact forces jump when placing the cup (58.49 N was once measured); both levels use a contact budget of 4096 and a constraint budget of 32768. The 50 N protective threshold and the scoring are unchanged.
- **IISPH and CUDA graph**: the implicit pressure of IISPH keeps the density error within 0.1% at a 0.5 ms fluid step (WCSPH needs 0.05 ms). A fixed 6 Jacobi iterations (3 already converge in pouring tests) removes host readback, so the water and the tea bag can go into each substep's CUDA graph together; without a graph, the tea bag costs about 600 kernel launches per 0.5 ms substep, the bulk of the wall-clock time. The water's hash grid is rebuilt by the host before each replay.
- **Pour-back**: during pouring, the kettle creeps about the pad normal and lags the tool, and water may keep flowing as the kettle rotates back, so pouring stops early by about 1.5 s according to the measured flow rate.

## Assets and regeneration

The L3 capture camera and offline review share a transparent water material with refractive index 1.333 and transmission 1, keeping refraction and reflection of the water surface; the parameters are in the L3 `water_material` of `task.yaml`. The water surface is still reconstructed from the same frame's measured SPH sample points.

| Asset | Generator |
|---|---|
| `tasks/f1/teaware-v1/`: appearance, collision, cavity profiles and mass of the teacup and saucer (Sketchfab tea set by Sami Ullah, CC-BY-4.0); the teapot file in it is not used in the scene | `scripts/assets/import-f1-teaware.py` |
| `tasks/f1/kettle-v1/`: appearance, rigid convex blocks, water shell, profile, spout and crossbar of the kettle (Sketchfab "Soviet Kettle" by Ivapaland, CC-BY-4.0; scaled 0.07, handle raised, spout widened) | `scripts/assets/import-f1-kettle.py` (source model `tasks/f1/soviet_kettle.glb`) |
| `tasks/f1/teabag-v2/tag.glb`: a printed card with the same size as the tag; tea bag filter-paper texture | `scripts/assets/prepare-f1-teabag.py` |
| `tasks/f1/teabag-v2/holder.glb`: walnut hanger appearance | `scripts/assets/prepare-f1-holder.py` |
| `tasks/f1/cabinet-v1/`: appearance of the oak tea cabinet and the framed-panel door | `scripts/assets/prepare-f1-cabinet.py` |

- The appearance of the tag, hanger, cabinet and door lies inside their collision bodies and only affects rendering; their collision boxes, hinges and door latch are written in `__init__.py` and `mechanisms.py`. Changing a size means changing both the collision in the code and the appearance in the corresponding generator, and then publishing a new asset version ([assets.md](../../../docs/assets.md)).
- The tea bag appearance (`teabag_visual.py`) is embedded in the FEM rest mesh with trilinear weights, follows only the measured nodes and takes no part in the physics; in camera images the tea bag, staple and string are monochrome meshes.
- Offline review uses `python -m sim_exam review t2 <episode directory> --output <new directory>`, which reconstructs the tea bag and string from the measured nodes; the water surface is visible in the policy's `observed/` camera videos ([rendering.md](../../../docs/rendering.md)).
