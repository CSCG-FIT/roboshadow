# Robot and Workbench: Dual Piper, Cameras, Controller and Collision Model

All tasks share one dual-Piper workbench: the real rig used for the real recordings R2-R9 (V100 grippers, recorded bases, top camera and tabletop; see "Real rig" below). This document describes its geometry, cameras, the Piper arm itself, the controller, reachability, graspability rules, the collision model and appearance. The code is in `station.py`, `cameras.py`, `control.py`, `physics.py` and `station_appearance.py` under `sim_exam/core/`; the real-rig record is [real-rig.json](../sim_exam/core/real-rig.json) (asset releases are covered in [assets.md](assets.md)). The policy observation and action interface, scoring and protective stops are in [evaluation.md](evaluation.md).

## Coordinate frames

- The world frame is the workbench frame: X forward (from the robots toward the far end of the table), Y left, Z up, in metres, with quaternions in `xyzw` order.
- The world frame is the recorded world frame: the recorded left arm base is at (-0.1, +0.34, 0.036) m, and the right arm, top camera and tabletop all take recorded values; benchmark tasks align the two arm bases (see "Workbench" below). z = 0 is **not** the tabletop: the table top surface is at z = 0.041763 m (`TABLE_TOP_Z`), 6-10 mm above the arm base origins.
- Camera frames use the OpenCV convention: x right, y down, z forward along the optical axis (`scene.camera_pose`).
- The workbench is identical for all tasks and tasks only add objects on top; the scene snapshot records only the number of workbench objects.

## Workbench

`add_station` (`core/station.py`) places the following static collision bodies according to [station-layout.json](../sim_exam/core/station-layout.json) and the real-rig record:

| Object | Size x × y × z (m) | Centre (m) | Notes |
|---|---|---|---|
| `table` | 1.2 × 1.6 × 0.036 | (0.435, 0.036783, 0.023763) | Top surface z = 0.041763 (fitted to the recording); x from -0.165 to 1.035, y centred on the midpoint of the arm bases and 1.6 m wide (-0.763 to 0.837) |
| `mount_plate` | 0.12 × 0.72 × 0.008 | (-0.08878, 0.036783, 0.045763) | The 8 mm mounting plate from the original CAD, on the tabletop, centred on the recorded midpoint of the two arms |
| `column` | 0.03 × 0.03 × 0.85 | (-0.15078, 0.036783, 0.476763) | The original CAD column, 62 mm behind the midpoint of the arms |
| `floor` | 4.0 × 4.0 × 0.08 | (0.25, 0, -0.89) | Floor, top surface z = -0.85; collision body only, invisible to cameras (`visible: false`) |

- The tabletop, plate and column use box collision bodies. The MuJoCo-family backend welds static bodies to the world and the XPBD backend treats them as kinematic; collisions between static bodies are filtered out.
- The recorded arm base origins are 6-10 mm below the fitted tabletop, so the constructed mount (from plate to base) was removed; the base, tabletop and plate are in static-static contact and do not take part in collision. The relative height of recorded bases and tabletop comes from the delivery package: R2-R9 replay the recorded joint commands in this geometry and objects are still picked up and put down.
- The floor is below anything the arms or any task object can reach, and only catches objects falling off the table, spilled water and soft bodies. Without it, an object that left the table would fall freely and after about 45 s its position or velocity would exceed the solver's divergence limits (1e4 m, 1e3 m/s, 1e3 rad/s) and the episode would end with `SimulationDivergedError`, whereas a drop is already decided when the object leaves the table (S1). The floor is in no camera image or offline render. Its height is not a measurement: the feet of the appearance-only table frame are at z = -0.7555 m, 9.5 cm above the floor.
- The top-camera housing and its rigid bracket have collision bodies; the column base, cables, table frame and the curtains around and above the station are appearance only and have no collision bodies (see "Appearance").
- The workbench has no monitor. The position of the monitor that used to sit behind the column was an estimate, never measured, only about 11 cm from the base, and the collisions it penalised may not exist on the real rig; it was removed (collision body and appearance). To compare with the real rig, measure the actual position first and add it back. All tasks share the workbench, so removing it changed every scene's `scene_hash`.

The two arms:

| | `left` | `right` |
|---|---|---|
| Base origin (benchmark tasks) | (-0.08878, +0.34, 0.034107) | (-0.08878, -0.266434, 0.034107) |
| Base orientation (benchmark tasks) | Level, no yaw | Same |
| Recorded base (R1-R9 use their own recordings) | (-0.1, +0.34, 0.036), xyz Euler angles (0.368°, -0.361°, 0°) | (-0.07756, -0.266434, 0.032214), xyz Euler angles (-0.255°, -0.424°, 1.501°) |
| Initial joints `joint1`-`joint6` | `[0, 0.5, -0.7, 0, 0.4, 0]` rad | Same |
| Initial gripper opening | 0.07 m | Same |

- On the real rig the arms are one in front of the other with the right arm turned slightly left -> the recorded right base is 22.4 mm further forward, 3.8 mm lower and yawed 1.5° relative to the left base, and with identical initial joint angles the right TCP is 24 mm further forward than the left TCP -> benchmark tasks align the two arm bases (`station.aligned_bases`): x and height take the mean of the two (x = -0.08878 m, 7.66 mm below the tabletop), y keeps the recorded values (spacing about 0.606 m), and the orientation is level with no yaw; R1-R9 use their own recorded bases and stay comparable with real footage (all benchmark tasks).
- In the initial configuration the left TCP is at (0.1415, 0.341201, 0.392885) and the right TCP at (0.143785, -0.259478, 0.397924) m; the remaining 2-5 mm difference comes from the joint calibration offsets in the right arm's URDF.
- The level parameter `initial_arm_joints` can change the initial joints and the scene's `joint_limits` can tighten joint limits; no task currently uses either.
- An imported scene can give the eight joint positions separately in `joints` and eight initial velocities in `joint_velocities`. The initial positions of the two fingers keep their own values, and `gripper_opening` is the difference of their openings; the measured initial state is not overridden by a symmetric +/-opening/2.
- Both arms use the real rig's V100 model, see "Real rig".

## Cameras

| | `top` | `left` / `right` |
|---|---|---|
| Mounting | Fixed. Optical centre at (-0.062405, 0.055328, 0.874629) m (recorded). Benchmark tasks: image horizontal along -Y, optical axis 18.25° from straight down, hitting the tabletop at (0.212233, 0.055328, 0.041763) m; R1-R9 use the recorded orientation (18.16° from vertical, hitting the tabletop at (0.210754, 0.062941, 0.041763) m) | Wrist. Each uses a `flange_from_camera` fitted to the finger outline and fixed to the corresponding `link6`; every capture follows the measured link pose |
| Resolution | 1280 × 720 | 1280 × 720 |
| Intrinsics (px) | fx = 909.8035, fy = 907.7196, cx = 650.8605, cy = 375.8107 (recorded; shared by R1-R9 and benchmark tasks) | Left: 915.6442 / 914.3245 / 644.3761 / 377.3967; right: 909.0930 / 907.2072 / 653.8098 / 375.6757 (fx / fy / cx / cy) |
| Data | RGB + depth | RGB |

- The source is the real-rig record [real-rig.json](../sim_exam/core/real-rig.json): the top camera takes the recorded pose shared by R2-R9 (the optical camera of the delivered MJCF), and the wrist cameras take the mount fitted to the finger outline in [real-replay-cameras.json](../sim_exam/tasks/common/real-replay-cameras.json). The intrinsics equal the measured intrinsics in [camera-calibration.json](../sim_exam/core/camera-calibration.json), and all three cameras' distortion coefficients are 0.
- R1-R9 do not use this table: their bases, joint chain, finger length (TCP 142.3 mm) and three cameras (1920 × 1080, with distortion) come from real-rig calibration v4, see [real-replay.md](real-replay.md#real-rig-calibration).
- All tasks use this working-camera placement, intrinsics and wrist mount transform; the top camera is not moved per task. Task reference renders and offline review views can be set independently.
- The benchmark top image was tilted to the right -> the recorded top camera is rotated about 2.3° about the vertical axis relative to the workbench coordinates, with the optical axis pitched forward 18.16°; R1-R9's mounting plate is registered to the real photographs with a 2.56° yaw, so it looks straight in their images, whereas the benchmark plate is placed straight from CAD -> benchmark tasks keep the recorded optical centre, principal point, D435 focal length and housing (including the collision body) and change only the orientation to level with an 18.25° forward pitch (`top_camera` in `station-layout.json`, `station.level_top_view`). The pitch was chosen against the old workbench's top camera ([camera-calibration.json](../sim_exam/core/camera-calibration.json)): nine reference points (both arm bases, the grippers, the front edge of the plate, and points 0.05-0.65 m along the tabletop centre line) differ on average by 7.3 px and at most 13.8 px from the old view after projection (63 px / 111 px with a 21° pitch and focal length × 0.85); at 18° the difference would be smaller (5.6 px / 9.5 px), but P4's step card would extend above the top edge of the image, and the extra 0.25° of pitch keeps it 12 px from the top edge. Other far objects (S1's board, the tops of S3/S4's shelves) may touch the top edge of the image. P4's step card and S4's menu are placed facing the top camera, with a yaw of -90°. R1-R9 keep the recorded orientation and intrinsics so they can be compared with real footage.
- The left wrist optical centre relative to the flange is (-0.072102, 0.005290, 0.032387) m and the right is (-0.073843, 0.000894, 0.032291) m. The two rotation matrices are used independently, without shared mount parameters.
- The three serial numbers are `261722070761` (top), `262722074859` (left wrist) and `262722072080` (right wrist). The metadata is `extrinsics_status: recorded`.
- The three cameras carry the `camera_response` of `station-layout.json` (fixed white balance and locked exposure, shared by R1-R9; fitting and errors in [rendering.md](rendering.md)); `real-rig.json` records only the real rig and carries no response.
- The benchmark image was left-right asymmetric: the tabletop centre is at y = 0, but the midpoint of the arm bases, the plate and the column are at y = 0.0368 m -> the tabletop was placed by CAD estimate and not centred on the real bases -> the table y is now the midpoint of the two arm base y values (`table.x_m` in `station-layout.json` plus the midpoint in `station.add_station`), and the table-frame appearance moves with it; R1-R9 keep their own recorded tabletop (all benchmark tasks).
- `camera-calibration.json` still keeps the earlier hand-eye calibration; the meshes of the wrist housing, bracket and cable are modelled at its mount, and `add_station_appearance` moves appearance and collision bodies together to the fitted mount using "fitted mount × inverse of calibrated mount".
- Comparisons with real frames must use the measured joint angles of the same frame; the simulator's default initial joint angles differ from the teleoperation start pose. The top horizontal/vertical field of view is about 70.2°/43.3°; 1280×720 and 1920×1080 use the same normalised projection. A gripper that looks larger when an arm is close to the lens does not mean the field of view changed.
- The decorative top cable was once routed along the old optical centre and ended up in front of the new one -> the 10 cm default near clip had hidden this appearance error -> the cable is now routed behind the optical centre and the Vulkan primary-ray near clip is set to 1 mm, keeping near grippers and workbench geometry.
- All three D435i are positioned by the RGB optical centre and keep the nominal optical-centre-to-housing offset of the [official RealSense URDF](https://github.com/realsenseai/realsense-ros/blob/ros2-master/realsense2_description/urdf/_d435.urdf.xacro); the coloured mesh comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/realsense_d435i), Apache-2.0, nominal outline 90×25×25 mm. The optical centre is not the housing centre, and the calibrated optical centre must not be moved to suit the bracket's appearance; tests check both the housing transform and the flange-to-optical-centre closed loop.
- The wrist housing, black base plate, central connector and wrist mounting pad are bound to `link6`'s measured motion. The connectors are built from D435 photographs and lack measured dimensions, so they are not considered a mechanical measurement. The housing and each rigid connector use separate conservative boxes so that the bracket gaps are not blocked as a whole; the physics backend reads the same `robot.collision_additions`, and the other arm's camera is also an obstacle. These shapes only add collision volume, have density 0, keep the original URDF inertia, and do not model the unmeasured camera/bracket mass.
- A camera brushed against a cabinet door but the contact was allowed -> the camera and bracket originally had only visual meshes, which a URDF collision check cannot see -> the asset generator outputs per-block collision bodies used by physics; cables are split into separate visual meshes and are not part of collision (T2).
- The column, plate and column base have the original CAD dimensions; the connectors and cable routing are constructed approximations, with the sources recorded in `station-layout.json` and the asset's `station/appearance/rig-manifest.json`.
- Rendering: default RGB uses Renderer_offline's Vulkan PBR and DLSS, with measured poses passed through CUDA-Vulkan interop. A separate CUDA geometry sensor outputs shape IDs and metric depth along the optical axis, with 0 meaning no hit (details in [rendering.md](rendering.md)).
- The goal reference render is not from a working camera and never enters the policy observation: it is a 512 × 512 orthographic projection (default field of view 0.48 m wide) drawn on the CPU showing only goal objects (`core/render.py`), used to generate tabletop card images and for review; the default viewpoint is (0.9, -0.62, 0.65) looking at (0.4, 0, 0.06). A reference view must differ from the working cameras by more than 30°, see [evaluation.md](evaluation.md#anti-shortcut-constraints).

## Piper arms (real rig)

The arms are the real rig's Piper with V100 grippers; the model comes from the R2-R9 import of the delivery package `mujoco_replays_9tasks_20261021` (`tasks/r4/real-replay-v1/robot/{left,right}.urdf`). `scripts/assets/export-real-rig.py` writes them, together with bases, cameras, actuation, joint damping, gravity compensation and contact materials, into [real-rig.json](../sim_exam/core/real-rig.json) and checks that the eight recordings R2-R9 used the same rig. Joint names are the same as in the shared Piper, six revolute joints plus two prismatic fingers:

| Joint | Role | Limits | Velocity limit | Drive kp / kd | Force / torque limit |
|---|---|---|---|---|---|
| `joint1` | Base yaw | ±2.718 rad | 3 rad/s | 3000 / 40 | 32 N·m |
| `joint2` | Shoulder | -0.1 … 3.24 rad | 3 rad/s | 3000 / 40 | 32 N·m |
| `joint3` | Elbow | -3.067 … 0.1 rad | 3 rad/s | 3000 / 40 | 32 N·m |
| `joint4` | Wrist | ±1.845 rad | 3 rad/s | 1500 / 18 | 13 N·m |
| `joint5` | Wrist | ±1.32 rad | 3 rad/s | 1500 / 18 | 13 N·m |
| `joint6` | Wrist | ±2.1944 rad | 3 rad/s | 1500 / 18 | 13 N·m |
| `joint7` / `joint8` | Fingers | 0 … 0.05 m / -0.05 … 0 m | 1 m/s | 2000 / 0 (`joint8` follows `joint7`) | 15 N |

- The right arm's URDF carries the delivery package's joint calibration offsets (`joint_offsets_rad`) and its limits shift with the offsets; the left arm has only a 0.0052 rad offset on `joint1`. These are written into the URDF and `joint_limits`, and the controller reads the same data. R1-R9 use the standard chain without offsets and a 142.3 mm finger joint (`<side>-calibrated.urdf`, [real-replay.md](real-replay.md#real-rig-calibration)).
- **Link lengths** are the same as the shared Piper: base to shoulder 123 mm, upper arm 285 mm, forearm 252 mm, wrist centre to link6 flange 91 mm, flange to TCP 135.8 mm.
- **TCP**: 0.1358 m forward of link6 along its own z axis (0.1423 m for R1-R9, the scene's `control.tcp_offset_m`), that is, the origin of the two finger joints; the collision fingertip is only 0.4 mm beyond the TCP. The tool frame is the link6 frame: z points from the wrist to the fingertips and the fingers close along y.
- **Opening**: `joint7 - joint8`, 0-0.1 m; the `opening` in an action is this. The grasp test uses this model's maximum opening: a commanded opening at least 5 mm below 0.1 m counts as "closed"; the drop-detection threshold is still 0.065 m.
- **Gripper drive**: only `joint7` has a position PD (kp 2000 N/m, kd 0), and `joint8` is a mimic constraint. The drive force of `joint7` presses on both fingers through the constraint, so each 1 mm by which the commanded opening is below the measured opening adds about 0.5 N per finger (the shared Piper has 3000 N/m per finger, about 1.5 N).
- **Arm drive**: the position-PD gains are an order of magnitude below the shared Piper tier's `arm_kp 30000`, and tracking is maintained by per-link gravity compensation (`gravity_compensation: 1`) plus joint armature 0.1 and damping 0.1. Tasks cannot change the drive: gains and torque limits come only from `joint_actuation` in `real-rig.json`.
- **Velocity limit**: 3 rad/s is checked only by the controller (see "Controller"): with linear interpolation each 0.1 s action moves each joint by at most about 0.3 rad.
- **Physics collision bodies**: the convex decomposition of the delivery package, 12 pieces per arm link, 24 for the gripper base and 16 per finger, with their own contact materials (arm μ = 0.6, fingers μ = 1.0, condim 4) and convex-hull vertex limits. Self-collision is enabled, with adjacent links filtered.
- **Foam**: on the real rig the whole inner face of each finger carries a black diamond-pattern thin foam pad. A 0.6 mm visual sheet from `robot/piper/foam-pads-v100/` is rendered with no collision body: the real gripper reads about 0 m when closed empty, and the recorded opening is already the gap between the two foam pads; the delivered collision fingertip face already protrudes 0.42 mm toward the jaw gap beyond the white visual face (see [real-replay.md](real-replay.md)). Benchmark tasks treat this 0.42 mm fingertip face as the contact face (`finger_pad_contact_faces`, `finger_pad_total_thickness_m` = 0.84 mm, computed by `export-real-rig.py` from the collision fingers).
- For an empty hand pushing objects over, `tabletop_roll` explicitly commands an opening of "total fingertip-face thickness + 0.4 mm clearance" (`empty_gripper_clearance_m` in `task-control.json`).
- **Finite inner pads for R1-R9**: R tasks do not use the 0.42 mm fingertip face above but the finite inner pad faces of the replay package's V100 finger shape: partitioned inward from the original visible outer surface according to the operator's description of about 1 mm thickness (`finger_pad_contact_faces`, `pad_contact_model`), with no additional narrowing of the opening. This thickness and the outer-surface correspondence are still modelling assumptions; the contact law and calibration limits are in [real-replay.md](real-replay.md#inner-soft-pads-and-hard-shell); fingertip friction is overridden per task to μ 0.3 and torsional 1 mm, see [real-replay.md](real-replay.md#fingertip-friction). Benchmark tasks still use the fingertip material of `real-rig.json`.

**Assets have additional collision bodies but the final simulation does not** -> `build_model` dropped `collision_additions` when filtering robot parameters -> final assembly must pass this field and the robot ID, and the camera and bracket shapes and collision flags must be checked against the full finalized model. A test that inspects only `_robot_builder` cannot cover this integration boundary (T2).

### Hardware limits

Motion limits of the real Piper. The simulated controller checks velocity and clamps the commanded acceleration of absolute-joint and end-effector actions (the two modes XPolicyLab policies use). The acceleration of delta end-effector and `joint_sample` actions, and the jerk of every mode, are the responsibility of whoever issues the actions: your policy, and any planner or time law it uses.

| Quantity | Real robot | Simulation |
|---|---|---|
| Joint velocity | J1, J3 180°/s (3.14 rad/s), J2 195°/s (3.40 rad/s), J4-J6 225°/s (3.93 rad/s); manufacturer rating, measured in a controlled environment | 3 rad/s per joint in the URDF, checked per knot by the controller (see "Controller") |
| Joint acceleration | Firmware parameter `max_joint_acc` can be set to 0-5.0 rad/s², and the default is the maximum of 5.0 (`ArmMsgJointConfig` in `piper_sdk`) | Absolute-joint and end-effector actions are clamped to 5 rad/s², see "Controller" |
| Joint jerk | No official value | Not checked |

The check uses 25 Hz measured joint angles (the measured states sampled at 25 Hz in an episode), differenced per joint:

- Velocity <= 3 rad/s.
- Acceleration: apply a 0.2 s centred moving average (5 samples) first, then difference; <= 5 rad/s². Converted to 10 Hz actions: the difference between consecutive per-step increments of the same joint <= 0.05 rad.
- The unsmoothed 25 Hz acceleration and the jerk must not exceed those of the real recordings. The teleoperation commands of R1-R9 (`source_position_commands` in `teleop.npz`), resampled to 25 Hz and computed by the same method, give an acceleration p99 of 3.8-4.8 rad/s² for J1-J3 and 5.4-7.0 rad/s² for J4-J6; jerk p99 is 130-270 rad/s³.
- After linear interpolation of 10 Hz actions, joint velocity is roughly constant within each step and jumps at step boundaries; the larger the change in per-step increments, the higher the two quantities above. The end effector moves in a straight line within a step, which at the wrist makes J4 and J6 velocities uneven, the more so the closer `joint5` is to 0, and the two joints often counter-rotate while the end effector barely moves. So a normal end-effector acceleration does not prove that the joints are within limits.
- Near a straight wrist (`joint5` ≈ 0), a small rotation of the end effector needs large counter-rotation of J4 and J6, which is the most likely way to exceed limits.

### How the real robot stops when pressing on something

The protective-stop rules ([evaluation.md](evaluation.md#protective-stop-and-contact-incidents)) imitate two real protections, based on AgileX's public material:

- **Collision detection**: levels 0-8, settable per joint for the six joints, 0 meaning off, factory default level 1; the controller judges collisions from abnormal force on each joint and enters a protected state when triggered (section 5.3 of the "PiPER Host Software User Guide"). In simulation this corresponds to the contact force on the arm body (`base_link`-`link5`) exceeding 50 N for 5 ms, which stops the episode. The thresholds of the levels are not public.
- **Overload disable**: when pushing continuously against an object that does not move, the joint with the largest force reaches a current threshold and the main controller disconnects that joint; the host software shows overcurrent, stall and disabled, and an emergency stop, manual repositioning and recovery are needed (same document, section 4.2). In simulation this corresponds to the hand pushing at over 50 N for 1 s, which stops the episode. The current threshold depends on the firmware version and is not public; the 1 s is a choice of this benchmark, justified in evaluation.md.

Joint torque: AgileX does not publish rated or peak torque, so the simulated limits are derived from two public sources.
- **Official SDK**: `docs/piper/firmware_reference.md` of `pyAgxArm` gives the input range of the MIT-mode feed-forward torque (<= S-V1.8-2: joint1-3 ±32 N·m, joint4-6 ±6.5 N·m; S-V1.8-3 to S-V1.8-7: ±8 / ±6.5 N·m; >= S-V1.8-8: ±16 / ±13 N·m). The simulation takes the maximum over versions, 32 N·m for joint1-3 and 13 N·m for joint4-6: the drive can output at least that much torque.
- The 32 / 13 N·m derived from these two sources equals the torque limit of the delivery package's V100 drive, which is now given by `joint_actuation` in `real-rig.json`.
- **Load curve in the user manual** (V2.0.2, section 5.6): 1.5 kg reaches 510 mm horizontally and 1 kg reaches 630 mm. Computing the static torque with this URDF's masses and the load at the flange (joint 6 centre; the model's zero-pose flange is at X = 56.1, Z = 213.2 mm, consistent with the manual's 56.128 / 213.266 mm): both curves' horizontal boundaries require about 14.5 N·m at joint2 (14.4 and 14.7), about 18-19 N·m with a 0.5 kg gripper; joint3 needs at most 9.5 N·m and joint5 at most 3 N·m. The curve is set by joint2's continuous torque, and 32 N·m is about 2.2 times it, consistent with the usual peak-to-rated ratio of servo motors.
- The torque limit only bounds how much force the arm can push with; stopping still depends on contact force and duration (evaluation.md). The real overload current threshold and trigger time are still to be provided by the manufacturer.

## Controller

`ArmController` (`core/control.py`) has four 14-D action modes: 10 Hz Cartesian increment `delta_tcp`, absolute joint target `joint`, absolute end-effector pose `tcp`, and `joint_sample`, which holds the servo input per physics step. The first three execute through 200 Hz trajectory knots, while `joint_sample` holds the input directly. Shared settings are in `core/task-control.json`:

| Setting | Value |
|---|---|
| `policy_hz` / `controller_hz` | 10 / 200 |
| `delta_frame` / `delta_reference` | `world` / `commanded_tcp` |
| `tcp_offset_m` | [0, 0, 0.1358] |
| `ik_iterations` | 24 |
| `ik_position_weight` / `ik_rotation_weight` | 20 / 1 |
| `position_tolerance_m` / `rotation_tolerance_rad` | 5e-5 / 0.001 |
| `joint_limit_tolerance_rad` | 1e-6 |
| `velocity_limit_tolerance` | 0.001 rad/s |
| `gripper_speed_m_s` | 0.10 (maximum rate of change of the total gripper opening) |
| `empty_gripper_clearance_m` | 0.0004 (clearance left beyond the total pad thickness when the empty gripper closes) |
| `interpolation` | `linear` (default) or `minimum_jerk` |

How a `delta_tcp` action is processed:

1. **Reference pose**: the commanded TCP is obtained by forward kinematics from the current joint command (the end point of the previous step, not the measured joint angles).
2. **Target**: position plus `[dx, dy, dz]`; orientation left-multiplied by `from_euler("xyz", [droll, dpitch, dyaw])`.
3. **Interpolation**: 0.1 s is divided into 20 segments and 21 knots (one every 5 ms). Position is interpolated linearly and orientation spherically; with `minimum_jerk` the time progress becomes `10s³ − 15s⁴ + 6s⁵`.
4. **IK**: `ArmIK` uses the real URDF chain with geometry removed. On CUDA, the pinned cuRobo first solves the end point, then every knot of the joint interpolation is checked; if the interpolation cannot meet the original tolerance, the 20 Cartesian knots are solved in one batch. cuRobo's 4 candidates and the current joint command itself are each continued on the float64 URDF chain with damped Gauss-Newton (residuals in units of the tolerance, damping 0.01, at most 0.1 rad per iteration, joint limits as active constraints) until within 0.1 % of the tolerance, and the end point takes the exact solution closest to the command; a continued command joint may be selected even if inexact (the remaining error lies in the J4/J6 split when the wrist is nearly straight), but one resting on a joint limit may not: its error comes from the limit and only grows with each further step until the pose is out of reach, while an exact solution away from the limit is at hand (R5 pressing, `joint5` stopped at its upper limit); the batched solve of the 20 knots only corrects each knot to within half the tolerance and takes the qualified solution closest to the joint interpolation. Poses cuRobo misses are rescued by the solver's `ChainIK`; when the end point has been solved and only the knots are over-speed or out of tolerance, the rescue chain must also reach that end point, otherwise the step is rejected. All solutions are still checked point by point with the original URDF forward kinematics for 50 µm, 0.001 rad, joint limits and velocity. On CPU the same `ChainIK` is used directly, running LM for the configured number of iterations with an analytic Jacobian. The environment's shared predictor is shared by prediction and execution, and repeated identical actions reuse the already checked joint knots.
5. **Check**: in any of the following cases the whole step of that arm is rejected and the arm keeps its previous joint command, while the other arm and simulation time advance as usual:
   - the solution exceeds joint limits or contains non-finite values (`joint_limits`, `nonfinite_ik`);
   - the residual exceeds 50 µm or 0.001 rad (`unreachable_pose`);
   - the change of some joint between adjacent knots, converted to speed, exceeds the URDF velocity limit (`joint_velocity_limits`).
6. **Gripper**: the opening is an absolute target approached gradually at the 200 Hz knots at `gripper_speed_m_s` (default 0.10 m/s total opening, i.e. 0.05 m/s per finger), spanning several policy steps if necessary; it is unaffected by the arm being rejected and is not scaled by the arm's minimum-jerk interpolation. The full 70 mm stroke needs at least 0.7 s; contact is still decided by PD and the physics solver.
7. **Execution**: each physics substep (the level's `substep_ms`, 0.5-2 ms) linearly interpolates the joint target between the two adjacent knots; at the end of a step the velocity target is set to zero.

- Diagnostics are in `snapshot()["control"]["arms"][side]`: `accepted`, `target_position`, `target_quaternion`, the residuals and, when rejected, `reason`, `failed_sample`, `joint`, `requested_joint_speed_rad_s`, `joint_speed_limit_rad_s`.
- The velocity limit converted to one step: with linear interpolation at most about 0.3 rad per joint per step; the peak velocity of `minimum_jerk` is about 1.87 times the mean, corresponding to about 0.16 rad.
- Interpolation: all tasks use `linear`. `minimum_jerk` accelerates from rest and decelerates to rest within each 0.1 s action, so the arm stop-and-goes at 10 Hz, shaking the wrist camera and swinging the held object between the fingers -> when S4 used it, the right wrist camera showed a 0.01-0.09 m/s velocity ripple every 0.2 s in 25 Hz recordings -> S4 also uses `linear` (S4).
- When the action is all zeros (only the opening changes), no IK is solved and the arm holds its previous command.
- The increment is added to the commanded TCP while proprioception reports the measured TCP, so the two differ by the PD tracking error. Measured on the old workbench holding the initial configuration still for 1 s: gain `arm_kp 30000` (P2) about 0.06 mm, `arm_kp 3000` (D2) about 0.6 mm; the V100 gains are of the same order as the latter (plus gravity compensation) and larger under motion and load.

Joint-target mode (`ArmController.prepare_joint`, `env.step(duration, action=a, action_mode="joint")`) does not solve IK:

1. **Target**: an absolute target of 6 joint angles per arm, first clipped to the joint limits.
2. **Speed limit**: the displacement from the current joint command to the target is shortened proportionally for the whole arm according to `velocity limit × duration`, so the trajectory is a straight line in joint space and the unfinished part is left for later actions. At 25 Hz (0.04 s) each joint moves at most about 0.12 rad per step.
   **Acceleration limit**: each joint's change of command increment is limited separately; the limit is defined as 5 rad/s² for 10 Hz actions and converted to any action duration `dt` as follows: the increment `k` steps earlier differs from this step by at most `max(0.5 × dt, k × 5 × dt²)` rad, so a single step changes velocity by at most 0.5 rad/s, the long-term average is 5 rad/s², and under the 0.2 s smoothing check above it does not exceed 5. At 25 Hz a single step changes by at most 0.02 rad and the long-term average is 0.008 rad per step. The joint must also leave braking distance so it can stop at the target; when the target arrives too late, the limit takes priority and the joint overshoots and comes back. This braking distance is computed as if the target stops right there, so when the target moves at constant speed the joint also lags, about 0.1 s at 1 rad/s. Measured acceleration caused by contact impact is not limited.
3. **Interpolation**: `duration` must be a multiple of 5 ms, divided into equal control knots with linear interpolation of the joint target; the gripper and execution are the same as steps 6 and 7 of the increment mode.

- In diagnostics `accepted` is always true, and there are also `target_joints`, `commanded_joints`, `joint_limited` (the target was clipped by limits), `speed_limited` (the speed limit does not allow this step to be completed) and `accel_limited` (this step did not reach the target, possibly because of acceleration or speed).
- Absolute targets do not use "reject and hold": a rejected target is equally unreachable at every later step and the arm would stay stuck.

End-effector pose mode (`ArmController.prepare_tcp`, `env.step(duration, action=a, action_mode="tcp")`) is one IK solve plus joint-target mode:

1. **Target**: each arm's TCP position and `link6` orientation (xyz Euler angles), defined as in proprioception.
2. **Solve** (`ArmIK.approach`): starting from the current joint command, the target pose is solved with the same IK and tolerance as the increment mode (50 µm, 0.001 rad, joint limits). When the commanded pose is already within tolerance it does not move.
3. **Backing off**: when no solution is found, points at 1/2, 1/4, ..., 1/32 of the full distance on the straight line "commanded pose -> target pose" (position linearly, orientation spherically) are tried in turn and the first one with a solution is taken; afterwards, as long as this solution is less than one step's travel from the current command, the fraction is doubled and solved again starting from it, until the target pose is reached, the solve fails or the travel exceeds one step.
4. **Speed limit, acceleration limit and interpolation**: the resulting joint target is executed by steps 2 and 3 of joint-target mode. When there is no solution at all, the target is the current joint command and the arm brakes to a stop at the acceleration limit.

- Diagnostics: `accepted`, `target_position`, `target_quaternion`, `target_fraction`, `position_error_m`, `rotation_error_rad`; when a solution is found there are also `commanded_joints`, `speed_limited`, `accel_limited`; when there is no solution there is a `reason`, and that arm brakes toward its previous command this step.
- Each action usually solves IK once per arm, at most 11 times. The planner that solves knot by knot in increment mode (`ArmIK.plan`) is not reused: measured on `example`, planning an unreachable target with it takes about 1.5 s per action (both arms); one solve is about 0.1 s and an ordinary target about 0.02 s.
- From the initial pose a lateral translation that keeps the orientation is almost impossible. Measured on `example` at 0.04 s per step: a 3 mm y target with unchanged orientation moves only 0.4 mm in one step (`target_fraction` 0.125, and speed limited), a 10 cm y target has no solution and the arm stops; a 5 cm x target arrives in one step. Here the angle between axes 4 and 6 is 23°, not a collinear wrist, and the cause was not analysed further. Poses obtained from feasible joint motions (forward kinematics of `joint1` ±0.4 rad and `joint2` +0.3 rad) are reached in 3 steps, with joint angles matching the original. Poses in demonstration data all come from feasible joint motions, and a policy trained on demonstrations gives targets that fall on such poses; when its output deviates, the arm slows or stops instead of raising an error.

The per-physics-step servo mode (`ArmController.prepare_joint_sample`, `env.step(duration, action=a, action_mode="joint_sample")`) takes per-arm input `[q1, …, q6, jaw_ref]`, and `duration` must be a positive integer multiple of the physics step. The position reference stays constant over the whole duration, with `qd_target = 0`; no IK, no 200 Hz knot planning, target interpolation or speed limiting, and the servo reference is not clipped to the geometric stroke. `jaw_ref` is the complete two-finger servo reference in metres, may be negative or exceed the geometric stroke, and like the arm reference must be finite and representable by float32 actuators. Physical joint and gripper stroke constraints, actuator torque limits and contact protection are enforced as usual, while the other three modes still check the actual opening range. `gripper_servo_reference_m` in the control diagnostics records this input and is not treated as the measured opening.

This reference may contain a transparent velocity feed-forward encoding: `q_eff = q_ref + (kd / kp) * v_ref`. When unsaturated it is algebraically equivalent to `kp * (q_ref - q) + kd * (v_ref - qd)`; geometric FK should use the original `q_ref`, not `q_eff`. For the gripper, the servo reference needed for a limited target motor force can also be back-computed from the active finger's measured `q7` and `qd7`; under the soft linkage, half of the measured opening cannot replace `q7`. Clamping of independent-source actuators does not become an identical resultant-force clamp, so the source input, the encoding and the final 14-D action should all be recorded. The actual recordings of R tasks, official torque limits and the explicit feedback policy are in [real-replay.md](real-replay.md).

## Reachable range

The table below uses a closed-form IK under the URDF joint limits: for the left arm TCP at a given height and lateral position, with the tool axis tilted from straight down toward +X by the given angle and any closing direction (sampled every 10°), the range of x that can be reached (m, 1 cm steps). It **considers only joint limits**, without collisions with the tabletop, column, the other arm or objects, and without whether the controller can reach it along a path, so it is an upper bound. The table is for the left arm only; benchmark tasks align the two arm bases (see "Workbench") and the right arm has additional joint calibration offsets.

| Tilt | TCP height above table | y = +0.34 (straight ahead of the arm) | y = 0 (centre line) | y = -0.10 (past the centre line) |
|---|---|---|---|---|
| 0° (straight down) | 20 mm | <= 0.37 | <= 0.23 | <= 0.08 |
| | 60 mm | <= 0.33 | <= 0.18 | unreachable |
| | 100 mm | 0.02-0.28 | <= 0.07 | unreachable |
| | 150 mm | unreachable | unreachable | unreachable |
| 30° | 20 mm | <= 0.54 | <= 0.41 | <= 0.30 |
| | 60 mm | <= 0.53 | <= 0.40 | <= 0.27 |
| | 150 mm | 0.02-0.49 | 0.04-0.33 | unreachable |
| | 250 mm | 0.10-0.40 | unreachable | unreachable |
| 45° | 20 mm | 0.03-0.59 | <= 0.47 | <= 0.36 |
| | 150 mm | <= 0.56 | 0.05-0.42 | 0.16-0.28 |
| | 250 mm | 0.03-0.50 | 0.21-0.32 | unreachable |
| 60° | 20 mm | 0.16-0.63 | <= 0.51 | 0.05-0.40 |
| | 150 mm | 0.03-0.61 | 0.09-0.48 | 0.15-0.36 |
| | 250 mm | <= 0.57 | 0.16-0.43 | unreachable |
| 90° (horizontal forward) | 20 mm | 0.46-0.65 | 0.34-0.53 | 0.29-0.41 |
| | 150 mm | 0.30-0.66 | 0.27-0.54 | 0.27-0.43 |

"TCP height above table" is the distance from the TCP to the tabletop; the V100's collision fingertip is only 0.4 mm beyond the TCP. The table is computed for the real left arm (V100 joint limits, recorded base, tabletop z = 0.041763 m); with the benchmark alignment the left base moves 11 mm forward and 1.9 mm down, and the values change approximately accordingly; the tabletop is 50 mm higher relative to the base than on the old workbench, and a vertical tool narrows the most at height (at 100 mm height on the centre line from x <= 0.14 m to <= 0.07 m).

Conclusions:

- A vertically downward tool is usable only in the near region in front of the base: at 60 mm height on the centre line the joint limits allow at most x ≈ 0.21 m, and above about 150 mm it is essentially unreachable.
- The farther away, the more the tool has to tilt; operations past the centre line are very limited. Regions both arms must reach (handover, shared workspace) should be placed at x 0.2-0.4 m, not far above the table, and use a tilted tool.
- A horizontal forward tool is reachable only at x >= 0.35-0.5 m, and side grasps nearby are impossible.

## Graspability rules R1-R7

These rules are derived from the Piper's opening, fingers and gripper-base dimensions and constrain the object sizes and layouts of tasks. They are design rules: `validate_scene` checks none of them.

| Rule | Content |
|---|---|
| R1 Graspable width | Object size along the closing direction <= 60 mm (a 70 mm opening leaves 5 mm each side; the V100's maximum opening is 100 mm) |
| R2 Minimum height for tilted approach | With the tool tilted by α, one corner of the fingertip is 10.3·sin α mm (half the fingertip width) below the fingertip centre. For the finger pad to overlap the side of the object by at least 2 mm, a flat object's height must be at least 2.5 + 10.3·sin α mm: 2.5, 5.2, 7.6, 9.8 and 11.4 mm for 0°, 15°, 30°, 45° and 60° |
| R3 Vertical grasp window | To pick a flat object of height H and chamfer b off a plane, the fingertip height above the supporting surface must lie within [0.5, H - b - 2] mm and the window must be at least 2 mm wide; otherwise either the fingertip hits the supporting surface or cannot pinch |
| R4 Gap to neighbouring objects | Along the closing direction, the gap between the target and a neighbouring object >= t(d) + 3 mm, where t(d) = 7.2 + 0.28·d mm is the finger thickness at depth d (d is the height difference between the neighbour's top and the fingertip; d = 0 when the neighbour is lower than the fingertip); perpendicular to the closing direction, a finger of width 20.6 + 0.52·d mm must not intersect the neighbour. The formula was fitted to the old Piper finger hull; for the V100 the delivered finger convex decomposition governs |
| R5 Horizontal placement into a compartment | Reaching horizontally into a compartment, the V100 gripper base occupies 43 mm on one side of the tool axis and 33.7 mm on the other perpendicular to the closing direction, and 166 mm along the closing direction; so the compartment needs a clear height >= 150 mm and a clear width >= 196 mm (S3's compartments are 160 mm clear height and 190 mm clear width, narrower than the width the V100 gripper base needs) |
| R6 Insertion capture range | A shaft-hole pair without chamfer tolerates only half the clearance as lateral error. At about 0.2 mm/pixel for the wrist camera and at least 4 pixels, it requires clearance/2 + hole chamfer >= 0.8 mm (P2's three levels, clearances 6 / 3 / 1.5 mm and chamfers 2 / 1.5 / 1.0 mm, all satisfy it) |
| R7 Visibility | The features needed to recognise a target must be no smaller than the following in at least one working camera seen from a reachable observation pose: top camera 8 pixels (about 8-10 mm at table x = 0.2-0.5 m), wrist camera 20 pixels (about 3.3 mm at 150 mm camera-to-object distance). L1's key features must satisfy this in the top camera; L2 and L3 may require active observation with the wrist camera |

The size rules are necessary conditions, not sufficient ones: whether a level can really be completed has to be established by physics rollouts over multiple seeds.

## Collision model

All tasks (the 18 benchmark tasks, `example` and R1-R9) use the delivery package's V100 model: benchmark tasks and `example` use the single rig shared by R2-R9 in [real-rig.json](../sim_exam/core/real-rig.json), and R1-R9 each use the one in their own import directory (R1 has no delivery package and copies R2's).

- P3's `FINGERTIP_BEYOND_TCP` is the V100's 0.4 mm.
- The collision bodies of the wrist camera housing and bracket (`collision_additions`) hang on `link6` at the camera mount, shared by physics and planners, in every task (including R1-R9).
- R1-R9's wrist cameras passed through each other and pressed into the table and basket -> in the delivered MuJoCo model the cameras have appearance only, and the source masks of the two arms are identical (type 2, affinity 1) so they do not touch each other -> R1-R9 also get the wrist hardware collision bodies at the same place as the drawn housing; each arm takes one type bit (left `[2, 5]`, right `[4, 3]`, `real_replay.ARM_COLLISION_FILTERS`), the other side's affinity accepts it and its own does not, so the two arms (cameras included) collide with each other, links of the same arm still do not collide, and contact with objects (type 1, affinity 3) is unchanged (R2, R5, R6, R8).
- **Do not switch casually.** Changing the robot model, base or tabletop changes every task's `scene_hash` (the URDF and the meshes it references are in `asset_files`), and existing episodes can then no longer be replayed with `replay`. The `source` in `real-rig.json` only records which recordings the export used and does not enter the hash: when a new release of R2-R9 recordings is published and the exported real rig is unchanged, benchmark tasks' `scene_hash` is unchanged ([architecture.md](architecture.md#the-three-hashes)).
- The delivered collision fingers protrude 0.42 mm toward the jaw gap beyond the white visual fingertip face and differ by 0.18 mm from the front surface of the foam visual sheet; the foam is rendered only, with no collision body, mass or friction (see "Foam" above).
- On the real rig the whole inner face of each finger is covered with black diamond-pattern thin foam: the 0.6 mm visual sheet of `robot/piper/foam-pads-v100/` covers the inner face from the white fingertip face all the way to the root step 63.5 mm from the fingertip, 2138 mm² per finger, with no white border. The generator `prepare-piper-foam-pads.py` cuts the inner face station by station from the delivered V100 finger meshes and checks that the geometry of all 36 fingers of the nine tasks is consistent; the configuration is in `scripts/assets/piper-foam-pads-v100.json`.

## Appearance

- **Arm**: the base through `link5` use the AgileX DAE of `robot/piper/official-photo-v2/` (revision `f6642ce0d7872c686f29c99e9e10cd23d1d49313`), keeping its material zones and logos. The flange, V100 gripper base and fingers use the delivery package's appearance (`visual_overrides` in `real-rig.json`), and the fingers additionally get the foam visual sheet. `add_station_appearance` binds through `visual_overrides` without changing the URDF.
- **Photo materials**: qualitatively matched to one photograph of a dual-Piper rig, not a measured BRDF. The housing is near black (linear base colour 3/255), metallic 0, roughness 0.28; silver aluminium parts metallic 0.92, roughness 0.36; the gripper shell 0 / 0.33; the finger pads matte with roughness 0.8; logos and printing are kept. Each material's values are recorded in `reflection_profile` of `official-photo-v2/manifest.json`.
- **Workbench**: the GLBs of `station/appearance/` (see its `manifest.json`). The column, mounting plate and column base come from the workstation CAD; the D435i housing from Menagerie, and the bracket and mount are constructed approximations. Aluminium uses ambientCG's Metal050A (CC0), darkened to match photographs; the tabletop and wrist-housing materials come from the real-rig appearance profile `station/appearance/real-replay/profile.json` (shared by all tasks, [rendering.md](rendering.md)); there are also cables, a table frame and pleated curtains around and above the station. This is a visual approximation made from CAD and reference photographs, not a scene scan.
- **Physics is unaffected by appearance**: the workbench still uses the collision bodies above, decorations have none, and the robot's appearance overrides do not change its collision model.
- Rendering uses the real-rig appearance profile's lights, ceiling emissive panel and tone mapping (`booth_project()`). The differences between reference rendering, working cameras and offline rendering are in [rendering.md](rendering.md), and building the renderer is in [environment.md](environment.md).
