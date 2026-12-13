# Operating knowledge for sim-exam: how the tools behave (no task recipes)

## Frames, units, robot
- Two AgileX Piper arms, `"left"` and `"right"`, stand side by side at the
  near edge of a table, both facing forward.  World frame: x FORWARD (away
  from the robot, across the table), y to the robot's LEFT, z up; metres and
  degrees.  The left arm's base is at (-0.10, +0.34), the right arm's at
  (-0.09, -0.26): the left arm works at positive y, the right arm at negative
  y, and the middle of the table (y near 0) is reachable by both.
- The table top is at z = -0.008, not at 0.  It spans x -0.165 .. 1.035 and
  y -0.8 .. 0.8.  Read object heights from the scene (`locate`), never
  assume them.
- The task instruction (`robo.task`) is authoritative: it names the goal,
  where the goal's information is (the instruction, or a card printed on the
  table that the cameras can see), the order and constraints, and what
  counts as done.  Read it before planning and obey it verbatim.

## The TCP and the gripper's orientation
- `move_to` drives an arm's TCP: the point between the two fingers' joints,
  0.1358 m beyond the wrist flange along the pointing direction.
  `state().left.tcp_pos` reports it.  The fingertips reach about 7 mm beyond
  the TCP and the finger pads cover the last 18 mm of the fingers, so
  pointing straight down the TCP sits a little above what the pads touch.
- The orientation is three angles (`state().left.pitch`, `.yaw`, `.roll`):
  `pitch` 0 points level and 90 straight down; `yaw` is the heading of the
  pointing direction on the table, 0 forward (+x), +90 towards the robot's
  left (+y), -90 towards its right; `roll` turns the fingers about the
  pointing direction (0: closing horizontally, side by side).  At the start
  both grippers point forward, nearly level (pitch about 6), roll 0, with the
  TCPs about 0.40 m above the table and 0.13 m in front of their bases.
- Pointing straight down (`pitch=90`) with `roll` 0, the fingers close along
  the line at `yaw + 90` degrees from +x: ACROSS the heading.  `yaw` and
  `yaw + 180` give the same grasp.  `locate`'s `grasp_yaw` is the yaw that
  closes the fingers across an object's narrow side.
- An angle you leave out of `move_to` keeps its current commanded value: a
  plain position move does not turn the gripper.

## Motion
- `move_to(xyz, arm, gripper, pitch, yaw, roll, speed)` commands the TCP
  along a straight line, one pose per native action; sim-exam solves the
  inverse kinematics and limits every joint's speed.  The default speed is
  0.08 m/s (at most 0.2); the orientation turns at 45 degrees per simulated
  second.  `reached` means within 5 mm and 3 degrees.
- Refused with nothing executed (`refused` says why, `steps_used` is 0): a
  target off the table, further than 0.68 m from the arm's shoulder (0.12 m
  above its base), above z = 0.55, with the fingertips lower than 4 mm above
  the table top, or more than 0.35 m from where the arm is (split a long
  move: lift, travel, come down).  Fix the target; do not repeat it.
- `blocked` means the arm stopped following the line: something is in the
  way, a held object pushes against something, or sim-exam cannot solve the
  pose (out of reach for this orientation, or a joint at its limit).  The arm
  is stopped where it is.  Look before trying again: change the approach
  (another pitch or yaw, a waypoint, the other arm), not just the speed.
- Reach (from sim-exam's documentation, joint limits only, a bound that
  real motions do not always meet): pointing straight down the TCP must stay
  LOW and near the base - at 6 cm above the table the left arm reaches out to
  about x = 0.35 straight in front of itself and x = 0.20 at the middle of
  the table (y = 0); at 15 cm above the table, only x 0.07 .. 0.21 in front of
  itself.  Further out, tilt the gripper: at pitch 60 (30 degrees from
  vertical) it reaches about 0.5 m out at 2-6 cm above the table, and level
  (pitch 0) only x 0.35-0.66, never close to the base.  The right arm is
  similar, about mirrored (its base is not exactly a mirror image).
- Near the base, a straight-down gripper works; a near-vertical tool much
  higher than 13 cm above the table, or more than about 0.45 m from the base,
  is usually out of reach (the wrist joint limits it).  Objects further away
  need a tilted gripper (pitch 40-70) and a grasp across the object as seen
  along the tilted direction.
- Carrying past things: lift first (straight up), travel above everything in
  the way, come down over the destination.  Move one arm at a time and keep
  the idle arm out of the working arm's way; the two arms can collide.
- `home(arm)` brings an arm, or both, back to where it started (up first if
  it is low).  Release what you hold first.  Nothing in sim-exam asks for the
  arms to be home at the end; use it to clear the cameras' view.

## Guarded stop: be gentle
- sim-exam ends the episode at once, as a failure (a GUARDED STOP), when a
  contact of an arm's body - the links from the base up to the forearm and
  wrist joint (`link1`-`link5`) - with anything (the table, fixtures,
  objects, the other arm) exceeds 50 N for 5 ms.
- The hand (the wrist flange, the gripper housing and the fingers) may press
  harder for a moment: each stretch above 50 N is counted as a press, which
  costs no points but is reported, and a press held for 1 s is a guarded stop
  too.
- The arm is stiff and position-controlled: a TCP commanded 1 mm into a
  rigid surface pushed with over 200 N.  There is no force reading; what the
  tools can see is the arm falling behind its command.  So `move_to` stops
  and holds the arm where it is measured (`blocked`) as soon as the arm falls
  behind its line and keeps falling behind, or comes to rest more than 1 mm
  short of its target.  A contact in between - before the motion notices -
  can still trip the guard, so the speed at which you meet a surface decides.
- So: never command a pose inside the table or an object.  Approach from
  above at the default speed, then come the last 2-3 cm at 0.01-0.03 m/s.
  To press something (a snap-fit, a button), aim at most a few millimetres
  past where contact is expected, at 0.005-0.01 m/s, and read `blocked` and
  `final_xyz`: the motion stops by itself where it met resistance.  Never
  repeat a press that came back `blocked` from the same spot deeper.
- A link that rubs against something for more than half a second costs 2
  points per contact pair (fingers excluded); a dropped object (below the
  table) costs 5.

## Gripper
- Two conventions.  Commands are signed: `robo.CLOSE` (1) closes / holds,
  `robo.OPEN` (-1) opens, `robo.KEEP` (0) keeps commanding what the gripper
  was last told.  Measurements are openings: `state().left.gripper` and
  `Gripper.opening` read 1.0 open (the task card's `gripper full opening`
  between the pads: 0.07 m in most tasks, 0.10 m in some) and 0.0 closed on
  nothing; `width_m` is the same in metres.
- `set_gripper(arm, command)` repeats the command until the fingers stop
  (the jaws travel 10 cm/s: 7 cm take 0.7 simulated seconds),
  without moving the arms.  After a close, `holding` says the fingers
  stopped more than 4 mm apart and `width_m` how far apart: about the held
  object's width.
- The fingers are position-controlled with at most 10 N each: the squeeze
  grows with how far the object keeps them from closing (about 3 N per mm per
  finger, up to the limit).  A heavy or slippery object is held weakly: grasp
  it near its centre, low on its sides, and move it slowly.
- `set_gripper(arm, robo.OPEN, opening=0.6)` opens only that far (that
  fraction of the full opening between the pads), to reach between close
  neighbours.
- `holding` is not proof that the INTENDED object is held: confirm that it
  moved with the arm after a lift (wrist camera, or `locate` it again: gone
  from its old place).
- Carry with `gripper=robo.KEEP` (or `robo.CLOSE`) in every `move_to` that
  transports an object; `robo.OPEN` in a motion drops it.
- A top grasp with these tools: `locate` the object; open; `move_to` above
  it pointing down (`pitch=90`, `yaw=grasp_yaw`, TCP 5-8 cm above `top_z`);
  descend slowly until the pads cover the upper part of the object (TCP
  about 1-2 cm below its top, never lower than 1 cm above the table);
  `set_gripper(arm, CLOSE)`; lift straight up; confirm.
- To put something down, lower it slowly until its bottom is just above the
  surface (support top + the object's height below the TCP, plus a few mm),
  open, and lift straight up before moving sideways.

## Perception
- Three cameras.  `cam_head` is fixed behind and above the robot, looking
  down the table; it has a depth image and is the authority for identity and
  layout: which object, which destination, the cards printed on the table.
  The wrist cameras (`cam_left_wrist`, `cam_right_wrist`) ride on the
  grippers: they show what an arm is about to grasp or is holding, colour
  only.  `robo.show(camera)` puts an image in front of you; `robo.image`
  gives the array for your own analysis.
- `locate(text)` segments the object in `cam_head` (SAM3) and measures it
  through the depth image: `center_xyz` (footprint centre, half its height),
  `top_z`, `height_m`, the footprint `length_m` x `width_m`, its long axis
  `long_axis_deg` (from +x) and `grasp_yaw`.  The camera sees the top and the
  side facing it: the far side is not measured, so a footprint can come out
  shorter and its centre a few millimetres towards the camera (-x); a hollow
  object gives its rim as `top_z`.  An arm over the object hides it: move
  the arm away and `locate` again.
- `segment(text, camera)` gives a mask centroid in any camera;
  `back_project(row, col, "cam_head")` the surface point at that pixel.  A
  wrist camera has no depth: `back_project(row, col, "cam_left_wrist",
  plane_z=z)` gives where the pixel's ray meets the horizontal plane at
  height z (the table top -0.008, or an object's `top_z`).
- All of them read the CURRENT observation: localise, act, then localise
  again.  Positions from before a contact are stale.
- A mask is the best match for the text, not proof of identity.  Describe one
  object by colour, shape and position; check `score` and where `centroid`
  falls in the image before acting on it.  When two prompts give the same
  centre they found the same object.
- Goal information printed on the table (a reference picture, a diagram, a
  card) is read from the images: `show("cam_head")`, or bring a wrist camera
  above it (pointing down, 15-25 cm above the card) and `show` that camera.

## How sim-exam judges an episode
- sim-exam's scorer watches the simulation and ends the episode itself:
  SUCCESS the moment every checkpoint of the goal is met and the final
  conditions hold (then `robo.done` is True and further motion raises
  `EpisodeFinished`); a TIMEOUT at the time limit (the task card gives it in
  simulated seconds and native actions; `state().time_s` is the time spent);
  a task's own failure condition; or a GUARDED STOP.
- Nothing reports success while the episode runs: when your program believes
  the instruction is satisfied it should `finish`.  sim-exam then holds both
  arms where they were last told until its scorer decides, success or the
  time limit; it never ends an episode early because you finished.
- Positions are checked against tolerances of millimetres to a centimetre or
  two, depending on the task and level; an object resting on a rim or beside
  its target is not placed.  Objects are judged once released: most targets
  require that the gripper no longer holds the object.  Quality matters too
  (exact placement, orientation, an amount), and "nearly" is a failure.
- Only simulated time counts.  Whether your thinking spends it depends on
  the evaluation's clock, which the task card states ("thinking time"): with
  a paused clock thinking is free and only motions cost time; with a wall
  clock every pause between two actions costs as long as it took, while the
  arms hold.  Either way slow, careful motions cost little of a typical
  60-120 s limit, and repeated failed attempts cost more.
- Partial progress (checkpoints reached in order) is scored even without
  success, and lost when the scene is knocked over: a stable partial result
  beats a risky last move.

## Safety and recovery
- Inspect the scene after motion.  Stop the current plan if an object is
  unstable or an arm is obstructed, and re-localise before recovering.
- An object that has left the table is lost.
- After a failed phase name what went wrong (wrong object, missed grasp, lost
  hold, unreachable target, premature release) and change one meaningful
  variable; do not repeat the same target or the same recovery twice.
- There is exactly one episode and no reset.  Recover in place: re-observe,
  re-localise, re-grasp.
