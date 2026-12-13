# D1 Water Pouring

The robot picks up a conical flask of water and pours it into another vessel. L1 pours everything into a wide-mouth beaker, L2 pours a set amount by the beaker scale, and L3 pours a set amount into a narrow-mouth conical flask; afterwards the source flask is stood back upright on its pad. The task tests dynamic closed-loop control and precision.

## Overview

- The water is a continuous fluid. The `rigid_sph` backend solves the rigid bodies and the robot with the rigid-body solver and the water with DFSPH density and divergence velocity projection, plus gravity and viscosity; the two exchange forces and torques through mesh contact.
- Water amounts are in mL: each SPH sample point represents a fixed volume and counts toward whichever vessel's interior cavity it lies in. The vessel geometry is calibrated to the original printed scale, so the cavity volume below each graduation line equals the millilitres it is labelled with. Beakers and conical flasks use the same large black bold digits, thickened graduation lines and opaque ink; the source flask and the receiving vessel in L1-L3 all use this scale, with calibrated heights and vessel geometry unchanged.
- In every action step (0.1 s) the water flows physically and continuously, and keeps flowing out while the arm is stationary; spilled and over-poured water cannot be undone. The time mode is labelled dynamic, but like every other task this is only a label: the simulation pauses between two actions ([evaluation.md](../../../docs/evaluation.md#time-modes-and-time-limits)).
- All three levels require grasping the source flask firmly, moving it above the receiving vessel, pouring, righting it, and then standing the source flask upright on the source pad and releasing it.

## Scene and objects

| Object | Description |
|---|---|
| `source` | Graduated conical flask: 134 mm high, mouth inner diameter about 27 mm, graduations 150 / 200 / 250 mL; L1 holds 200 mL of water, L2/L3 hold 250 mL; free rigid body of 0.13 kg standing on the source pad; in L3 at (0.38, 0.34) m, in L1/L2 at a random position (see "Randomisation and splits") |
| `receiver` | A wide-mouth beaker in L1/L2 (91 mm high, mouth inner diameter about 68 mm, graduations 50-250 mL) and an identical conical flask in L3; stands on the receiver pad, static; in L3 at (0.40, 0.17) m, in L1/L2 random; the scale faces the right arm (-y), and in L2 faces the idle observation arm |
| `source_pad`, `receiver_pad` | 2 mm thick circular lab pads, 110 mm diameter; the L1 source pad is 160 mm and both return positions lie on it |
| `water_initial` | Appearance mesh of the initial water surface, used only to display the initial state |

- Vessel collision comes in two sets: rigid-body contact uses hollow ring-shaped convex pieces (13 segments along the height, 24 pieces per ring), and the water uses a closed glass-wall triangle mesh; a single convex hull would seal the mouth.
- The grasp location is on the straight neck of the conical flask, 17 mm below the lip rim. Gripping the lower conical section at the 250 mL level would push the flask downward when it is lifted.
- The gripper uses the real V100 actuation: a `joint7` force limit of 15 N is shared between the two fingers through the follower joint, at most 7.5 N per finger ([robot.md](../../../docs/robot.md)).
- Water: sample spacing 2 mm, density 998 kg/m^3, viscosity coefficient 0.001 (`sph_density`, `sph_viscosity`, from which the scene metadata `water` is derived; the viscosity term is used as kinematic viscosity in m^2/s, about 1000 times that of water, see the "fluids" notes in [architecture.md](../../../docs/architecture.md)); contact between water and the vessel water shell is frictionless, contact with the table and the pads uses their own friction coefficients so spilled water comes to rest; both fluid and rigid substeps are 0.5 ms; each 0.1 s control frame contains 200 substeps, with 4 fixed density projections and 2 fixed divergence projections; surface tension is not simulated, and the outflow velocity is not calibrated against real vessels.
- The ordinary cameras do not draw `water_initial`; they only draw the water surface reconstructed every frame from the measured sample points. Recording and offline review share a transparent water material with refractive index 1.333 and transmittance 1, keeping refraction and reflection; the material parameters are in `water_material` of `task.yaml`.
- All layout parameters are in [task.yaml](task.yaml); the expanded initial scenes are in [scenes/](scenes/).

## Levels

<!-- generated:levels begin -->
| Level | Name | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|---|
| L1 | Pour a flask into a wide-mouth beaker | 15 mm | 8.6° | 210 s | 168 s | dynamic | 0.5 ms | 0.8 |
| L2 | Meter to a mark in a wide-mouth beaker | 15 mm | 8.6° | 230 s | 184 s | dynamic | 0.5 ms | 0.8 |
| L3 | Meter to a mark in a narrow-mouth flask | 15 mm | 8.6° | 240 s | 192 s | dynamic | 0.5 ms | 0.8 |
<!-- generated:levels end -->

Difficulty ladder: L1 only requires pouring all 200 mL into the wide-mouth beaker; L2 requires stopping in time at the 100 or 200 mL mark of the beaker, with a tolerance of +/-15%; L3 replaces the receiver with a conical flask whose mouth is only about 27 mm, which is harder to aim at, and requires stopping at 150 or 200 mL, with a tolerance of +/-10%. The position and orientation tolerances in the table are not used in decisions: the return check uses a fixed 15 mm and verticality threshold (see `pour_returned`).

The L1 time limit of 210 s covers pouring with independently distributed source and receiving vessels, controlled righting, carrying back, setting down and release stabilisation; the reward time is 70 s.

## Goals and scoring

<!-- generated:goals begin -->
**L1**: 2 goal variants (seed 0, test split)

- Variant 0 (`water-return-0`): Pick up the graduated Erlenmeyer flask holding 200 mL of water and pour all of it into the empty wide-mouth beaker on the other lab pad, keeping the flask's lip over its opening and no more than 6 cm above its rim; at least 90% of the water must end up in the wide-mouth beaker and at most 10% may stay in the flask. Then stand the flask you poured from back upright (within 5.7 degrees of vertical) on its own pad, within 15 mm of where it started, release it and leave it untouched for 1 s.
- Variant 1 (`water-return-1`): Pick up the graduated Erlenmeyer flask holding 200 mL of water and pour all of it into the empty wide-mouth beaker on the other lab pad, keeping the flask's lip over its opening and no more than 6 cm above its rim; at least 90% of the water must end up in the wide-mouth beaker and at most 10% may stay in the flask. Then stand the flask upright (within 5.7 degrees of vertical) on its own pad 3.2 cm farther from you than where it started, toward the far end of the table, within 15 mm of that spot; release it and leave it untouched for 1 s.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `grasp_source` | 0.15 | `held` | — | — |
| `above_target` | 0.15 | `pour_above` | `grasp_source` | — |
| `pour_started` | 0.15 | `pour_started` | `above_target` | — |
| `amount_ok` | 0.4 | `pour_amount` | `pour_started` | — |
| `place_back` | 0.15 | `pour_returned` | `amount_ok` | — |

Additional success conditions: `pour_amount`, `pour_returned`; quality metric: `pour_quality`; all variants share these checkpoints.

**L2**: 2 goal variants (seed 0, test split)

- Variant 0 (`water-return-0`): Pick up the graduated Erlenmeyer flask holding 250 mL of water and pour into the empty wide-mouth beaker until its level reaches the 100 mL mark: end between 85 and 115 mL and never go above 115 mL, since poured water cannot be taken back. While pouring, keep the flask's lip over the wide-mouth beaker's opening and no more than 6 cm above its rim. The wide-mouth beaker's printed scale faces your left arm, so you can watch the mouth and the mark with that arm's wrist camera while pouring with the other arm. Then stand the flask you poured from back upright (within 5.7 degrees of vertical) on its own pad, within 15 mm of where it started, release it and leave it untouched for 1 s.
- Variant 1 (`water-return-1`): Pick up the graduated Erlenmeyer flask holding 250 mL of water and pour into the empty wide-mouth beaker until its level reaches the 200 mL mark: end between 170 and 230 mL and never go above 230 mL, since poured water cannot be taken back. While pouring, keep the flask's lip over the wide-mouth beaker's opening and no more than 6 cm above its rim. The wide-mouth beaker's printed scale faces your left arm, so you can watch the mouth and the mark with that arm's wrist camera while pouring with the other arm. Then stand the flask you poured from back upright (within 5.7 degrees of vertical) on its own pad, within 15 mm of where it started, release it and leave it untouched for 1 s.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `grasp_source` | 0.15 | `held` | — | — |
| `above_target` | 0.15 | `pour_above` | `grasp_source` | — |
| `pour_started` | 0.15 | `pour_started` | `above_target` | — |
| `amount_ok` | 0.4 | `pour_amount` | `pour_started` | — |
| `place_back` | 0.15 | `pour_returned` | `amount_ok` | — |

Additional success conditions: `pour_amount`, `pour_returned`; quality metric: `pour_quality`; all variants share these checkpoints.

**L3**: 2 goal variants (seed 0, test split)

- Variant 0 (`water-return-0`): Pick up the graduated Erlenmeyer flask holding 250 mL of water and pour into the empty flask, an identical flask whose mouth is only about 27 mm wide, until its level reaches the 150 mL mark on its printed scale, which faces your right arm: end between 135 and 165 mL and never go above 165 mL. While pouring, keep the pouring lip over the empty flask's mouth and no more than 6 cm above it. Then stand the flask you poured from back upright (within 5.7 degrees of vertical) on its own pad, within 15 mm of where it started, release it and leave it untouched for 1 s.
- Variant 1 (`water-return-1`): Pick up the graduated Erlenmeyer flask holding 250 mL of water and pour into the empty flask, an identical flask whose mouth is only about 27 mm wide, until its level reaches the 200 mL mark on its printed scale, which faces your right arm: end between 180 and 220 mL and never go above 220 mL. While pouring, keep the pouring lip over the empty flask's mouth and no more than 6 cm above it. Then stand the flask you poured from back upright (within 5.7 degrees of vertical) on its own pad, within 15 mm of where it started, release it and leave it untouched for 1 s.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `grasp_source` | 0.15 | `held` | — | — |
| `above_target` | 0.15 | `pour_above` | `grasp_source` | — |
| `pour_started` | 0.15 | `pour_started` | `above_target` | — |
| `amount_ok` | 0.4 | `pour_amount` | `pour_started` | — |
| `place_back` | 0.15 | `pour_returned` | `amount_ok` | — |

Additional success conditions: `pour_amount`, `pour_returned`; quality metric: `pour_quality`; all variants share these checkpoints.
<!-- generated:goals end -->

- `above_target` (`pour_above`): the lowest point of the source flask's mouth is inside the receiving vessel's mouth (horizontal distance less than the mouth radius) and 0-60 mm above the plane of the receiver's rim.
- `pour_started`: the receiving vessel holds more than 0.5 mL of water.
- `amount_ok` (`pour_amount`): in L1 the received amount must be at least 90% of the initial water and the flask must keep no more than 10%; in L2/L3 the difference between the received amount and the target must be within tolerance x target, and the peak received amount must not exceed (1 + tolerance) x target.
- `place_back` (`pour_returned`): the source flask is upright (vertical component of the flask axis above 0.995, within about 5.7 degrees), released, within 15 mm of the return target, and still for 1 s. These two thresholds are fixed values and do not read the level's `tolerance_m` / `tolerance_rad`.
- The L1 target's `target_volume_ml` (180) is not used in any L1 check: the water mechanism uses it to record the time the target amount was first reached (`first_target_time_s`).
- Success: P = 1, `pour_amount` and `pour_returned` still hold at the end, and there is no protective stop. The target's `pass` is 0, so quality does not affect success.
- Quality metric `pour_quality`: in L1 it is received fraction x (1 - spilled fraction); in L2/L3 the metering error max(|received - target|, peak - target) / target is scored with the tolerance kernel and multiplied by (1 - spilled fraction). Water that leaves both vessels and falls to within 6 mm of the table counts as spilled and can only increase; the received peak can also only increase, and pouring water back out after overshooting cannot cancel it. For the definitions of P, Q and SR see [evaluation.md](../../../docs/evaluation.md).

## Randomisation and splits

- In L1 the source flask is sampled independently with x/y in [0.28, 0.42] m, and the receiving beaker with x in [0.32, 0.44] m, y in [0.08, 0.24] m. Each pad, initial water body and return target are updated with it, so the relative position of source and destination varies with the seed. The depth limit of the source flask leaves room for the variant 1 return target at +32 mm. At least 10 mm is left between the two pads, with at most 256 attempts, and failure is reported explicitly. L2 uses a position domain of the same width, and additionally swaps the pouring side left and right at random, with the scale facing the idle observation arm; L3 keeps the original layout.
- Target variants: in L1, return to the original position or return to a position offset 32 mm toward +x (away from the robot); L2 uses 100 / 200 mL and L3 uses 150 / 200 mL, and the tolerance bands of the two targets at one level do not overlap.
- The train/test split only changes the vessel asset names and asset-pool labels; the meshes are identical.

## Design notes

- **Continuous water, not rigid balls**: the water amount is by volume, with pressure and viscosity, and outflow, splashing and the liquid surface all come from the same fluid field; there are no particles as bodies in the scene.
- **SPH rather than MPM**: Newton's implicit MPM compresses volume too much in a thin-wall static-load comparison, so SPH is used. The DFSPH velocity projection allows a large fluid step; the fixed iteration budget does not guarantee convergence to a specified density error. The projection equations follow [Genesis](https://github.com/Genesis-Embodied-AI/genesis-world/blob/98c75e99e74a451e0076c49481e7e98ab3c81d5b/genesis/engine/solvers/sph_solver.py) and are ported to Warp by the solver; Genesis is not run; there is no pressure warm start. Up to 128 neighbours and gradients are cached per substep, falling back to a full hash-grid query on overflow without truncating neighbours; the grid is rebuilt before CUDA graph replay; within a rigid substep the query range is extended by the measured particle displacement while neighbours are still filtered by the original interaction radius. Rigid and fluid substeps are both 0.5 ms; MuJoCo uses the Newton solver with an iteration cap of 100 and keeps the solver's convergence tolerance; action and control targets remain at 10 Hz and 200 Hz.
- **Vessels calibrated to the printed scale**: the volume and graduations of the original models do not match. At import the model is stretched piecewise only along the vertical so that the integrated cavity volume below each original graduation line equals the labelled value exactly; the reference card is drawn at the same heights.
- **Scale facing the arm**: the receiving vessel is rotated so the scale faces -y; in L2 the idle wrist camera can view the scale and the vessel mouth from the side of the receiver before pouring, and the left-right pouring layout changes the scale direction with it.
- **Grip force**: a neck grip of about 9 N lets the flask rotate between the fingers at large tilt angles. The gripper limit is 20 N per side; hand contact force on the flask above 50 N is counted as one hand-pressure event ([evaluation.md](../../../docs/evaluation.md#protective-stop-and-contact-incidents)).
- **Native collision candidate capacity**: with the full arm, finger pads and wrist hardware, the broad-phase candidates exceed 2048 rows during pouring (the rigid-body solver's `nconmax` allocates the candidate and the final contact arrays together) and 4096 rows also overflows, so the CCD kernel went out of bounds; the task therefore sets `nconmax` to 8192 to keep all candidates. Constraint capacity, materials, force thresholds and scoring are unchanged.
- **Irreversible metering**: both the spilled amount and the received peak only increase, so an overshoot cannot be corrected by pouring water back.
- **Enlarged L1 source pad**: the bottoms of the flask at both return positions lie completely on the same 160 mm source pad, so the pad under the receiving vessel is never mistaken for a free return location.

## Assets and regeneration

| Asset | Generator |
|---|---|
| `tasks/c2/glassware-v2/`: conical flask and beaker GLBs (large bold scale), 200 / 250 mL initial water-surface GLBs, `manifest.json` (cavity profiles, graduation heights and calibration), reference cards `target-L<level>-<variant>.png` | `scripts/assets/prepare-c2-glassware.py <laboratory-glassware-set.zip>`; without the archive it only rebuilds the printing on the existing vessels |
| `tasks/c2/lab-pad-v1/`: lab pad appearance | `scripts/assets/prepare-c2-lab-pads.py` |

The reference card (the target's `views` image, not part of the policy observation, for review only) shows the target water amount and the return position, drawn by `prepare-c2-glassware.py` per level and water amount. After changing the vessels, the target water amount or the return position, regenerate and publish a new asset version ([assets.md](../../../docs/assets.md)). The vessel models come from an archive supplied by the user, and the manifest records that no licence was shipped with them.

The original scale was hard to read in the wrist cameras, because the thin original font shared the transparent glass material and had too little contrast in low-sample images. The digits and thick lines are therefore redrawn in DejaVu Sans Bold at the original UV-calibrated positions, with ink regions that do not transmit light; only the material texture is updated, and the exported mesh is reloaded to check that vertices, triangles and UVs are unchanged.
