# S2 Brush Calligraphy

The robot picks up a brush and writes characters in the rice-paper grid boxes. L1 traces one character along a grey outline, L2 writes two characters following a stroke-order card on the table, and L3 copies four characters from a copybook on the table onto blank boxes (no outline on the paper) and then stands the brush back in the holder. The task tests vision, precision and long-horizon execution.

## Overview

- The rice paper is 240 x 260 mm, centred at (0.30, 0) m. Each character has its own box and is scored only inside that box; there is no global registration. The paper size and position are defined in `__init__.py`, and the ink field UV (`ink.py`, `brush.py`) is built for the same size, so changing the paper means changing all of these.
- The paper surface height is computed from the hashed pose of the `paper` rigid body and the paper size. The ink field, the lift-off test and the pen-down depth all use this height; descriptive metadata cannot change scoring.
- The brush is a physically graspable rigid handle. Ink deposition is computed by the `Brush` mechanism (`brush.py`) from the measured tip position and handle direction; the bristles are not simulated as a soft body.
- Ink is written into a GPU ink field covering the whole paper at 2 pixels per millimetre. Scoring and the paper seen by the ordinary cameras use the same ink field.
- In L1 the brush lies on a wooden rack. In L2/L3 the brush stands handle-down, bristles-up in a pen holder and must be turned over before writing; L3 also requires returning the brush to the holder after writing.

## Scene and objects

| Object | Description |
|---|---|
| `paper` | Rice paper 240 x 260 x 2 mm, static; printed with rice-grid character boxes, plus a grey tracing outline in L1/L2 |
| `brush` | Brush, 0.025 kg, 200 mm long, tip at local (0, 0, -0.1) m; the only collision body is the rigid handle, the bristles do not collide |
| `brush_rack` (L1) | Wooden brush rack with two open cradles at (0.14, -0.04) m; the brush lies across them |
| `brush_holder` (L2/L3) | Hollow wooden pen holder: 60 mm high, 52 mm outer diameter, 42 mm inner diameter, 5 mm floor, at (0.24, 0.20) m; the brush stands handle-down, bristles-up |
| `stroke_order_card` (L2) | Static stroke-order card, 240 x 260 mm (depth x lateral), to the right of the paper at (0.30, -0.28) m, printed only with the selected variant: one row per character (labelled `LEFT BOX` / `RIGHT BOX`, matching the two boxes on the paper), one numbered cell per stroke; cell k shows the first k strokes with stroke k in blue; the card text is in English |
| `copybook` (L3) | Tabletop copybook, 240 x 260 mm, at (0.30, -0.29) m, printed only with the black model characters of the selected variant |

- Boxes: L1 has one 120 mm box at the paper centre; L2 has two 90 mm boxes at y = +/-0.05 m; L3 has four 70 mm boxes in a 2 x 2 layout (x = 0.26 / 0.34 m, y = +/-0.04 m). `char_centers_m` lists the box centres in writing order; in L3 the far (upper) row is written first, then the near (lower) row, each row left to right, so the copybook reading order matches the instruction.
- Glyphs come from Hanzi Writer Data (`tasks/c1/handwriting/`) and are scaled to 0.8 times the box side; the top of a character points toward +x, away from the robot. The copybook and the tracing outline use the same fixed-source full stroke outlines, which keep entry and exit shapes, left and right falling strokes, hooks, turns and stroke-width variation; stroke order, the stroke geometry used for scoring and the scoring centrelines use the corresponding centrelines. The paper, the tabletop copybook, the L2 stroke-order card, the per-stroke reference views (`goal["views"]`, not part of the policy observation) and the blank ink field seen by the ordinary cameras all share these outlines; the actual ink comes only from the measured motion of the brush tip.
- The brush mechanism is based on `solver.runtime.BrushSimulation`: 32 simplified bristle bundles with pressure-dependent spreading and friction memory; the brush is always fully inked (`depletion = 0`), with ink rate `ink_rate` 28 and a maximum tilt of 30 degrees. The 10 Hz measured pose segments are subdivided into 10 ms brush steps; this is interpolation, not additional measurement.
- Gripping the thin handle: 0.5 ms substeps, 80 CG solver iterations, `mujoco_impratio` 1000, handle `contact_dimension` 6, fingertip rolling friction 0.002 and a 3 N grip preload, which keep the handle from spinning about the grip axis.
- All three work cameras use the shared workbench's real-rig calibration; there is no separate top-down camera for the paper. Layout parameters are in [task.yaml](task.yaml); the expanded initial scenes are in [scenes/](scenes/).

## Levels

<!-- generated:levels begin -->
| Level | Name | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|---|
| L1 | Trace one character | 5 mm | 11.5° | 90 s | 72 s | static | 0.5 ms | 0.8 |
| L2 | Two characters in stroke order | 3.5 mm | 11.5° | 200 s | 160 s | static | 0.5 ms | 0.8 |
| L3 | Copy four characters without tracing guides | 2.5 mm | 11.5° | 610 s | 488 s | static | 0.5 ms | 0.8 |
<!-- generated:levels end -->

Difficulty ladder: L1 traces one random single character of 1 to 3 strokes along the outline, stroke order free, tolerance radius 5 mm. L2 writes two characters; the stroke-order card on the table gives the order stroke by stroke, stroke order is scored, tolerance 3.5 mm. L3 has only blank rice-grid boxes on the paper; four characters must be copied from the copybook on the table and the brush returned afterwards, tolerance 2.5 mm. The position tolerance in the table is the tolerance radius r of the ink scoring; the orientation tolerance is not used in any decision, and the tilt limit of the brush is the 30 degrees of the brush model (`brush.py`). L3 also scores stroke order, but the copybook only prints the model characters in one colour without the order, so the instruction asks for standard stroke order with one touch per stroke.

## Goals and scoring

<!-- generated:goals begin -->
**L1**: 2 goal variants (seed 0, test split)

- Variant 0 (`copybook_0`): Pick up the calligraphy brush lying on the small wooden rack between you and the rice paper, and trace the grey Chinese character "大" printed in the box on the paper. The brush is always inked: it marks the paper only while its hair tip is pressed just below the paper surface (about 0.5 mm is enough) with the handle within 30 degrees of vertical, hair down. Cover every grey stroke, keep all ink on the printed strokes and inside the box, and finish with the brush lifted off the paper.
- Variant 1 (`copybook_1`): Pick up the calligraphy brush lying on the small wooden rack between you and the rice paper, and trace the grey Chinese character "下" printed in the box on the paper. The brush is always inked: it marks the paper only while its hair tip is pressed just below the paper surface (about 0.5 mm is enough) with the handle within 30 degrees of vertical, hair down. Cover every grey stroke, keep all ink on the printed strokes and inside the box, and finish with the brush lifted off the paper.

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `stroke_0` | 0.3 | `brush_stroke` | — | judged at the end only |
| `stroke_1` | 0.3 | `brush_stroke` | — | judged at the end only |
| `stroke_2` | 0.3 | `brush_stroke` | — | judged at the end only |
| `box_0` | 0.1 | `brush_in_box` | `stroke_0`, `stroke_1`, `stroke_2` | judged at the end only |

Additional success conditions: none; quality metric: `brush_quality`; all variants share these checkpoints.

**L2**: 2 goal variants (seed 0, test split)

- Variant 0 (`copybook_0`): Take the calligraphy brush standing hair-up in the round wooden pen holder left of the rice paper, turn it hair-down, and trace the grey Chinese characters "心中" printed on the paper, the first in the left box and the second in the right box. Write in the stroke order shown on the printed stroke-order card on the table to your right: its rows match the boxes, and frame N shows the character after N strokes, stroke N in blue. Draw each stroke as one continuous touch, hair tip about 0.5 mm below the paper and handle within 30 degrees of vertical; lift between strokes and touch the paper nowhere else. Keep all ink on the printed strokes and inside each box, and finish with the brush lifted.
- Variant 1 (`copybook_1`): Take the calligraphy brush standing hair-up in the round wooden pen holder left of the rice paper, turn it hair-down, and trace the grey Chinese characters "下天" printed on the paper, the first in the left box and the second in the right box. Write in the stroke order shown on the printed stroke-order card on the table to your right: its rows match the boxes, and frame N shows the character after N strokes, stroke N in blue. Draw each stroke as one continuous touch, hair tip about 0.5 mm below the paper and handle within 30 degrees of vertical; lift between strokes and touch the paper nowhere else. Keep all ink on the printed strokes and inside each box, and finish with the brush lifted.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `stroke_0` | 0.075 | `brush_stroke` | — | judged at the end only |
| `stroke_1` | 0.075 | `brush_stroke` | — | judged at the end only |
| `stroke_2` | 0.075 | `brush_stroke` | — | judged at the end only |
| `stroke_3` | 0.075 | `brush_stroke` | — | judged at the end only |
| `box_0` | 0.05 | `brush_in_box` | `stroke_0`, `stroke_1`, `stroke_2`, `stroke_3` | judged at the end only |
| `order_0` | 0.15 | `brush_order` | `stroke_0`, `stroke_1`, `stroke_2`, `stroke_3` | judged at the end only |
| `stroke_4` | 0.075 | `brush_stroke` | — | judged at the end only |
| `stroke_5` | 0.075 | `brush_stroke` | — | judged at the end only |
| `stroke_6` | 0.075 | `brush_stroke` | — | judged at the end only |
| `stroke_7` | 0.075 | `brush_stroke` | — | judged at the end only |
| `box_1` | 0.05 | `brush_in_box` | `stroke_4`, `stroke_5`, `stroke_6`, `stroke_7` | judged at the end only |
| `order_1` | 0.15 | `brush_order` | `stroke_4`, `stroke_5`, `stroke_6`, `stroke_7` | judged at the end only |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `stroke_0` | 0.1 | `brush_stroke` | — | judged at the end only |
| `stroke_1` | 0.1 | `brush_stroke` | — | judged at the end only |
| `stroke_2` | 0.1 | `brush_stroke` | — | judged at the end only |
| `box_0` | 0.05 | `brush_in_box` | `stroke_0`, `stroke_1`, `stroke_2` | judged at the end only |
| `order_0` | 0.15 | `brush_order` | `stroke_0`, `stroke_1`, `stroke_2` | judged at the end only |
| `stroke_3` | 0.075 | `brush_stroke` | — | judged at the end only |
| `stroke_4` | 0.075 | `brush_stroke` | — | judged at the end only |
| `stroke_5` | 0.075 | `brush_stroke` | — | judged at the end only |
| `stroke_6` | 0.075 | `brush_stroke` | — | judged at the end only |
| `box_1` | 0.05 | `brush_in_box` | `stroke_3`, `stroke_4`, `stroke_5`, `stroke_6` | judged at the end only |
| `order_1` | 0.15 | `brush_order` | `stroke_3`, `stroke_4`, `stroke_5`, `stroke_6` | judged at the end only |

Additional success conditions: none; quality metric: `brush_quality`.

**L3**: 2 goal variants (seed 0, test split)

- Variant 0 (`copybook_0`): Take the calligraphy brush standing hair-up in the round wooden pen holder left of the rice paper and turn it hair-down. Copy the four Chinese characters "言而有信" from the printed copybook on the table to your right into the four empty boxes on the paper, at the same size and place: first two characters in the far row, last two in the near row, each row left to right. Use standard stroke order, one continuous touch per stroke, hair tip about 0.5 mm below the paper and handle within 30 degrees of vertical; keep all ink inside each box. Then stand the brush in the holder handle-end down on its bottom, release it and leave it still for 1 s.
- Variant 1 (`copybook_1`): Take the calligraphy brush standing hair-up in the round wooden pen holder left of the rice paper and turn it hair-down. Copy the four Chinese characters "心平气和" from the printed copybook on the table to your right into the four empty boxes on the paper, at the same size and place: first two characters in the far row, last two in the near row, each row left to right. Use standard stroke order, one continuous touch per stroke, hair tip about 0.5 mm below the paper and handle within 30 degrees of vertical; keep all ink inside each box. Then stand the brush in the holder handle-end down on its bottom, release it and leave it still for 1 s.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `stroke_0` | 0.019 | `brush_stroke` | — | judged at the end only |
| `stroke_1` | 0.019 | `brush_stroke` | — | judged at the end only |
| `stroke_2` | 0.019 | `brush_stroke` | — | judged at the end only |
| `stroke_3` | 0.019 | `brush_stroke` | — | judged at the end only |
| `stroke_4` | 0.019 | `brush_stroke` | — | judged at the end only |
| `stroke_5` | 0.019 | `brush_stroke` | — | judged at the end only |
| `stroke_6` | 0.019 | `brush_stroke` | — | judged at the end only |
| `box_0` | 0.023 | `brush_in_box` | `stroke_0`, `stroke_1`, `stroke_2`, `stroke_3`, `stroke_4`, `stroke_5`, `stroke_6` | judged at the end only |
| `order_0` | 0.068 | `brush_order` | `stroke_0`, `stroke_1`, `stroke_2`, `stroke_3`, `stroke_4`, `stroke_5`, `stroke_6` | judged at the end only |
| `stroke_7` | 0.023 | `brush_stroke` | — | judged at the end only |
| `stroke_8` | 0.023 | `brush_stroke` | — | judged at the end only |
| `stroke_9` | 0.023 | `brush_stroke` | — | judged at the end only |
| `stroke_10` | 0.023 | `brush_stroke` | — | judged at the end only |
| `stroke_11` | 0.023 | `brush_stroke` | — | judged at the end only |
| `stroke_12` | 0.023 | `brush_stroke` | — | judged at the end only |
| `box_1` | 0.023 | `brush_in_box` | `stroke_7`, `stroke_8`, `stroke_9`, `stroke_10`, `stroke_11`, `stroke_12` | judged at the end only |
| `order_1` | 0.068 | `brush_order` | `stroke_7`, `stroke_8`, `stroke_9`, `stroke_10`, `stroke_11`, `stroke_12` | judged at the end only |
| `stroke_13` | 0.023 | `brush_stroke` | — | judged at the end only |
| `stroke_14` | 0.023 | `brush_stroke` | — | judged at the end only |
| `stroke_15` | 0.023 | `brush_stroke` | — | judged at the end only |
| `stroke_16` | 0.023 | `brush_stroke` | — | judged at the end only |
| `stroke_17` | 0.023 | `brush_stroke` | — | judged at the end only |
| `stroke_18` | 0.023 | `brush_stroke` | — | judged at the end only |
| `box_2` | 0.023 | `brush_in_box` | `stroke_13`, `stroke_14`, `stroke_15`, `stroke_16`, `stroke_17`, `stroke_18` | judged at the end only |
| `order_2` | 0.068 | `brush_order` | `stroke_13`, `stroke_14`, `stroke_15`, `stroke_16`, `stroke_17`, `stroke_18` | judged at the end only |
| `stroke_19` | 0.015 | `brush_stroke` | — | judged at the end only |
| `stroke_20` | 0.015 | `brush_stroke` | — | judged at the end only |
| `stroke_21` | 0.015 | `brush_stroke` | — | judged at the end only |
| `stroke_22` | 0.015 | `brush_stroke` | — | judged at the end only |
| `stroke_23` | 0.015 | `brush_stroke` | — | judged at the end only |
| `stroke_24` | 0.015 | `brush_stroke` | — | judged at the end only |
| `stroke_25` | 0.015 | `brush_stroke` | — | judged at the end only |
| `stroke_26` | 0.015 | `brush_stroke` | — | judged at the end only |
| `stroke_27` | 0.015 | `brush_stroke` | — | judged at the end only |
| `box_3` | 0.023 | `brush_in_box` | `stroke_19`, `stroke_20`, `stroke_21`, `stroke_22`, `stroke_23`, `stroke_24`, `stroke_25`, `stroke_26`, `stroke_27` | judged at the end only |
| `order_3` | 0.068 | `brush_order` | `stroke_19`, `stroke_20`, `stroke_21`, `stroke_22`, `stroke_23`, `stroke_24`, `stroke_25`, `stroke_26`, `stroke_27` | judged at the end only |
| `brush_returned` | 0.1 | `brush_returned` | — | judged at the end only |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `stroke_0` | 0.034 | `brush_stroke` | — | judged at the end only |
| `stroke_1` | 0.034 | `brush_stroke` | — | judged at the end only |
| `stroke_2` | 0.034 | `brush_stroke` | — | judged at the end only |
| `stroke_3` | 0.034 | `brush_stroke` | — | judged at the end only |
| `box_0` | 0.023 | `brush_in_box` | `stroke_0`, `stroke_1`, `stroke_2`, `stroke_3` | judged at the end only |
| `order_0` | 0.068 | `brush_order` | `stroke_0`, `stroke_1`, `stroke_2`, `stroke_3` | judged at the end only |
| `stroke_4` | 0.027 | `brush_stroke` | — | judged at the end only |
| `stroke_5` | 0.027 | `brush_stroke` | — | judged at the end only |
| `stroke_6` | 0.027 | `brush_stroke` | — | judged at the end only |
| `stroke_7` | 0.027 | `brush_stroke` | — | judged at the end only |
| `stroke_8` | 0.027 | `brush_stroke` | — | judged at the end only |
| `box_1` | 0.023 | `brush_in_box` | `stroke_4`, `stroke_5`, `stroke_6`, `stroke_7`, `stroke_8` | judged at the end only |
| `order_1` | 0.068 | `brush_order` | `stroke_4`, `stroke_5`, `stroke_6`, `stroke_7`, `stroke_8` | judged at the end only |
| `stroke_9` | 0.034 | `brush_stroke` | — | judged at the end only |
| `stroke_10` | 0.034 | `brush_stroke` | — | judged at the end only |
| `stroke_11` | 0.034 | `brush_stroke` | — | judged at the end only |
| `stroke_12` | 0.034 | `brush_stroke` | — | judged at the end only |
| `box_2` | 0.023 | `brush_in_box` | `stroke_9`, `stroke_10`, `stroke_11`, `stroke_12` | judged at the end only |
| `order_2` | 0.068 | `brush_order` | `stroke_9`, `stroke_10`, `stroke_11`, `stroke_12` | judged at the end only |
| `stroke_13` | 0.017 | `brush_stroke` | — | judged at the end only |
| `stroke_14` | 0.017 | `brush_stroke` | — | judged at the end only |
| `stroke_15` | 0.017 | `brush_stroke` | — | judged at the end only |
| `stroke_16` | 0.017 | `brush_stroke` | — | judged at the end only |
| `stroke_17` | 0.017 | `brush_stroke` | — | judged at the end only |
| `stroke_18` | 0.017 | `brush_stroke` | — | judged at the end only |
| `stroke_19` | 0.017 | `brush_stroke` | — | judged at the end only |
| `stroke_20` | 0.017 | `brush_stroke` | — | judged at the end only |
| `box_3` | 0.023 | `brush_in_box` | `stroke_13`, `stroke_14`, `stroke_15`, `stroke_16`, `stroke_17`, `stroke_18`, `stroke_19`, `stroke_20` | judged at the end only |
| `order_3` | 0.068 | `brush_order` | `stroke_13`, `stroke_14`, `stroke_15`, `stroke_16`, `stroke_17`, `stroke_18`, `stroke_19`, `stroke_20` | judged at the end only |
| `brush_returned` | 0.1 | `brush_returned` | — | judged at the end only |

Additional success conditions: `brush_returned`; quality metric: `brush_quality`.
<!-- generated:goals end -->

- `stroke_k` (`brush_stroke`): at least 80% of the target centreline (rasterised at 2 mm line width) lies within r of the ink; of the ink near this stroke (within 3r), no more than 20% is farther than r from every target stroke; and the brush tip has left the paper (more than 1 mm above the surface, no contact) and the ink pixel count has not changed for at least 0.5 s. In L3 the target centrelines are first aligned to the ink per character (see the design notes, "L3 per-character alignment").
- `box_i` (`brush_in_box`): of the ink assigned to this character by nearest character centre, at least 95% lies inside its box; the prerequisite is all `stroke_k` of the character, so stray ink dots score nothing.
- `order_i` (`brush_order`, from L2): each pen-down contact segment is assigned to the nearest target stroke. When every stroke of the character is written exactly once, tau = 1 - 4 x inversions / (n(n - 1)) is computed from the inversion count and must be at least 0.8; a single-stroke character written exactly once scores 1, and extra or missing strokes still score 0. The prerequisites are the same as for `box_i`: if the strokes are not right, scribbles with the right stroke count earn no order score either.
- `brush_returned` (L3): all strokes reach their coverage; the brush is released and not touching the robot; the handle points down (within about 41 degrees of vertical), the tail is within 4 mm of the holder floor, and the handle is within 20 mm radius of the axis at both the floor and the rim of the holder; there is real supporting contact between brush and holder; and it stays still for 1 s. It is also the L3 success condition and is re-checked on success.
- Weights are split equally across characters. Within a character, L1 gives strokes 0.9 and box 0.1; from L2 on, strokes 0.6, box 0.1, order 0.3; L3 multiplies everything by 0.9 and adds 0.1 for returning the brush.
- All checkpoints are evaluated only at the end; S2 has no non-terminal checkpoints, so every step from the first sample is evaluated and the first time a checkpoint is met is latched: `box_i` may already hold at the moment all strokes of the character are met, and ink that crosses the box afterwards does not revoke it (the quality metric and the success condition still look at the final ink).
- Quality metric `brush_quality`: per character, a tolerance F-score is computed inside the box, with precision the fraction of ink within r of the 4 mm wide target band and recall the fraction of the target band within r of the ink, then averaged over characters (L3 uses the target band after per-character alignment). The goal sets no `pass`, so success requires Q = 1: any ink outside the tolerance band makes Q less than 1, and SR can be 0 even when P = 1. For the definitions of P, Q and SR see [evaluation.md](../../../docs/evaluation.md).

## Randomisation and splits

- The target text and the box positions use independent seeded random streams; each seed provides two target variants with different texts. The same version, seed, level, split and variant rebuild the same problem.
- L1 draws one character with 1 to 3 strokes from 一 (one), 二 (two), 三 (three), 十 (ten), 人 (person), 大 (big), 上 (up), 下 (down), 土 (earth), 工 (work), 口 (mouth), 山 (mountain); the box centre is shifted by up to +/-8 mm in x and y.
- L2 adds 木 (tree), 水 (water), 火 (fire), 日 (sun), 月 (moon), 天 (sky), 中 (middle), 云 (cloud), 文 (writing), 心 (heart), 手 (hand) to the L1 set and draws two different characters with 4 to 8 strokes in total; the two boxes are shifted together by up to +/-8 mm in x and y.
- L3 has at most 28 strokes in total, and the four boxes are shifted together by up to +/-3 mm in x and y. The training phrases are 一心一意 (wholeheartedly), 一帆风顺 (smooth sailing), 一日千里 (rapid progress), 三心二意 (half-hearted), 大公无私 (selfless), 天长地久 (everlasting), 自力更生 (self-reliance), 百发百中 (hit every time), 山清水秀 (beautiful scenery), 日新月异 (changing daily), 万众一心 (united as one), 五光十色 (colourful); the test phrases are 四平八稳 (steady and stable), 心平气和 (calm and composed), 学有所成 (successful in study), 言而有信 (keeping one's word). The two sets do not overlap.
- The boxes, tracing outline, stroke-order card, per-stroke reference views, tabletop copybook and scoring centrelines all share the sampled glyphs and positions. L1 and L2 apply no extra registration to the measured ink; L3 only applies a per-character translation and uniform scale registration, without changing the time limit, stroke order or quality bar. The sampled text and positions are part of the configuration hash.
- Train and test share the brush appearance; L3 isolates the phrase, not the font style. The glyphs come from a fixed upstream version, and each JSON's digest and stroke count are recorded in the published asset manifest.

## Design notes

- **Reduced-order brush, no bristle simulation**: contact between individual bristles and the paper is not simulated. The reduced brush reads only the measured tip and handle direction, so the result is deterministic and reproducible; the price is that the bristles exert no reaction force on the paper and there is no ink bleeding on the paper.
- **Always fully inked**: no dipping is needed; the ink width depends only on press depth, tilt and stroke motion. Visible ink uses 3 times the optical density and a deep black pigment, leaving the measured deposit, stroke extent and scoring unchanged. The ink rate `ink_rate` is 28; with a press of only 0.5 mm (`writing_depth_m`) strokes stay thin, and the L3 tolerance radius is only 2.5 mm.
- **Boxes as registration**: each character is scored only inside its own box, L1 and L2 apply no global translation registration, and writing outside the box is penalised by design. Filling a box completely gives high recall but very low precision, so quality is close to 0. `box_i` is judged against the printed box at every level.
- **L3 per-character alignment**: L3 has no tracing outline and the copy follows the tabletop copybook with a tolerance of only 2.5 mm (3.6% of the 70 mm box side), so translating or enlarging a whole character by a few millimetres would fail whole strokes even though the shape is right. Before scoring, each character gets a translation (at most 10 mm in x and y) and a uniform scale about the box centre (0.85 to 1.15) that maximise the tolerance F-score between its ink and the target centrelines (first on a 1 mm / 0.05 grid, then refined at 0.5 mm / 0.0125, ties resolved toward the smallest transform). Stroke coverage, out-of-box ink, stroke-order assignment and quality are then all computed against the aligned target (`brush.align_character`). The fit is redone only when the brush is off the paper and the ink changed, takes about 0.6 s each time, and its result is stored in the mechanism state `char_alignment`. A wrong character still fails, and deviations beyond the range are still penalised.
- **Judge after the pen lifts**: the stroke check requires the tip off the paper and the ink still for 0.5 s, so the episode does not end early while the brush is still pressed on the paper.
- **L3 model characters on the table**: the writing paper only has blank rice-grid boxes; the model characters are printed on the tabletop copybook next to it, visible to the ordinary cameras.
- **L2 stroke order on the table**: the policy observation carries no reference images, and the L2 stroke order and stroke boundaries would otherwise be visible only in the per-stroke reference views, while the tracing outline on the paper is a single colour and shows neither. Because the order checkpoints are 30% of L2, a static stroke-order card (`glyphs.stroke_order_recipe`, the same outlines as the tracing) is placed to the right of the paper, drawn in the robot's reading direction with the card yawed by -90 degrees so it is fully visible in the top camera; the instruction only points to this card.
- **L2/L3 turning the brush over**: a brush standing bristles-up must be rotated 180 degrees before it can write. A handover between the two arms is one way to do this; the grasp used for writing must allow the whole text to be written, and both arms need joint margin at the handover pose.
- **Appearance separate from scoring**: rice-paper fibres, ink density and a slight edge bleed of at most 0.25 mm radius (`appearance.py`) are derived only from the measured ink field and are used for rendering; the ink field used for scoring is unchanged.

## Assets and regeneration

| Asset | Generator |
|---|---|
| `tasks/c1/brush.glb`, `brush-collision.json`, `holder-60mm.glb`, `holder-collision.json`, `manifest.json` | `scripts/assets/prepare-c1-brush.py <brush GLB>`: imports a supplied brush, normalises it to 200 mm and generates the hollow pen holder (a floor cylinder plus 24 hollow wall segments as collision bodies) |
| `tasks/c1/rack.glb`, `rack-collision.json`, `rack-manifest.json` | `scripts/assets/prepare-c1-rack.py` |
| `tasks/c1/handwriting/`: Hanzi Writer Data stroke centrelines and full outlines of the characters used, Arphic Public License (with `ARPHICPL.TXT`) | `scripts/assets/import-c1-glyphs.py`: pins the Hanzi Writer Data revision, validates and records the raw JSON digests and stroke counts |

To change the characters, add the new characters' JSON files to `handwriting/` and publish a new asset version ([assets.md](../../../docs/assets.md)). The brush model is a supplied attachment, and its manifest records that no licence was shipped with it. The brush and ink parameters are model parameters, not measurements of a real brush and rice paper.
