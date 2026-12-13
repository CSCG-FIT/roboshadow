# S4 Order Picking

The robot takes products off a two-level shelf according to a shopping list and puts them into a steel tray in front of the shelf. In L3 the list is a pictorial menu lying on the table, which must be inspected from close up, and some products must be excluded or skipped because they are out of stock. The task tests visual recognition, long-horizon execution and active observation (the L3 menu).

## Overview

- An open two-level wooden shelf stands in the middle of the table, toward the back, with its opening at x = 0.46 m; a steel tray is centred in front of the shelf. Products stand on the two shelf boards with four slots per level; L3 has one extra product in the back row.
- In L1 and L2 the list is written in the English instruction (`quantity x product name`, with the product name matching the name printed on the front of the package); the instruction also says the products go into the steel tray in front of the cabinet and that the tray must contain only these products. In L3 the list is a 300 x 220 mm pictorial menu lying flat on the table, using large product pictures, English quantity labels and explicit out-of-stock / excluded text; the instruction only says on which side the menu lies, that it must be inspected from close up (distance, dwell time and lift height come from the same constants that `list_inspected` uses) and what the three label types on the menu mean. The product catalogue `layout.products` is in task.yaml.
- Listed products must be placed entirely in the tray and stay still after release; the tray must not contain extra or wrong products. Package orientation and position in the tray are not scored.
- The shelf is open only at the front with a clear height of 160 mm between levels, so products can only be reached in and pulled out horizontally from the front.

## Scene and objects

| Object | Description |
|---|---|
| `shelf_*` | Two-level open wooden cabinet, static: three shelves, two side panels and a back panel, no centre divider; 500 mm wide, 220 mm deep, 376 mm high. The whole cabinet is shifted back by `layout.cabinet_shift_x_m` (80 mm) so the opening is at x = 0.46 m; the shelves use the default 0.1 mm rolling friction |
| `basket_*` | Steel tray, five static pieces (floor and four walls): outer size 220 x 300 x 44.5 mm, centre `layout.tray_xy_m` (0.245, 0); the 199 x 279 mm inner floor is the scoring region `basket` |
| `product_<slot>` | Products, each 90 mm high and 65 g. Bottles: orange juice, apple juice, milk, water (diameter about 34-38 mm); boxes: oat snack, soap, mint gum, lemon gum (about 31-36 x 38-47 mm) |
| `paper_list` (L3) | Pictorial menu card, 300 x 220 x 0.8 mm, 18 g, lying flat on the table at (0.44, 0.425), with the picture orientation aligned to the top camera image; it is a dynamic object and is not fixed to the table |

Shelf slots: four per level, front row at x = 0.505 m, y from +0.15 to -0.15 m in 0.10 m steps, lower level first and then upper level; the ninth product is in the lower-level back row at x = 0.585 m, directly behind the first one.

| Level | Stock | Valid order |
|---|---|---|
| L1 | Four products on the lower level, four SKUs in random arrangement | One each of two SKUs |
| L2 | Eight products on two levels, seven SKUs plus one duplicate | Five items, including one SKU with quantity 2 and near-duplicate discrimination |
| L3 | Nine products, including a lower back-row product and two duplicates | Four items, including quantity 2 and a back-row product; out-of-stock and on-shelf excluded items are also listed |

- The product appearance models are generated with Tripo P2 and uniformly scaled to fit within the nominal size (90 mm high); collision bodies are convex hulls sliced by height from the visual mesh (24 slices for bottles, 3 for boxes), plus an inset flat support patch at the bottom.
- Both arms use the workbench's real-rig V100 model, with a contact detection margin of 0.1 mm (see [robot.md](../../../docs/robot.md)).
- Physics: the `rigid` tier, robot contact stiffness 200000, damping 1000, 1 ms substeps.
- All layout parameters are in [task.yaml](task.yaml); the expanded initial scenes are in [scenes/](scenes/).

## Levels

<!-- generated:levels begin -->
| Level | Name | Position tolerance | Orientation tolerance | Time limit | Standard time | Time mode | Substep | Quality weight |
|---|---|---|---|---|---|---|---|---|
| L1 | Two-item text list | 15 mm | 11.5° | 160 s | 128 s | static | 1 ms | 0.5 |
| L2 | Quantities and look-alike products | 15 mm | 11.5° | 400 s | 320 s | static | 1 ms | 0.5 |
| L3 | Paper list and out-of-stock items | 15 mm | 11.5° | 370 s | 296 s | static | 1 ms | 0.5 |
<!-- generated:levels end -->

Difficulty ladder: L1 takes two items from four in stock according to a text list; L2 has eight products on two levels with a five-item order including quantity 2 and near-duplicates; L3 additionally requires actively inspecting the pictorial menu, clearing the front row before taking the back-row product, and skipping the out-of-stock and excluded items. The concrete SKUs and shelf arrangement vary by seed. The position and orientation tolerances in the table are not used in S4 scoring.

## Goals and scoring

<!-- generated:goals begin -->
**L1**: 2 goal variants (seed 0, test split)

- Variant 0 (`order_0`): Take these products from the two-shelf wooden cabinet and put them into the steel tray on the table in front of it: 1 x soap, 1 x lemon gum. Each product has its name printed on its front label, and similar-looking products may stand side by side, so check the labels. Place each product entirely inside the tray (any orientation), release it and let it rest still for 1 s. When you finish, the tray must hold exactly these products in these quantities and nothing else.
- Variant 1 (`order_1`): Take these products from the two-shelf wooden cabinet and put them into the steel tray on the table in front of it: 1 x mint gum, 1 x lemon gum. Each product has its name printed on its front label, and similar-looking products may stand side by side, so check the labels. Place each product entirely inside the tray (any orientation), release it and let it rest still for 1 s. When you finish, the tray must hold exactly these products in these quantities and nothing else.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `pick_0` | 0.5 | `sku_contained` | — | — |
| `pick_1` | 0.5 | `sku_contained` | — | — |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `pick_0` | 0.5 | `sku_contained` | — | — |
| `pick_1` | 0.5 | `sku_contained` | — | — |

Additional success conditions: `all_placed`, `no_extras`; quality metric: `pick_error`.

**L2**: 2 goal variants (seed 0, test split)

- Variant 0 (`order_0`): Take these products from the two-shelf wooden cabinet and put them into the steel tray on the table in front of it: 2 x mint gum, 1 x soap, 1 x orange juice, 1 x oat snack. Each product has its name printed on its front label, and similar-looking products may stand side by side, so check the labels. Place each product entirely inside the tray (any orientation), release it and let it rest still for 1 s. When you finish, the tray must hold exactly these products in these quantities and nothing else.
- Variant 1 (`order_1`): Take these products from the two-shelf wooden cabinet and put them into the steel tray on the table in front of it: 1 x water, 2 x mint gum, 1 x milk, 1 x oat snack. Each product has its name printed on its front label, and similar-looking products may stand side by side, so check the labels. Place each product entirely inside the tray (any orientation), release it and let it rest still for 1 s. When you finish, the tray must hold exactly these products in these quantities and nothing else.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `pick_0` | 0.2 | `sku_contained` | — | — |
| `pick_1` | 0.2 | `sku_contained` | — | — |
| `pick_2` | 0.2 | `sku_contained` | — | — |
| `pick_3` | 0.2 | `sku_contained` | — | — |
| `pick_4` | 0.2 | `sku_contained` | — | — |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `pick_0` | 0.2 | `sku_contained` | — | — |
| `pick_1` | 0.2 | `sku_contained` | — | — |
| `pick_2` | 0.2 | `sku_contained` | — | — |
| `pick_3` | 0.2 | `sku_contained` | — | — |
| `pick_4` | 0.2 | `sku_contained` | — | — |

Additional success conditions: `all_placed`, `no_extras`; quality metric: `pick_error`.

**L3**: 2 goal variants (seed 0, test split)

- Variant 0 (`order_0`): Your shopping list is the printed menu card lying flat on the table on your left, beside the cabinet. First you must inspect it closely: hold a wrist camera above the card, pointed at it and within 15 cm of its centre, for at least 1 s, or lift the card more than 1.5 cm. Then put each product marked "PICK N" into the steel tray in front of the two-shelf wooden cabinet, N of each; a product may stand behind another on the lower shelf. Leave products marked "DO NOT PICK" on the shelf and skip items marked "OUT OF STOCK". Each product must end entirely inside the tray, released and still for 1 s, and the tray must hold exactly the listed products and quantities.
- Variant 1 (`order_1`): Your shopping list is the printed menu card lying flat on the table on your left, beside the cabinet. First you must inspect it closely: hold a wrist camera above the card, pointed at it and within 15 cm of its centre, for at least 1 s, or lift the card more than 1.5 cm. Then put each product marked "PICK N" into the steel tray in front of the two-shelf wooden cabinet, N of each; a product may stand behind another on the lower shelf. Leave products marked "DO NOT PICK" on the shelf and skip items marked "OUT OF STOCK". Each product must end entirely inside the tray, released and still for 1 s, and the tray must hold exactly the listed products and quantities.

Checkpoints of variant 0:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `pick_0` | 0.212 | `sku_contained` | — | — |
| `pick_1` | 0.212 | `sku_contained` | — | — |
| `pick_2` | 0.212 | `sku_contained` | — | — |
| `pick_3` | 0.212 | `sku_contained` | — | — |
| `list_inspected` | 0.05 | `list_inspected` | — | — |
| `out_of_stock_skipped` | 0.1 | `no_extras` | `pick_0`, `pick_1`, `pick_2`, `pick_3` | — |

Checkpoints of variant 1:

| Checkpoint | Weight | Predicate | Requires | Description |
|---|---|---|---|---|
| `pick_0` | 0.212 | `sku_contained` | — | — |
| `pick_1` | 0.212 | `sku_contained` | — | — |
| `pick_2` | 0.212 | `sku_contained` | — | — |
| `pick_3` | 0.212 | `sku_contained` | — | — |
| `list_inspected` | 0.05 | `list_inspected` | — | — |
| `out_of_stock_skipped` | 0.1 | `no_extras` | `pick_0`, `pick_1`, `pick_2`, `pick_3` | — |

Additional success conditions: `all_placed`, `no_extras`; quality metric: `pick_error`.
<!-- generated:goals end -->

- `pick_k` (predicate `sku_contained`): checked by cumulative quantity per SKU; for a product with quantity 2, the tray must contain at least 1 and then at least 2; items of the same SKU are interchangeable. A counted product's collision body must lie entirely inside the tray inner-floor region (1 mm allowed, within 150 mm of the floor plate), and within 1 s after release it must move less than 2 mm, rotate less than 2 degrees and have no arm contact. L1 and L2 share the weight equally; the four L3 items share 0.85.
- `list_inspected` (L3): the menu is held and lifted by more than 15 mm; or some wrist camera stays within 150 mm above the menu, facing it, with the menu centre in the image, for a full 1 s.
- `no_extras`: for every SKU the quantity in the tray does not exceed the order; products not on the list also count as extras (stillness is not required). The L3 `out_of_stock_skipped` uses this same predicate with all `pick_*` as prerequisites: the tray is empty at the start, so the predicate holds trivially, and the 0.1 is only awarded once the order is complete and the tray still has no extra product (taking extras also fails the success condition `no_extras`).
- Additional success conditions: `all_placed` (all listed products satisfy `contained`) and `no_extras`.
- Quality metric `pick_error`: 1 - (extra + missing) / number of listed items, clipped at 0; a wrong item counts as one extra plus one missing. Success requires Q = 1, i.e. the products in the tray exactly match the list.

## Randomisation and splits

- The seed independently generates the stock arrangement and two different lists. L1 chooses four of the eight product types and takes two items; L2 has eight in stock and a five-item order, including two of the same product and near-duplicates that must be told apart; L3 has nine in stock and a four-item valid order, including two of the same product, a back-row product blocked by front-row items, one actually out-of-stock item and one on-shelf excluded item.
- L1/L2 use the same-width position domain: the shelf and tray are translated independently (x +/-12 mm, y +/-25 mm), products are perturbed independently within their slots by +/-10 mm, the tray reference drop points by +/-3 mm, and the left and right lanes are swapped by seed. Shelf support, scoring region, list targets and stock slots are updated together, so L2 adds the upper level without shrinking the spatial variation of L1.
- The back row is drawn from bottle types that can be pulled out horizontally; the two products in front of it and in the adjacent gripper corridor (slots 0 and 1) are also on the list. The tray reference positions are matched to the side of the source shelf to reduce unnecessary cross-arm transport; the check only considers the correct products and quantities and does not require these reference positions.
- The L3 menu is generated from the current order, using real PBR product pictures and the English labels `PICK N`, `OUT OF STOCK / SKIP THIS ITEM` and `DO NOT PICK / LEAVE ON SHELF`. The menu image, the list and the scoring share the same data.
- Product models are pre-baked with `scripts/assets/generate-d2-product-photos.py`, using the key and fill lights and paper background of the block-build task card, 256 spp, cropped to the projection of the product. The card recipe is only rasterised in the data cache and is not written into the published assets.
- Products of the same SKU are counted by SKU and the physical instances can be swapped; going over the quantity still counts as taking extras. Both target variants generate different lists from the same stock. Train and test reuse the current product models and differ only in the pool label.

## Design notes

- **Back-row occlusion**: the bounded stock and order sampling of L3 requires slots 0, 1 and 8 to be in the order, so the corridor in front of the back-row product must be cleared before it can be reached; the four items, duplicate quantity, out-of-stock and exclusion conditions are kept, and joint limits and collision margins are unchanged.
- **Shelf set back, tray centred**: the whole shelf is shifted back 80 mm, leaving about 10 cm of wrist corridor between the outer edge of the centred tray and the cabinet opening.
- **Pictorial menu**: large real product photos with English names and `PICK N` quantities; out-of-stock and excluded items state the action in words rather than a bare 0 or a cross. The checkpoint still requires a wrist camera to dwell close to the menu or the menu to be lifted. The card content is generated from the current order; the L3 reference-image channel uses the same order recipe as the tabletop menu, and this channel directly gives the order content.
- **Menu position**: the lower part of the menu, with the out-of-stock text, was covered by the initial left gripper because the card sat behind the gripper projection; the card is therefore moved 110 mm forward along the table x axis and 25 mm outward along y, and the whole menu is checked with the actual camera.
- **Near-duplicates and quantities**: L2/L3 shelves hold products of the same kind with different flavours, and the list asks for two of one product, so that counting by the list matters, rather than taking something that "looks right".
- **Contact geometry**: an analytic cylinder has only one support contact point in the rigid-body solver, so a bottle wobbles and rotates slowly on the shelf; convex hulls sliced from the visual mesh plus a flat-bottomed support patch keep products that are not taken still throughout. The shelves previously also had a 3 mm rolling-friction length, which made products lean on an edge (see "rolling friction" in [architecture.md](../../../docs/architecture.md)); with it removed, products in L1-L3 stay still for 10 s at rest. The product collision bodies match the appearance.
- **Contact detection margin**: the Newton default of 100 mm for the contact detection margin gives a complex gripper thousands of non-touching records, so the S4 arms use 0.1 mm.

## Assets and regeneration

| Asset | Generator |
|---|---|
| `tasks/d2/cabinet-oak-v4/`: visual GLBs of the six cabinet boards, Poly Haven Oak Veneer 01 wood grain (CC0) | `scripts/assets/prepare-d2-fixtures.py` |
| `tasks/d2/tray-steel-v3/`: GLBs of the five steel-tray parts and contact shells sharing the same profile | `scripts/assets/prepare-d2-metal-tray.py` |
| `tasks/d2/products-material-v3/`, `tasks/d2/products-material-v5/`: P2 visuals of the eight products (v5 contains only the regenerated milk, the other seven refer to v3) | `scripts/assets/import-d2-products.py` imports the raw P2 models (intermediate results `products-p2-v1/` under `sources/`), `scripts/assets/prepare-d2-materials.py` processes materials (`scripts/assets/retexture-d2-products.mjs` submits texture regeneration); milk uses `scripts/assets/import-d2-milk-redesign.py` |
| `tasks/d2/contacts-v8/`: product contact geometry | `scripts/assets/prepare-d2-product-contacts.py` |
| `tasks/d2/icons/`: compact PBR photos and digests of the eight products | `scripts/assets/generate-d2-product-photos.py` |

- Product contact geometry is generated from the visual mesh: after changing a product model or size, rerun `prepare-d2-product-contacts.py`. `contacts-v8/manifest.json` records the sha256 of each file, and scene generation reports an error if a file is modified; `apply_visuals` also reports an error if the cabinet-board visual and collision box sizes disagree.
- `orders.py` generates stock and lists by seed and `menu.py` generates the CPU card recipe. The source product photos are published with the assets, and online compositing only writes a content-hash cache ([rendering.md](../../../docs/rendering.md#dynamic-image-cards)).
- Products are Tripo P2 outputs, follow the provider's terms and carry no CC licence.
