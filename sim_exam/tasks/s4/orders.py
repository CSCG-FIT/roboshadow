"""Bounded inventory/order sampling with quantities and genuine missing stock."""

from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from sim_exam.tasks.common.randomization import record, stream


def sample(scene, layout, catalog):
    inventory_rng = stream(scene.seed, "S4", scene.level, "inventory")
    order_rng = stream(scene.seed, "S4", scene.level, "goals")
    level = scene.level
    for _ in range(layout["max_sampling_attempts"]):
        unique = inventory_rng.choice(
            catalog, layout["unique_stock"], replace=False
        ).tolist()
        if level > 1 and not any(
            set(pair) <= set(unique) for pair in layout["similar_pairs"]
        ):
            continue
        stock = unique.copy()
        if level > 1:
            duplicate = str(inventory_rng.choice(unique))
            stock.append(duplicate)
        if level == 3:
            stock.append(
                str(inventory_rng.choice([s for s in unique if s != duplicate]))
            )
        stock = inventory_rng.permutation(stock).tolist()
        # Back-row access is a reach class, not a special SKU identity.
        if level == 3 and stock[8] not in layout["rear_skus"]:
            continue
        choices = []
        available = Counter(stock)
        for _ in range(layout["max_sampling_attempts"]):
            if level == 1:
                wanted = Counter(
                    order_rng.choice(
                        unique, layout["order_unique"], replace=False
                    ).tolist()
                )
            else:
                repeated = str(
                    order_rng.choice([s for s, n in available.items() if n >= 2])
                )
                others = order_rng.choice(
                    [s for s in unique if s != repeated],
                    layout["order_unique"] - 1,
                    replace=False,
                ).tolist()
                wanted = Counter(
                    {repeated: layout["order_repeat"], **{s: 1 for s in others}}
                )
                if level == 3 and stock[8] not in others:
                    continue
                if level == 2 and not any(
                    sum(s in wanted for s in pair) == 1 and set(pair) <= set(unique)
                    for pair in layout["similar_pairs"]
                ):
                    continue
            if any(wanted == old["counts"] for old in choices):
                continue
            remaining = wanted.copy()
            # Claim the required rear item first, then fill counts from other slots.
            indices = [8] if level == 3 else []
            if indices:
                remaining[stock[8]] -= 1
            for i, sku in enumerate(stock):
                if i not in indices and remaining[sku] > 0:
                    indices.append(i)
                    remaining[sku] -= 1
            if level == 3:
                # The blocking front item must be picked before the rear item.
                if not set(layout["required_clearance_slots"]) <= set(indices):
                    continue
                indices.remove(8)
                indices.append(8)
            excluded = (
                [str(order_rng.choice([s for s in unique if s not in wanted]))]
                if level == 3
                else []
            )
            missing = [s for s in catalog if s not in available] if level == 3 else []
            choices.append(
                {
                    "counts": dict(wanted),
                    "slots": indices,
                    "excluded": excluded,
                    "out_of_stock": missing,
                }
            )
            if len(choices) == 2:
                record(scene, inventory=stock, orders=choices)
                layout["stock"] = stock
                layout["orders"] = []
                for choice in choices:
                    positions = np.asarray(
                        layout["tray_spots_m"][: len(choice["slots"])]
                    )
                    source_y = np.array(
                        [
                            layout["stock_slot_xy_m"][i][1]
                            if "stock_slot_xy_m" in layout
                            else layout["shelf_slots"]["y_start_m"]
                            - layout["shelf_slots"]["y_step_m"] * (i % 4)
                            for i in choice["slots"]
                        ]
                    )
                    cost = (source_y[:, None] - positions[None, :, 1]) ** 2
                    for row, index in enumerate(choice["slots"]):
                        if index == 8:
                            cost[row] *= 100
                    rows, columns = linear_sum_assignment(cost)
                    assignment = dict(zip(rows.tolist(), columns.tolist()))
                    layout["orders"].append(
                        [
                            {
                                "slot": slot,
                                "tray_xy_m": positions[assignment[row]].tolist(),
                            }
                            for row, slot in enumerate(choice["slots"])
                        ]
                    )
                return choices
    raise ValueError("Cannot sample inventory with two distinct feasible orders")
