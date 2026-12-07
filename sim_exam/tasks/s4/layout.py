"""Recorded shelf, product and tray positions shared by the first two levels."""

import numpy as np

from sim_exam.tasks.common.randomization import record, stream


def sample_positions(scene, layout):
    if scene.level not in (1, 2):
        return [layout["cabinet_shift_x_m"], 0]
    # Both levels draw the same position domain. Inventory and goal streams
    # remain independent, so a different order cannot shift the physical layout.
    rng = stream(scene.seed, "S4", 1, "positions")
    settings = layout["position_augmentation"]
    side = -1 if rng.integers(2) else 1
    cabinet_delta = rng.uniform(
        -np.asarray(settings["cabinet_xy_m"]), settings["cabinet_xy_m"]
    )
    tray_delta = rng.uniform(-np.asarray(settings["tray_xy_m"]), settings["tray_xy_m"])
    slots = layout["shelf_slots"]
    product_delta = rng.uniform(
        -np.asarray(settings["product_xy_m"]), settings["product_xy_m"], (8, 2)
    )
    layout["stock_slot_xy_m"] = [
        (
            np.asarray(
                [
                    slots["front_x_m"],
                    side * (slots["y_start_m"] - slots["y_step_m"] * (index % 4)),
                ]
            )
            + cabinet_delta
            + product_delta[index]
        ).tolist()
        for index in range(8)
    ]
    layout["tray_xy_m"] = (np.asarray(layout["tray_xy_m"]) + tray_delta).tolist()
    nominal = np.asarray(layout["tray_spots_m"])
    nominal[:, 1] *= side
    jitter = rng.uniform(
        -np.asarray(settings["tray_spot_xy_m"]),
        settings["tray_spot_xy_m"],
        nominal.shape,
    )
    # Move the tray spots continuously but keep the spots that share a lane
    # (the same nominal y) in one line.
    lane_jitter = {y: jitter[i, 1] for i, y in enumerate(nominal[:, 1])}
    jitter[:, 1] = [lane_jitter[y] for y in nominal[:, 1]]
    layout["tray_spots_m"] = (nominal + tray_delta + jitter).tolist()
    record(
        scene,
        positions={
            "mirror_side": side,
            "cabinet_delta_xy_m": cabinet_delta.tolist(),
            "stock_slot_xy_m": layout["stock_slot_xy_m"],
            "tray_xy_m": layout["tray_xy_m"],
            "tray_spots_m": layout["tray_spots_m"],
        },
    )
    return [layout["cabinet_shift_x_m"] + cabinet_delta[0], cabinet_delta[1]]
