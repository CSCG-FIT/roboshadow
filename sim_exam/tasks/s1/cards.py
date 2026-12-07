"""Compose seeded chess references on the same complete PBR board as the task."""

import json
from functools import lru_cache

import numpy as np

from sim_exam.paths import asset_path
from sim_exam.tasks.common.drawings import card, text, view

ARTWORK = "tasks/a3/diagram"
FRAME_PX = 128


@lru_cache(maxsize=1)
def artwork():
    return json.loads(asset_path(f"{ARTWORK}/manifest.json").read_text())


def square_pixel(file, rank):
    data = artwork()
    return np.asarray([data["grid_x_px"][file], data["grid_y_px"][rank]]) + FRAME_PX


def diagram(scene, goal):
    data = artwork()
    if data["board_size_m"] != scene.config["params"]["board_size_m"]:
        raise ValueError(
            "Rebuild the chess diagram artwork after changing board dimensions"
        )
    size = data["size_px"] + 2 * FRAME_PX
    layers = [
        {
            "kind": "image",
            "image": f"{ARTWORK}/board.png",
            "xy": [FRAME_PX, FRAME_PX],
            "size": [data["size_px"]] * 2,
        },
        text("BLACK SIDE", [size / 2, 58], 50, "#24201c"),
        text("RED SIDE", [size / 2, size - 82], 50, "#9b2e25"),
    ]
    # Coordinates live in the paper margin; they never replace grid lines,
    # palace diagonals, the river inscription, wood grain, or board frame.
    for file, x in enumerate(data["grid_x_px"], 1):
        layers.append(text(str(file), [FRAME_PX + x, FRAME_PX + 65], 30))
    for rank, y in enumerate(data["grid_y_px"], 1):
        layers.append(text(str(rank), [FRAME_PX + 55, FRAME_PX + y], 30))
    destinations = {t["body"]: t["square"] for t in goal["targets"]}
    width = data["piece_image_size_px"]
    for piece in scene.metadata["position"]:
        file, rank = destinations.get(piece["id"], piece["square"])
        center = square_pixel(file, rank)
        layers.append(
            {
                "kind": "image",
                "image": f"{ARTWORK}/{piece['side']}-{piece['kind']}.png",
                "xy": np.rint(center - width / 2).astype(int).tolist(),
                "size": [width, width],
            }
        )
    if scene.level == 1:
        target = goal["targets"][0]
        piece = next(p for p in scene.metadata["position"] if p["id"] == target["body"])
        source, destination = piece["square"], target["square"]
        hint = f"MOVE RED {piece['kind'].upper()}: ({source[0] + 1}, {source[1] + 1}) TO ({destination[0] + 1}, {destination[1] + 1})"
        layers.append(text(hint, [size / 2, size - 27], 36, "#662e23"))
    elif scene.level == 3:
        layers.append(text("RED TO MOVE - FIND MATE IN ONE", [size / 2, size - 27], 36))
    return {
        "size": [size, size],
        "background": "#eee4d2",
        "provenance": f"{ARTWORK}/manifest.json",
        "layers": layers,
    }


def add_cards(scene, spec):
    for i, goal in enumerate(scene.goals):
        recipe = diagram(scene, goal)
        goal.update(
            card_image=recipe,
            card_body=f"goal_card_{i}",
            views=[view(recipe, "chess_diagram")],
        )
        if i == scene.selected_goal:
            card(
                scene,
                goal["card_body"],
                recipe,
                spec["size_m"],
                spec["xy_m"],
                np.deg2rad(spec["yaw_deg"]),
            )
