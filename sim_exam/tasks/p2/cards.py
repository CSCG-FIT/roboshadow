"""Sequence drawings use exactly the order enforced by the checkpoints."""

import numpy as np

from sim_exam.tasks.common.drawings import card, view
from sim_exam.tasks.common.object_geometry import PALETTE, regular_polygon
from sim_exam.tasks.p2.objects import COLORS, SHAPES


def sequence_image(order):
    layers = []
    centers = np.linspace(150, 1350, len(order))
    for index, (shape, x) in enumerate(zip(order, centers)):
        points = regular_polygon(shape, 180) * [1, -1] + [x, 460]
        layers.append(
            {
                "kind": "polygon",
                "points": points.tolist(),
                "color": PALETTE[COLORS[SHAPES.index(shape)]],
                "outline": "#34463d",
                "width": 6,
            }
        )
        if index < len(order) - 1:
            end = centers[index + 1] - 105
            layers += [
                {"kind": "line", "points": [[x + 105, 460], [end, 460]], "width": 12},
                {
                    "kind": "polygon",
                    "points": [[end, 460], [end - 24, 444], [end - 24, 476]],
                },
            ]
    return {"size": [1500, 1050], "background": "#f6f1e5", "layers": layers}


def add_cards(scene, spec):
    for i, goal in enumerate(scene.goals):
        recipe = sequence_image(goal["insertion_order"])
        goal["card_image"] = recipe
        goal["card_body"] = f"goal_card_{i}"
        goal["views"].append(view(recipe, "sequence_diagram"))
        if i == scene.selected_goal:
            card(
                scene,
                f"goal_card_{i}",
                recipe,
                spec["size_m"],
                spec["xy_m"],
                np.deg2rad(spec["yaw_deg"]),
            )
