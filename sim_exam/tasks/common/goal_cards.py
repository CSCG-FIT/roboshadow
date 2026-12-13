"""Pre-rendered goal cards printed on the table (P1), selected goal only."""

from math import cos, sin

from sim_exam.core.scene import add_body, canonical_hash, primitive_asset
from sim_exam.core.station import TABLE_TOP_Z
from sim_exam.tasks.config import source_id


def card_path(scene, index):
    """Released card image of goal ``index``, named after what the picture shows.

    The image is a render of the goal's targets from its build-time view, with
    the level, the variant number and the goal id printed in a corner. The
    name depends on exactly those and the split, so editing the instruction or
    the checkpoints keeps the released file.
    """
    goal = scene.goals[index]
    digest = canonical_hash(
        {
            "task": source_id(scene.task),
            "level": scene.level,
            "split": scene.split,
            "variant": index,
            "goal": goal["id"],
            "targets": goal["targets"],
            "views": goal["views"],
        }
    )[:12]
    return f"cards/{source_id(scene.task)}-L{scene.level}-{scene.split}-{index}-{digest}.png"


def add_goal_cards(scene, *, size, position, yaw):
    """Print the selected goal's card on the table; every goal records its image.

    Call before replacing the goals' build-time views: they name the image.
    """
    for index, goal in enumerate(scene.goals):
        goal["card_body"] = f"goal_card_{index}"
        goal["card_image"] = card_path(scene, index)
    goal = scene.goal
    asset = primitive_asset(
        f"{source_id(scene.task)}-L{scene.level}-{scene.split}-card-{scene.selected_goal}",
        size,
        "#f4eee3",
        texture={"image": goal["card_image"]},
        uv_axes=[0, 1],
        uv_scale=[1 / size[0], -1 / size[1]],
        uv_offset=[0.5, 0.5],
    )
    add_body(
        scene,
        goal["card_body"],
        asset,
        [*position, TABLE_TOP_Z + size[2] / 2],
        quaternion=[0, 0, sin(yaw / 2), cos(yaw / 2)],
        static=True,
        tags=["goal_card"],
    )
