"""The selected assembly reference is printed in the physical workspace."""

from copy import deepcopy

import numpy as np

from sim_exam.core.scene import scene_bounds
from sim_exam.tasks.common.drawings import card, text


def fitted_view(scene, goal, spec):
    """Keep the complete baseplate and all brick layers inside the photograph."""
    view = deepcopy(goal["views"][0])
    camera = np.asarray(view["camera_to_world"], dtype=float)
    corners = []
    for obj in goal["reference_objects"]:
        low, high = scene_bounds(obj, scene.assets[obj["asset_id"]])
        corners.extend(
            [x, y, z]
            for x in (low[0], high[0])
            for y in (low[1], high[1])
            for z in (low[2], high[2])
        )
    points = (np.asarray(corners) - camera[:3, 3]) @ camera[:3, :3]
    low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    midpoint = np.r_[(low + high) / 2, 0]
    camera[:3, 3] += camera[:3, :3] @ midpoint
    width, height = spec["photo_size_px"]
    extent = high - low
    view["camera_to_world"] = camera.tolist()
    view["orthographic_width"] = (
        max(extent[0], extent[1] * width / height) * spec["photo_margin"]
    )
    return view


def drawing(scene, goal, spec):
    """Render the episode's colors, shifted grid and layers from its goal data."""
    objects = [
        {key: obj[key] for key in ("body", "asset_id", "position", "quaternion")}
        for obj in goal["reference_objects"]
    ]
    # Reference photography needs visual data only, never collision or control
    # settings. The actual meshes remain the same as the workspace's bricks.
    assets = {
        obj["asset_id"]: {
            key: deepcopy(scene.assets[obj["asset_id"]][key])
            for key in ("id", "size", "color", "visual", "texture")
            if key in scene.assets[obj["asset_id"]]
        }
        for obj in objects
    }
    return {
        "size": spec["image_size_px"],
        "background": "#f4eee3",
        "layers": [
            {
                "kind": "reference",
                "assets": assets,
                "objects": objects,
                "view": fitted_view(scene, goal, spec),
                "xy": spec["photo_xy_px"],
                "size": spec["photo_size_px"],
            },
            text(
                spec["title"].format(
                    level=scene.level, structure=spec["labels_en"][goal["id"]]
                ),
                spec["title_xy_px"],
                spec["title_size_px"],
            ),
            text(spec["caption"], spec["caption_xy_px"], spec["caption_size_px"]),
        ],
        "kind": "authored_goal_reference",
        "physics_executed": False,
    }


def add_reference_card(scene, spec):
    """Select the physical card after the caller has resolved the goal variant."""
    for goal in scene.goals:
        recipe = drawing(scene, goal, spec)
        goal["views"][0]["image"] = recipe
    body = card(
        scene,
        "assembly_reference_card",
        scene.goal["views"][0]["image"],
        spec["size_m"],
        spec["xy_m"],
        np.deg2rad(spec["yaw_deg"]),
    )
    body["tags"].append("assembly_reference_card")
    scene.goal["card_body"] = body["id"]
    return scene
