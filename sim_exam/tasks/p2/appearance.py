"""P2 visuals: the shared photographed wood PBR maps; physics keeps the authored solids."""

import numpy as np

from sim_exam.tasks.common.wood_appearance import apply_wood_appearance


def apply_appearance(scene):
    """Painted blocks as P1's bricks; a clear-finished sorter with one board grain.

    The sorter's lid segments, panels and base are separate bodies. Their box
    projection is anchored in world coordinates with the grain along the
    sorter's long (y) axis, so the lid top reads as one board across all cells.
    """
    for body in scene.bodies:
        asset = scene.assets[body["asset_id"]]
        if "sorter_piece" in body["tags"]:
            apply_wood_appearance(asset, asset["color_name"], finish="paint")
        elif "sorter" in body["tags"]:
            apply_wood_appearance(asset, "cream", finish="wood")
            projection = asset["texture"]["projection"]
            projection["grain_axis"] = 1
            # Top faces map (x, y) / tile_m around the asset's bounds centre.
            centre = np.mean(asset["bounds"], axis=0) + body["position"]
            projection["offset"] = (
                0.5 + centre[:2] / np.asarray(projection["tile_m"])
            ).tolist()
