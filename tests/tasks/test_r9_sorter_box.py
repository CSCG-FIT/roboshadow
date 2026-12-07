"""R9's reprinted sorting box: one hole per block, its outline plus 3 mm."""

import json

import numpy as np
from shapely import affinity
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import unary_union

from sim_exam.core.assets import geometry_mesh
from sim_exam.paths import asset_path
from sim_exam.tasks import generate_scene
from sim_exam.tasks.common.real_replay import directory


def roof_holes(box, depth):
    """Holes in the union of the box's convex parts cut ``depth`` below its top."""
    height = box["bounds"][1][2] - depth
    cuts = []
    for part in box["collision"]:
        mesh = geometry_mesh(part)
        vertices = np.asarray(mesh.vertices)
        a, b = (vertices[mesh.edges_unique[:, k]] for k in (0, 1))
        crossing = (a[:, 2] - height) * (b[:, 2] - height) < 0
        t = (height - a[crossing, 2]) / (b[crossing, 2] - a[crossing, 2])
        points = a[crossing] + (b[crossing] - a[crossing]) * t[:, None]
        if len(points) >= 3:
            cuts.append(MultiPoint(points[:, :2]).convex_hull)
    roof = unary_union(cuts)
    assert roof.geom_type == "Polygon"
    return [Polygon(ring) for ring in roof.interiors]


def outline(asset):
    """A block's complete shadow: every collision part's projection."""
    return unary_union(
        [
            MultiPoint(np.asarray(geometry_mesh(part).vertices)[:, :2]).convex_hull
            for part in asset["collision"]
        ]
    )


def test_each_block_fits_its_own_hole_of_the_reprint_with_its_clearance():
    scene = generate_scene("R9", 1)
    record = json.loads(asset_path(f"{directory('R9')}/sorter-box.json").read_text())
    blocks = [target["body"] for target in scene.goal["targets"]]
    assert sorted(blocks) == sorted(record["holes"]["after"])
    assert not {b["id"] for b in scene.bodies} & set(record["removed_objects"])
    options = scene.config["params"]["sorter_box"]
    # The lid section; the parts simplify the print by at most 0.05 mm.
    holes = roof_holes(scene.assets["box"], options["roof_slice_depth_m"])
    gap = options["nominal_hole_clearance_m"] - 1e-4
    assert len(holes) == len(blocks)
    used = set()
    for name in blocks:
        fit = record["holes"]["after"][name]
        shape = outline(scene.assets[name])
        centred = affinity.translate(shape, -shape.centroid.x, -shape.centroid.y)
        placed = affinity.translate(
            affinity.rotate(centred, fit["fit_yaw_deg"], origin=(0, 0)),
            *np.add(fit["hole_centroid_m"], fit["fit_offset_m"]),
        )
        (hole,) = [k for k, h in enumerate(holes) if h.contains(placed.buffer(gap))]
        used.add(hole)
    assert len(used) == len(blocks)
