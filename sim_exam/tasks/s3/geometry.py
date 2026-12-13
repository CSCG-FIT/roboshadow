"""Shared D-family scene helpers: boxes, shelves, items and containment goals."""

import copy

import numpy as np

from sim_exam.core.scene import add_body, primitive_asset
from sim_exam.core.station import TABLE_TOP_Z

from .contact_assets import contact_bounds

COLORS = ["#c25448", "#4d89bc", "#dfb849", "#5f9b70"]
# A placed item must stay still, released, this long (S3-M1 containment); the
# instructions quote the same value.
STILL_S = 1.0


def box(scene, name, size, xyz, color="#b8996d"):
    return add_body(
        scene,
        name,
        primitive_asset(name, size, color),
        xyz,
        static=True,
        tags=["fixture"],
    )


def shelf(scene, *, width=0.434, divider=True):
    """Actual 18 mm boards; open compartment collision volumes stay empty."""
    z = TABLE_TOP_Z
    for i, height in enumerate([0.011, 0.189, 0.367]):
        box(scene, f"shelf_floor_{i}", [0.22, width, 0.018], [0.49, 0, z + height])
    for i, y in enumerate([-width / 2 + 0.009, width / 2 - 0.009]):
        box(scene, f"shelf_side_{i}", [0.22, 0.018, 0.376], [0.49, y, z + 0.188])
    if divider:
        box(scene, "shelf_divider", [0.22, 0.018, 0.376], [0.49, 0, z + 0.188])
    box(scene, "shelf_back", [0.018, width, 0.376], [0.591, 0, z + 0.188])
    for row, floor in enumerate([0.020, 0.198]):
        for col, y in enumerate([0.104, -0.104]):
            scene.regions[f"cell_{row}_{col}"] = {
                "center": [0.481, y, z + floor + 0.080],
                "half_size": [0.101, 0.095, 0.080],
                "floor_z": z + floor,
            }


def item(
    scene,
    name,
    position,
    category,
    color,
    split,
    *,
    shape="box",
    size=(0.045, 0.045, 0.075),
    **metadata,
):
    asset = primitive_asset(
        name,
        size,
        color,
        shape=shape,
        mass=0.065,
        pool=split,
        category=category,
        prototype=True,
        grasp_from_top_m=0.018,
        grasp_preload_n=4.0,
        grasp_tilts_deg=[65, 70, 75, 80, 85],
        grasp_ik_attempts=6,
        contact_dimension=6,
        friction=0.8,
        torsional_friction=0.003,
        provenance={"kind": "procedural_physical_proxy", "not_generated_asset": True},
        **metadata,
    )
    return add_body(scene, name, asset, position, tags=["item"])


def target(scene, body, region, *, xy=None):
    source = next(b for b in scene.bodies if b["id"] == body)
    asset = scene.assets[source["asset_id"]]
    r = scene.regions[region]
    return {
        "body": body,
        "asset_id": source["asset_id"],
        "position": [
            *(xy or r["center"][:2]),
            r["floor_z"] + asset["size"][2] / 2 + 0.0005,
        ],
        "quaternion": [0, 0, 0, 1],
        "region": region,
    }


def contained(ev, state, body, region, stable=True):
    source = state["bodies"][body]
    asset = ev.scene.assets[source["asset_id"]]
    low, high = contact_bounds(source, asset)
    r = ev.scene.regions[region]
    center, half = np.array(r["center"]), np.array(r["half_size"])
    return bool(
        np.all(low >= center - half - 0.001)
        and np.all(high <= center + half + 0.001)
        and (not stable or ev.stable([body], STILL_S, state, released=True))
    )


def all_placed(ev, state):
    return all(contained(ev, state, t["body"], t["region"]) for t in ev.goal["targets"])


def placement_quality(ev, state):
    from sim_exam.core.reward import tolerance_kernel

    errors = {}
    scores = []
    for t in ev.goal["targets"]:
        b = state["bodies"][t["body"]]
        low, high = contact_bounds(b, ev.scene.assets[b["asset_id"]])
        region = ev.scene.regions[t["region"]]
        center, half = np.asarray(region["center"]), np.asarray(region["half_size"])
        error = float(max(0, np.max(center - half - low), np.max(high - center - half)))
        errors[t["body"]] = error
        center_inside = np.all(np.abs(np.asarray(b["position"]) - center) <= half)
        scores.append(
            tolerance_kernel(error, ev.tolerance["position_m"])
            if center_inside
            else 0.0
        )
    return float(np.mean(scores)), {"shelf_overhang_m": errors}


def goal(
    scene,
    identity,
    instruction,
    targets,
    checkpoints,
    *,
    view_target,
    **extra,
):
    from sim_exam.core.station import reference_view

    scene.goals.append(
        {
            "id": identity,
            "name": identity,
            "instruction": instruction,
            "targets": targets,
            "checkpoints": checkpoints,
            "quality": {"metric": "placement_quality"},
            "reference_objects": copy.deepcopy(targets),
            "views": [reference_view(target=view_target)],
            "success_conditions": [{"predicate": "all_placed", "args": {}}],
            **extra,
        }
    )


def checkpoint(identity, weight, predicate, **args):
    return {"id": identity, "weight": weight, "predicate": predicate, "args": args}
