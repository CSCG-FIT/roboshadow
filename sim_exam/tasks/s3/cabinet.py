"""S3 cabinet proportions and authored wood/glass door appearance."""

import copy
import json
from functools import lru_cache

from sim_exam.core.scene import add_body, primitive_asset
from sim_exam.core.station import TABLE_TOP_Z
from sim_exam.paths import asset_root

DIRECTORY = "tasks/d1/doors-v1"
# World x of the front in the fitted cabinet and door asset frame.
ASSET_FRONT_X = 0.380
# A door contact whose force, averaged over DOOR_CRASH_WINDOW_S, exceeds this
# counts as a crash (mechanisms.Cabinet); the L2 and L3 instructions quote it.
# A deliberate door push measured 8-12.5 N.
DOOR_CRASH_FORCE_N = 20.0
DOOR_CRASH_WINDOW_S = 0.02


# The door manifest holds world heights (hinges, the fitted opening) authored
# on the estimated workstation's tabletop. The cabinet stands on the current
# tabletop, so the doors rise with it.
AUTHORED_TABLE_TOP_Z = -0.008


@lru_cache(maxsize=1)
def door_catalog():
    catalog = json.loads((asset_root() / DIRECTORY / "manifest.json").read_text())
    lift = TABLE_TOP_Z - AUTHORED_TABLE_TOP_Z
    for info in catalog.values():
        info["hinge_position"][2] += lift
        info["opening"]["bottom"] += lift
        info["opening"]["top"] += lift
    return catalog


def door_visual(asset, level, col):
    name = f"{'glass' if level == 2 else 'wood'}-{col}"
    info = door_catalog()[name]
    path = DIRECTORY + "/" + name + ".glb"
    asset["visual"] = [
        dict(
            shape="mesh",
            path=path,
            preserve_material=True,
            preserve_material_groups=True,
        )
    ]
    asset["preserve_material"] = True
    asset["door_material"] = "glass" if level == 2 else "wood"
    asset["material_extensions_by_name"] = info["material_extensions_by_name"]
    asset["provenance"] = info
    for field in ["collision", "bounds", "size", "center_of_mass"]:
        asset[field] = copy.deepcopy(info[field])
    bar = asset["collision"][-1]
    asset["grasp_sites"] = [
        dict(
            name="door_handle",
            position=bar["position"],
            closing_axis=[0, 1, 0],
            width_m=bar["size"][0],
            opening_m=0.04,
            pregrasp_distance_m=0.030,
            tilts_deg=[0, 20, 35, 50, 65, 75, 85, 90],
        )
    ]
    primary = asset["grasp_sites"][0]
    for direction in [
        [1, 0, 0],
        [0.70710678, 0.70710678, 0],
        [0.70710678, -0.70710678, 0],
    ]:
        asset["grasp_sites"].append(
            {**copy.deepcopy(primary), "closing_axis": direction}
        )
    lower = copy.deepcopy(primary)
    lower["position"][2] -= 0.015
    asset["grasp_sites"].append(lower)
    asset.update(
        grasp_preload_n=2.5,
        grasp_opening_step_m=0.0001,
        grasp_close_steps=150,
        grasp_ik_attempts=10,
    )
    return info


def add_hinge_mount(scene, name, info):
    mount = info["mount"]
    path = DIRECTORY + "/" + mount["file"]
    asset = primitive_asset(name, [0.02, 0.002, info["size"][2]], "#b9b1a0", mass=0.01)
    asset["collision"] = []
    asset["visual"] = [
        dict(
            shape="mesh",
            path=path,
            preserve_material=True,
            preserve_material_groups=True,
        )
    ]
    asset["preserve_material"] = True
    asset["provenance"] = dict(
        source="Cabinet-fixed hinge leaves; pin is the revolute joint",
        sha256=mount["sha256"],
    )
    add_body(
        scene,
        name,
        asset,
        info["hinge_position"],
        static=True,
        tags=["fixture", "hinge_hardware"],
    )


def configure_cabinet(scene):
    """Shorten only S3's cabinet depth; S4 keeps the shared shelf dimensions."""
    ratio = 0.190 / 0.220
    for body in scene.bodies:
        if body["id"].startswith("shelf_"):
            body["position"][0] = (
                ASSET_FRONT_X + (body["position"][0] - ASSET_FRONT_X) * ratio
            )
    for region in scene.regions.values():
        region["center"][0] = (
            ASSET_FRONT_X + (region["center"][0] - ASSET_FRONT_X) * ratio
        )
        region["half_size"][0] *= ratio
    scene.metadata["cabinet_dimensions_m"] = [0.190, 0.434, 0.376]
    # Broad front fill exposes the interior without removing shadows: a task
    # light added after the booth's own (about 12% of their total intensity).
    project = copy.deepcopy(scene.metadata["offline_project"])
    project["renderer"]["rtxMaxBounces"] = 8
    lights = project["lights"]
    identity = max(light["id"] for light in lights["assets"]) + 1
    lights["assets"].append(
        dict(
            id=identity,
            type=1,
            color=[1, 0.97, 0.92],
            intensity=1.2,
            radius=0.45,
            range=10.0,
            attenuationMode=2,
            enabled=True,
        )
    )
    lights["instances"].append(
        dict(
            assetId=identity,
            name="Cabinet front fill",
            translation=[-0.35, 0.65, 0],
            rotation=[0, 0, 0],
        )
    )
    lights["nextNamingNumber"] = identity + 1
    scene.metadata["offline_project"] = project


def place_cabinet(scene, front_x):
    """Place the fitted assembly and its contents in the authored layout.

    Called only while building a scene, before physics exists. Door body
    origins are their world hinge anchors; the joints need no local offset.
    """
    dx = float(front_x) - ASSET_FRONT_X
    for body in scene.bodies:
        if body["id"].startswith(("shelf_", "door_", "example_")):
            body["position"][0] += dx
    for region in scene.regions.values():
        region["center"][0] += dx
    for goal in scene.goals:
        for target in (*goal["targets"], *goal["reference_objects"]):
            target["position"][0] += dx
        for view in goal["views"]:
            view["camera_to_world"][0][3] += dx
    scene.metadata["cabinet_front_x_m"] = float(front_x)
    scene.metadata["preview_focus"][0] += dx
