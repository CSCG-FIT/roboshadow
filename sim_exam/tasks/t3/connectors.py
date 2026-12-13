"""T3 L2 assets: user-supplied RJ45 plug and Netgear GS105 switch.

Visuals come from ``scripts/assets/import-f2-connectors.py`` (one palette-
textured mesh each). Contact geometry is authored in :mod:`geometry`: CAD hulls
for the plug body and latch, and for the switch a
housing box, rubber feet and five keyed jack cavities.
"""

import json
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.scene import add_body, primitive_asset
from sim_exam.paths import asset_root
from sim_exam.tasks.t3 import geometry

SWITCH_DIRECTORY = "tasks/f2/switch-v1"
COASTER_DIRECTORY = "tasks/f2/coaster-v1"


@lru_cache(maxsize=4)
def _manifest(directory):
    return json.loads((asset_root() / directory / "manifest.json").read_text())


def _visual(directory, manifest):
    path = f"{directory}/{manifest['visual']['file']}"
    return {
        "shape": "mesh",
        "path": path,
        "mesh_sha256": manifest["visual"]["sha256"],
        "preserve_material": True,
        "preserve_vertex_normals": True,
    }


def plug_asset(split):
    info = geometry.plug_manifest()
    parts = [dict(p) for p in geometry.plug_parts()]
    path = f"{geometry.PLUG_DIRECTORY}/{info['visual']['file']}"
    return primitive_asset(
        f"f2-{split}-plug",
        info["size_m"],
        "#dfe6ec",
        mass=geometry.PLUG_MASS,
        pool=split,
        bounds=info["bounds_m"],
        visual=[
            {
                "shape": "mesh",
                "path": path,
                "mesh_sha256": info["visual"]["sha256"],
                "preserve_material": True,
                "preserve_material_groups": True,
            }
        ],
        collision=parts,
        preserve_material=True,
        material_extensions_by_name={
            "rj45_clear": {
                "KHR_materials_transmission": {"transmissionFactor": 0.92},
                "KHR_materials_ior": {"ior": 1.49},
            }
        },
        provenance={
            "manifest": f"{geometry.PLUG_DIRECTORY}/manifest.json",
            "source_sha256": info["source_sha256"],
            "license": info["license"],
            "note": "IGES head, pins, wires and embedded flat jacket; every exposed cable section is an XPBD ribbon",
        },
        visual_collision_alignment="Only the IGES head and resting latch are rigid; exposed jacket contacts belong to the deformable ribbon",
        friction=0.6,
        contact_dimension=6,
        grasp_ik_attempts=8,
        grasp_preload_n=3.0,
        grasp_opening_step_m=0.0001,
        grasp_release_force_n=6.0,
        allow_vertical_grasp=True,
        # Grasp site on the plug's physical head.
        grasp_sites=[
            {
                "name": "head",
                "position": [0.006, 0, 0],
                "closing_axis": [0, 0, 1],
                "width_m": geometry.PLUG_HEIGHT,
                "tilts_deg": [0, 20, 35],
                "pregrasp_distance_m": 0.035,
            }
        ],
    )


def switch_asset(split):
    info = _manifest(SWITCH_DIRECTORY)
    parts = geometry.switch_parts()
    sx, sy, sz = geometry.SWITCH_SIZE
    return primitive_asset(
        f"f2-{split}-socket",
        [geometry.PORT_FACE_X + sx / 2, sy + 0.003, sz],
        "#5c6673",
        mass=geometry.SWITCH_MASS,
        pool=split,
        bounds=geometry.switch_extent(),
        visual=[_visual(SWITCH_DIRECTORY, info)],
        collision=parts,
        preserve_material=True,
        provenance={
            "manifest": f"{SWITCH_DIRECTORY}/manifest.json",
            "source_sha256": info["source_sha256"],
            "license": info["license"],
            "note": "GS105 housing, cover, feet and screws from the STEP model; the five keyed RJ45 cavities are procedural",
        },
        visual_collision_alignment="Housing box and feet match the CAD envelope; jack cavities are the same walls in the visual and the physics",
        functional_parts={
            "port_face_x_m": geometry.PORT_FACE_X,
            "target_port_offset_m": geometry.PORT_OFFSET,
            "cavity_depth_m": geometry.CAVITY_DEPTH,
            "clearance_m": geometry.CLEARANCE,
            "chamfer_m": geometry.CHAMFER,
        },
        friction=0.6,
        contact_dimension=6,
        grasp_ik_attempts=8,
        grasp_preload_n=7.0,
        grasp_release_force_n=9.5,
        grasp_opening_step_m=0.00025,
        allow_vertical_grasp=True,
        # Standing on its side: pinch the two large faces near the top edge.
        grasp_sites=[
            {
                "name": "top_faces",
                "position": [-0.010, 0, 0.030],
                "closing_axis": [0, 1, 0],
                "width_m": sy,
                "tilts_deg": [0, 20, 35],
                "pregrasp_distance_m": 0.04,
                "opening_m": 0.07,
            }
        ],
    )


def add_fixed_switch(scene, table_z, *, xy, cable_length_m, reverse_heading=False):
    """A table-mounted GS105 with a pre-inserted, secured cable termination.

    These are authored fixtures, not grasp constraints created by the policy.
    The other switch and the task plug remain independent dynamic bodies.
    ``xy`` places the switch on the table; ``cable_length_m`` is the flexible
    cable between its plug and the task plug (both from T3's task.yaml).
    """
    asset = switch_asset(scene.split)
    rotation = Rotation.from_euler(
        "z", 0 if reverse_heading else 180, degrees=True
    ) * Rotation.from_euler("x", 90, degrees=True)
    bounds = np.asarray(asset["bounds"])
    corners = np.array(np.meshgrid(*bounds.T)).T.reshape(-1, 3)
    position = np.array([*xy, table_z - rotation.apply(corners)[:, 2].min()])
    add_body(
        scene,
        "fixed_switch",
        asset,
        position.tolist(),
        quaternion=rotation.as_quat().tolist(),
        static=True,
        tags=["table_fixture"],
    )
    keyed = rotation * Rotation.from_quat(geometry.PLUG_IN_JACK_ROTATION)
    plug_position = position + rotation.apply(
        np.asarray(geometry.PORT_OFFSET) + [geometry.MATED_X, 0, 0]
    )
    add_body(
        scene,
        "cable_end_plug",
        plug_asset(scene.split),
        plug_position.tolist(),
        quaternion=keyed.as_quat().tolist(),
        static=True,
        tags=["preconnected_fixed_end"],
    )
    scene.metadata["network_link"] = {
        "fixed_device": "fixed_switch",
        "fixed_port_index": geometry.SWITCH_JACK["target_port"],
        "fixed_plug": "cable_end_plug",
        "task_device": "socket",
        "task_plug": "plug",
        "flexible_length_m": cable_length_m,
        "fixture": "table-mounted switch and pre-inserted secured cable end",
    }
    return next(b for b in scene.bodies if b["id"] == "cable_end_plug")


def coaster_asset():
    info = _manifest(COASTER_DIRECTORY)
    return primitive_asset(
        "f2-coaster",
        info["size_m"],
        "#b08a5a",
        shape="cylinder",
        mass=info["mass_kg"],
        pool="fixture",
        bounds=info["bounds_m"],
        visual=[_visual(COASTER_DIRECTORY, info)],
        collision=[dict(p) for p in info["collision"]["parts"]],
        preserve_material=True,
        provenance={
            "manifest": f"{COASTER_DIRECTORY}/manifest.json",
            "source_sha256": info["source_sha256"],
            **info["attribution"],
        },
        visual_collision_alignment=info["collision"]["method"],
        friction=0.8,
    )
