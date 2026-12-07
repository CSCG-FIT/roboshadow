"""User-supplied gold goblet; the same physical asset at all D2 levels."""

import json

from sim_exam.core.scene import primitive_asset
from sim_exam.paths import asset_root

DIRECTORY = "tasks/e1/cup-v1"


def cup_asset():
    manifest = json.loads((asset_root() / DIRECTORY / "manifest.json").read_text())
    collision = json.loads((asset_root() / DIRECTORY / "collision.json").read_text())
    path = f"{DIRECTORY}/{manifest['visual']['file']}"
    # Pinch the rim from above: one finger inside the open bowl, one outside.
    # The physical finger pad spans tool Z=-10..0 mm, centred 5 mm behind TCP.
    rim_radius = 0.04728686
    return primitive_asset(
        "e1_gold_cup",
        manifest["size_m"],
        "#dfaf30",
        mass=manifest["mass_kg"],
        center_of_mass=manifest["center_of_mass_m"],
        inertia=manifest["inertia_kg_m2"],
        bounds=manifest["bounds_m"],
        visual=[
            {
                "shape": "mesh",
                "path": path,
                "mesh_sha256": manifest["visual"]["sha256"],
                "preserve_material": True,
                "preserve_vertex_normals": True,
            }
        ],
        collision=collision["parts"],
        preserve_material=True,
        provenance={
            "manifest": f"{DIRECTORY}/manifest.json",
            "source_sha256": manifest["source_sha256"],
            **manifest["attribution"],
        },
        friction=0.65,
        contact_dimension=6,
        torsional_friction=0.003,
        grasp_opening_step_m=0.0001,
        grasp_low_force_samples=1,
        grasp_release_force_n=6.0,
        grasp_preload_n=3.0,
        grasp_clearance_check_m=0.07,
        grasp_joint_margin_rad=0.04,
        symmetry_axis=[0, 0, 1],
        allow_vertical_grasp=True,
        grasp_site_revision="piper-rim-v4",
        grasp_sites=[
            {
                "name": f"cup_rim_{index}",
                "position": [axis[0] * rim_radius, axis[1] * rim_radius, 0.043],
                "width_m": 0.005,
                "closing_axis": [
                    axis[0] / (1 + 0.48**2) ** 0.5,
                    axis[1] / (1 + 0.48**2) ** 0.5,
                    -0.48 / (1 + 0.48**2) ** 0.5,
                ],
                "tilts_deg": [0, 20, 35],
                "pregrasp_distance_m": 0.025,
                "tcp_offset_m": [0, 0, 0.005],
                "radial_contact": True,
            }
            for index, axis in enumerate(
                (
                    [-(2**-0.5), 2**-0.5, 0],
                    [2**-0.5, 2**-0.5, 0],
                    [0, 1, 0],
                    [1, 0, 0],
                    [0, -1, 0],
                    [-1, 0, 0],
                )
            )
        ],
        visual_collision_alignment="Convex stem/base bands and hollow bowl wall patches clipped from the source mesh; cavity and surface error audit in manifest.",
    )
