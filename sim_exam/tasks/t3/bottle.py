"""User-supplied Thermos bottle for T3 L1; visual, contacts and grasps."""

import json
from functools import lru_cache

from sim_exam.core.scene import primitive_asset
from sim_exam.paths import asset_root

DIRECTORY = "tasks/f2/bottle-v1"
UPPER_GRASP_Z = 0.040
LOWER_GRASP_Z = -0.050


@lru_cache(maxsize=1)
def manifest():
    return json.loads((asset_root() / DIRECTORY / "manifest.json").read_text())


@lru_cache(maxsize=1)
def collision_parts():
    return json.loads((asset_root() / DIRECTORY / "collision.json").read_text())[
        "parts"
    ]


def receiving_site():
    """Grasp site on the bottle's lower body (the upper body is the other one)."""
    return {
        "name": "lower",
        "position": [0, 0, LOWER_GRASP_Z],
        "closing_axis": [0, 1, 0],
        "width_m": manifest()["body_diameter_m"],
        "tilts_deg": [35, 50, 65],
        "approach_signs": [1],
    }


def bottle_asset(split):
    info = manifest()
    path = f"{DIRECTORY}/{info['visual']['file']}"
    diameter = info["body_diameter_m"]
    body_low, body_high = info["body_z_range_m"]
    if not body_low + 0.006 <= LOWER_GRASP_Z <= UPPER_GRASP_Z <= body_high - 0.006:
        raise ValueError("T3 bottle grasp heights must lie on the cylindrical body")
    return primitive_asset(
        f"f2-{split}-bottle",
        info["size_m"],
        "#3b4a5a",
        shape="cylinder",
        mass=info["mass_kg"],
        pool=split,
        bounds=info["bounds_m"],
        center_of_mass=info["center_of_mass_m"],
        inertia=info["inertia_kg_m2"],
        visual=[
            {
                "shape": "mesh",
                "path": path,
                "mesh_sha256": info["visual"]["sha256"],
                "preserve_material": True,
                "preserve_vertex_normals": True,
            }
        ],
        collision=[dict(p) for p in collision_parts()],
        preserve_material=True,
        provenance={
            "manifest": f"{DIRECTORY}/manifest.json",
            "source_sha256": info["source_sha256"],
            **info["attribution"],
        },
        visual_collision_alignment=info["collision"]["method"],
        grasp_ik_attempts=8,
        grasp_preload_n=6,
        friction=0.8,
        contact_dimension=6,
        symmetry_axis=[0, 0, 1],
        grasp_sites=[
            {
                "name": "upper",
                "position": [0, 0, UPPER_GRASP_Z],
                "closing_axis": [0, 1, 0],
                "width_m": diameter,
                "tilts_deg": [35, 50, 65],
            }
        ],
    )
