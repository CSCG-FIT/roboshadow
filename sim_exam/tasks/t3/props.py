"""T3 L3 props: the scanned red ball and glass bowls at T3 sizes.

Visuals are the M2 user attachments copied by ``scripts/assets/prepare-f2-l3-props.py``;
contact hulls are refitted there for the 50 mm ball and 150 mm bowls.
"""

import json
from functools import lru_cache

from sim_exam.core.scene import primitive_asset
from sim_exam.paths import asset_root

BALL_DIRECTORY = "tasks/f2/red-ball-v1"
BOWL_DIRECTORY = "tasks/f2/glass-bowl-v1"


@lru_cache(maxsize=2)
def _contacts(directory):
    return json.loads((asset_root() / directory / "collision.json").read_text())


@lru_cache(maxsize=2)
def _manifest(directory):
    return json.loads((asset_root() / directory / "manifest.json").read_text())


def _visual(directory, size):
    path = f"{directory}/visual.glb"
    return {
        "shape": "mesh",
        "path": path,
        "scale": list(size),
        "mesh_sha256": _manifest(directory)["visual_sha256"],
        "preserve_material": True,
        "preserve_vertex_normals": True,
    }


def _provenance(directory):
    contacts = _contacts(directory)
    return {
        "visual": _manifest(directory),
        "collision": {k: v for k, v in contacts.items() if k != "parts"},
    }


def ball_diameter():
    return _contacts(BALL_DIRECTORY)["size_m"][0]


def red_ball_asset(split):
    contacts = _contacts(BALL_DIRECTORY)
    size = contacts["size_m"]
    return primitive_asset(
        f"f2-{split}-red-ball",
        size,
        "#c0262a",
        shape="sphere",
        mass=0.025,
        pool=split,
        bounds=contacts["bounds_m"],
        visual=[_visual(BALL_DIRECTORY, size)],
        # Analytic sphere contact: the scanned ball deviates from a sphere by
        # under 1 mm at this size, and faceted hulls produced impulsive finger
        # force spikes when the pinched ball rolled across facet edges.
        collision=[{"shape": "sphere", "size": list(size)}],
        preserve_material=True,
        provenance=_provenance(BALL_DIRECTORY),
        visual_collision_alignment=(
            "Analytic sphere of the scan's bounding diameter; scanned surface "
            f"within {contacts['sampled_collision_surface_distance_m']['max'] * 1000:.1f} mm "
            "of the fitted 128-vertex hull in collision.json"
        ),
        friction=0.9,
        contact_dimension=6,
        rolling_friction=0.002,
        torsional_friction=0.002,
        orientation_symmetries="SO(3)",
        grasp_ik_attempts=8,
        # Firm pinch: during a toss friction alone must carry the ball through
        # the hand's acceleration.
        grasp_preload_n=7.0,
        grasp_release_force_n=9.5,
        allow_vertical_grasp=True,
        # Grasp sites on a band 6 mm above the equator, clear of the glass
        # bowl the ball rests in.
        grasp_sites=[
            {
                "name": f"band_{name}",
                "position": [0, 0, 0.006],
                "closing_axis": axis,
                "width_m": 2 * (0.025**2 - 0.006**2) ** 0.5,
                "tilts_deg": [20, 35, 50],
            }
            for name, axis in [("x", [1, 0, 0]), ("y", [0, 1, 0])]
        ],
    )


def bowl_floor_z():
    """Height of the bowl's inner floor above the asset origin."""
    return _contacts(BOWL_DIRECTORY)["floor_top_z_m"]


def glass_bowl_asset(identity):
    contacts = _contacts(BOWL_DIRECTORY)
    size = contacts["size_m"]
    asset = primitive_asset(
        identity,
        size,
        "#9fb7c4",
        shape="cylinder",
        mass=0.25,
        pool="fixture",
        bounds=contacts["bounds_m"],
        visual=[_visual(BOWL_DIRECTORY, size)],
        collision=[dict(p) for p in contacts["parts"]],
        preserve_material=True,
        material_extensions={
            "KHR_materials_transmission": {"transmissionFactor": 0.95},
            "KHR_materials_ior": {"ior": 1.45},
        },
        provenance=_provenance(BOWL_DIRECTORY),
        visual_collision_alignment=contacts["method"],
        friction=0.5,
        functional_parts={"opening_radius_m": size[0] / 2 - 0.006},
    )
    return asset
