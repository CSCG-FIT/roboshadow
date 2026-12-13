"""Metric calligraphy brush and hollow wooden holder assets."""

import json

from sim_exam.core.scene import primitive_asset, scene_bounds
from sim_exam.paths import asset_root

DIRECTORY = "tasks/c1"
TIP_LOCAL = [0.0, 0.0, -0.10]
# The brush lays ink only while its shaft (hair down) is within this angle of
# vertical; the instruction states the same value.
MAX_TILT_DEG = 30.0


def paper_surface_z(scene):
    """The static writing surface from the hashed paper body and dimensions."""
    paper = next(body for body in scene.bodies if body["id"] == "paper")
    return float(scene_bounds(paper, scene.assets[paper["asset_id"]])[1][2])


def mesh_asset(identity, filename, size, color, *, mass, collision):
    asset = primitive_asset(identity, size, color, mass=mass)
    asset.update(
        visual=[
            {
                "shape": "mesh",
                "path": f"{DIRECTORY}/{filename}.glb",
                "preserve_material": True,
            }
        ],
        preserve_material=True,
        collision=json.loads((asset_root() / DIRECTORY / collision).read_text()),
        provenance=json.loads((asset_root() / DIRECTORY / "manifest.json").read_text()),
    )
    return asset


def brush_asset(split):
    manifest = json.loads((asset_root() / DIRECTORY / "manifest.json").read_text())
    asset = mesh_asset(
        "bamboo_brush",
        "brush",
        manifest["brush"]["size_m"],
        "#816b43",
        mass=0.025,
        collision="brush-collision.json",
    )
    asset.update(
        pool=split,
        tool_tip_m=TIP_LOCAL,
        symmetry_axis=[0, 0, 1],
        grasp_preload_n=3.0,
        # Explicit acceleration-space rigid contact references for the thin
        # shaft, following the existing thin-object contact adapter contract.
        contact_solref=[-3000.0 / 0.025, -2 * (3000.0 / 0.025) ** 0.5],
        contact_solref_mode="raw",
        # Allow the finite finger-pad rolling friction defined by this task.
        contact_dimension=6,
        torsional_friction=0.003,
        grasp_sites=[
            {
                "name": "holder_pickup",
                "position": [0, 0, 0.005],
                "closing_axis": [0.70710678, 0.70710678, 0],
                "width_m": 0.0105,
                "tilts_deg": [0, 20, 35, 50, 65, 80, 90],
            },
            {
                "name": "handover_shaft",
                "position": [0, 0, 0.04],
                "closing_axis": [1, 0, 0],
                "width_m": 0.0065,
                "opening_m": 0.03,
                "tilts_deg": [0, 20, 35, 50, 65, 80, 90],
            },
            {
                "name": "overhanging_shaft",
                "position": [0, 0, 0.055],
                "closing_axis": [1, 0, 0],
                "width_m": 0.0065,
                "tilts_deg": [0, 20, 35, 50, 65, 80, 90],
            },
            {
                "name": "writing_shaft",
                "position": [0, 0, 0.005],
                "closing_axis": [1, 0, 0],
                "width_m": 0.0105,
                "tilts_deg": [0, 20, 35, 50, 65, 80, 90],
            },
            {
                "name": "lower_shaft",
                "position": [0, 0, 0.005],
                "closing_axis": [0, 1, 0],
                "width_m": 0.0105,
                "tilts_deg": [0, 20, 35, 50, 65, 80, 90],
            },
            {
                "name": "shaft",
                "position": [0, 0, -0.015],
                "closing_axis": [0, 1, 0],
                "width_m": 0.008,
                "tilts_deg": [0, 20, 35, 50, 65, 80, 90],
            },
        ],
    )
    return asset


def holder_asset():
    return mesh_asset(
        "wood_brush_holder",
        "holder-60mm",
        [0.052, 0.052, 0.060],
        "#836649",
        mass=0.2,
        collision="holder-collision.json",
    )


def rack_asset():
    asset = mesh_asset(
        "wood_brush_rack",
        "rack",
        [0.132, 0.052, 0.131],
        "#836649",
        mass=0.2,
        collision="rack-collision.json",
    )
    asset["provenance"] = json.loads(
        (asset_root() / DIRECTORY / "rack-manifest.json").read_text()
    )
    return asset
