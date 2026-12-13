"""Shared P4 fixtures: task.yaml, rest mats, goals and the puzzle asset helper."""

from dataclasses import asdict

import numpy as np

from sim_exam.core.scene import Checkpoint, add_body, primitive_asset
from sim_exam.core.station import TABLE_TOP_Z as Z
from sim_exam.core.station import reference_view
from sim_exam.tasks import config
from sim_exam.tasks.common.object_geometry import wood_asset
from sim_exam.tasks.common.wood_appearance import apply_wood_appearance

CONFIG = config.load(__file__)
LAYOUT = CONFIG["layout"]
MAT_SIZE = LAYOUT["mat_size_m"]
MAT_CENTERS = {side: mat["xy_m"] for side, mat in LAYOUT["mats"].items()}
MAT_LABELS = {side: mat["label"] for side, mat in LAYOUT["mats"].items()}
# How an instruction names each mat (goal names and labels keep MAT_LABELS).
MAT_PROMPTS = {side: mat["prompt"] for side, mat in LAYOUT["mats"].items()}
FELT = "tasks/b4/felt"


def box(lo, hi):
    """A box collision part spanning the corners ``lo`` and ``hi``."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return {
        "shape": "box",
        "size": (hi - lo).tolist(),
        "position": ((lo + hi) / 2).tolist(),
    }


def mat_asset(side):
    """A nonwoven felt visual around the original rigid support box."""
    return primitive_asset(
        f"b4_mat_{side}",
        MAT_SIZE,
        "#6f7d8a",
        mass=0.2,
        visual=[
            {
                "shape": "mesh",
                "path": f"{FELT}/{side}.glb",
                "preserve_material": True,
                "preserve_vertex_normals": True,
            }
        ],
        preserve_material=True,
        provenance={
            "generator": "scripts/assets/prepare-b4-felt.py",
            "manifest": f"{FELT}/manifest.json",
        },
        visual_collision_alignment="Softened visual rim is inset inside the unchanged flat support box",
    )


def add_mats(scene):
    for side, (x, y) in MAT_CENTERS.items():
        add_body(
            scene,
            f"mat_{side}",
            mat_asset(side),
            [x, y, Z + MAT_SIZE[2] / 2],
            static=True,
            tags=["fixture", "mat"],
        )
        scene.regions[f"rest_{side}"] = {
            "center": [x, y, Z + MAT_SIZE[2]],
            "half_size": [MAT_SIZE[0] / 2, MAT_SIZE[1] / 2, 0.08],
            "floor_z": Z + MAT_SIZE[2],
        }


def puzzle_asset(identity, parts, size, color, split, **metadata):
    asset = wood_asset(identity, parts, size, color, split=split, **metadata)
    asset["provenance"]["generator"] = "sim_exam.b4.v1"
    return apply_wood_appearance(
        asset, color, finish="wood" if color == "cream" else "stain"
    )


def checkpoint(identity, weight, predicate, label, description, **kwargs):
    args = kwargs.pop("args", {})
    c = asdict(Checkpoint(identity, weight, predicate, args, **kwargs))
    c["label"] = label
    c["description"] = description
    return c


def add_goals(scene, make_goal, view_target, view_eye):
    """Two goal variants built by ``make_goal(variant, side)`` on a shared scene.

    L1 and L3 variants choose the mat side; L2 variants differ by whether the
    slider must be pushed back.
    """
    for variant, side in enumerate(["left", "right"]):
        goal = make_goal(variant, side)
        goal.setdefault("id", f"mat_{side}")
        goal.setdefault("views", [reference_view(target=view_target, eye=view_eye)])
        goal.setdefault("quality", {"metric": "puzzle_force", "pass": 0.5})
        scene.goals.append(goal)


def jitter(rng, amount):
    return float(rng.uniform(-amount, amount))


def yaw_quaternion(yaw):
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("z", yaw).as_quat().tolist()


def region_targets(scene, body, side, position, quaternion=(0, 0, 0, 1)):
    return [
        {
            "body": body,
            "asset_id": next(b["asset_id"] for b in scene.bodies if b["id"] == body),
            "position": list(map(float, position)),
            "quaternion": list(quaternion),
            "region": f"rest_{side}",
        }
    ]


__all__ = [
    "CONFIG",
    "LAYOUT",
    "MAT_CENTERS",
    "MAT_LABELS",
    "MAT_PROMPTS",
    "MAT_SIZE",
    "Z",
    "add_goals",
    "add_mats",
    "checkpoint",
    "jitter",
    "np",
    "puzzle_asset",
    "region_targets",
    "yaw_quaternion",
]
