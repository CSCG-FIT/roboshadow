"""Procedural fixture geometry for D2-M2; scene builders import no simulator."""

from copy import deepcopy
from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.scene import Checkpoint, primitive_asset
from sim_exam.core.station import reference_view


def box(size, position=(0, 0, 0), quaternion=None):
    return dict(
        shape="box",
        size=list(size),
        position=list(position),
        quaternion=quaternion or [0, 0, 0, 1],
    )


def ring(radius, height, thickness, z=0, segments=24):
    return [
        box(
            [thickness, 2 * radius * np.tan(np.pi / segments), height],
            [radius * np.cos(a), radius * np.sin(a), z],
            Rotation.from_euler("z", a).as_quat().tolist(),
        )
        for a in np.linspace(0, 2 * np.pi, segments, endpoint=False)
    ]


def compound(identity, size, color, parts, mass=0.1, **kwargs):
    asset = primitive_asset(identity, size, color, mass=mass, **kwargs)
    asset.update(visual=parts, collision=parts)
    return asset


def bowl(identity, radius=0.05, height=0.04, color="#e9dfcb"):
    return compound(
        identity,
        [2 * radius, 2 * radius, height],
        color,
        [
            dict(
                shape="cylinder",
                size=[2 * radius, 2 * radius, 0.004],
                position=[0, 0, -height / 2 + 0.002],
            ),
            *ring(radius - 0.002, height, 0.004),
        ],
        0.07,
        grasp_axes=[0, 1],
        grasp_offset_m=[radius - 0.002, 0, 0.009],
        grasp_from_top_m=0.008,
        grasp_tilts_deg=[0, 20, 35],
    )


def goals(
    scene,
    identity,
    targets,
    instruction,
    checkpoints,
    metric="target_pose",
    count=1,
    **extra,
):
    """``count`` goals; one for a level whose scene decides the goal
    (``goal_mode: scene_objective``), more when the caller makes them differ."""
    for variant in range(count):
        scene.goals.append(
            dict(
                id=identity if count == 1 else f"{identity}_{variant}",
                instruction=instruction,
                targets=deepcopy(targets),
                checkpoints=[asdict(c) for c in checkpoints],
                quality={"metric": metric},
                views=[reference_view()],
                **extra,
            )
        )
    scene.metadata.update(
        task_revision=f"{scene.task}-v0.3-feasibility",
    )


def cp(identity, weight, predicate, **args):
    return Checkpoint(identity, weight, predicate, args)


def target(scene, body, xyz):
    return dict(
        body=body,
        asset_id=next(b["asset_id"] for b in scene.bodies if b["id"] == body),
        position=list(xyz),
        quaternion=[0, 0, 0, 1],
    )
