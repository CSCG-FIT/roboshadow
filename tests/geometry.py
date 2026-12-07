"""Convex-part overlap and arm-reach bounds for scene layout tests."""

from typing import NamedTuple

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import geometry_mesh
from sim_exam.core.station import robot_link_poses

MARGIN = 0.0002
"""Default depth (m) two solids must share to count as overlapping."""


class Solid(NamedTuple):
    """A convex solid in the world: ``planes @ [x, 1] <= 0`` inside."""

    planes: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def transform(position, quaternion):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    t[:3, 3] = position
    return t


def solid(vertices, pose=None):
    """The convex hull of ``vertices`` placed by the 4x4 ``pose``."""
    vertices = np.asarray(vertices, dtype=float)
    if pose is not None:
        vertices = vertices @ pose[:3, :3].T + pose[:3, 3]
    return Solid(
        ConvexHull(vertices).equations, vertices.min(axis=0), vertices.max(axis=0)
    )


def solids(asset, pose=None):
    """Every non-fluid collision part of ``asset`` placed by ``pose``."""
    return [
        solid(geometry_mesh(part).vertices, pose)
        for part in asset["collision"]
        if part.get("collision_mode") != "fluid"
    ]


def overlap(a, b, margin=MARGIN):
    """Whether two convex solids, each shrunk by ``margin``, intersect (an LP)."""
    lower, upper = np.maximum(a.lower, b.lower), np.minimum(a.upper, b.upper)
    if np.any(upper - lower <= margin):
        return False
    planes = np.r_[a.planes, b.planes]
    result = linprog(
        np.zeros(3),
        A_ub=planes[:, :3],
        b_ub=-planes[:, 3] - margin,
        bounds=list(zip(lower, upper)),
        method="highs",
    )
    return result.status == 0


def reach(robot, tcp_offset, finger_m=0.04):
    """Joint 1's axis (xy) and an upper bound on how far the open fingers reach.

    The triangle inequality over the URDF chain from link 1 to link 6, plus the
    TCP offset and the opened fingers, bounds the reach in every orientation.
    """
    poses = robot_link_poses(robot)
    chain = np.array([poses[f"link{i}"][:3, 3] for i in range(1, 7)])
    bound = np.linalg.norm(np.diff(chain, axis=0), axis=1).sum()
    return chain[0, :2], bound + np.linalg.norm(tcp_offset) + finger_m
