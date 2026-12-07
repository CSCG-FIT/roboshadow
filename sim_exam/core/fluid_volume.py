"""Water volume sampling and accounting for axisymmetric vessel cavities.

A cavity profile has rows ``[z, r_inner, r_outer]`` in the vessel's local
frame (metres, Z up). These helpers carry no task identity; D1 glassware and
T2 teaware both use them.
"""

import numpy as np
from scipy.integrate import cumulative_trapezoid


def volume_curve(profile):
    p = np.asarray(profile, float)
    return p[:, 0], cumulative_trapezoid(np.pi * p[:, 1] ** 2, p[:, 0], initial=0) * 1e6


def fill_height(profile, volume_ml):
    z, volumes = volume_curve(profile)
    if not 0 <= volume_ml <= volumes[-1]:
        raise ValueError("Water volume exceeds the vessel's physical capacity")
    return float(np.interp(volume_ml, volumes, z))


def inside(points, profile, margin=0):
    p = np.asarray(profile)
    points = np.asarray(points)
    radius = np.interp(points[:, 2], p[:, 0], p[:, 1]) - margin
    return (
        (points[:, 2] >= p[0, 0] + margin)
        & (points[:, 2] <= p[-1, 0] - margin)
        & (np.linalg.norm(points[:, :2], axis=1) < radius)
    )


def sample_water(profile, volume_ml, spacing=0.002):
    """Equal-volume continuum quadrature points; no rigid spheres or contacts."""
    p = np.asarray(profile)
    height = fill_height(profile, volume_ml)
    radius = float(p[:, 1].max())
    xy = np.arange(-radius + spacing / 2, radius, spacing)
    z = np.arange(p[0, 0] + spacing / 2, height, spacing)
    points = np.stack(np.meshgrid(xy, xy, z, indexing="ij"), axis=-1).reshape(-1, 3)
    points = points[inside(points, profile, margin=spacing * 0.15)]
    if not len(points):
        raise ValueError("Water initialization has no material samples")
    return points, volume_ml * 1e-6 / len(points)
