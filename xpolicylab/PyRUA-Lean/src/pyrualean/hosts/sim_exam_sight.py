# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""What the sim-exam robot sees: pixels to world points, and objects measured in 3D.

sim-exam sends, with ``--depth-calibration``, the top camera's depth (float32 metres along
the optical axis, 0 where nothing was hit) and every camera's intrinsic matrix and
camera-to-world pose in the OpenCV optical frame (x right, y down, z along the optical
axis), with pixel centres at ``(col + 0.5, row + 0.5)``.  The wrist cameras have no depth:
a pixel of theirs is a ray, met with a horizontal plane the caller names.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

#: The table top's height in the world frame (sim-exam docs/robot.md): z = 0 is not the table.
TABLE_TOP_Z = -0.008
#: Points less than this above the table top are the table seen through the mask's edge.
ABOVE_TABLE_M = 0.003
#: The lowest points of a mask are often what the object stands on: an object taller than
#: FOOT_MIN_HEIGHT_M has its footprint taken from the points FOOT_M above its lowest.
FOOT_M = 0.003
FOOT_MIN_HEIGHT_M = 0.012
#: A footprint's extent leaves this percentage of its points outside at either end.
TRIM = 1.0
#: A footprint spread this many times further along its principal axis than across it
#: (variances) lies along that axis; a rounder one takes the rectangle of least area.
LONG_FOOTPRINT = 1.4


def _camera(obs: dict[str, Any], camera: str) -> dict[str, Any] | None:
    cam = (obs.get("vision") or {}).get(camera)
    return cam if isinstance(cam, dict) else None


def calibration(cam: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    """``(K, camera_to_world)`` of a camera, or None when the observation has none."""

    k = cam.get("intrinsic_matrix")
    t = cam.get("extrinsics_matrix")
    if t is None:
        t = cam.get("extrinsic_matrix")
    if k is None or t is None:
        return None
    return np.asarray(k, dtype=np.float64), np.asarray(t, dtype=np.float64)


def depth_of(cam: dict[str, Any]) -> np.ndarray | None:
    depth = cam.get("depth")
    if depth is None:
        return None
    depth = np.asarray(depth, dtype=np.float64)
    return depth[..., 0] if depth.ndim == 3 else depth


def rays(k: np.ndarray, t: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """World directions (N x 3) of pixels, scaled to unit depth along the optical axis."""

    pixels = np.stack([cols + 0.5, rows + 0.5, np.ones_like(cols, dtype=float)], axis=-1)
    local = pixels @ np.linalg.inv(k).T  # z = 1: one metre along the optical axis
    return local @ t[:3, :3].T


def world_points(
    cam: dict[str, Any], rows: np.ndarray, cols: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """World points of pixels through the depth image, and which pixels had a depth."""

    cal = calibration(cam)
    depth = depth_of(cam)
    if cal is None or depth is None:
        raise KeyError("no depth image or calibration for this camera")
    k, t = cal
    d = depth[rows, cols]
    valid = np.isfinite(d) & (d > 0)
    points = t[:3, 3] + rays(k, t, rows[valid], cols[valid]) * d[valid, None]
    return points, valid


def _footprint(xy: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """(heading of the long side in degrees from +x within (-90, 90], length, width, centre)."""

    trim = [TRIM, 100.0 - TRIM]

    def extents(deg: float) -> tuple[float, float, float, float, float, np.ndarray, np.ndarray]:
        a = math.radians(deg)
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-u[1], u[0]])
        (ul, uh), (vl, vh) = np.percentile(xy @ u, trim), np.percentile(xy @ v, trim)
        return float((uh - ul) * (vh - vl)), ul, uh, vl, vh, u, v

    spread, axes = np.linalg.eigh(np.cov((xy - xy.mean(axis=0)).T))
    if spread[1] >= LONG_FOOTPRINT * max(float(spread[0]), 1e-12):
        heading = math.degrees(math.atan2(axes[1, 1], axes[0, 1]))
    else:
        coarse = min(np.arange(0.0, 90.0, 2.0), key=lambda d: extents(d)[0])
        heading = min(np.arange(coarse - 2.0, coarse + 2.01, 0.25), key=lambda d: extents(d)[0])
    _, ul, uh, vl, vh, u, v = extents(heading)
    centre = u * (ul + uh) / 2 + v * (vl + vh) / 2
    length, width = uh - ul, vh - vl
    if width > length:
        length, width, heading = width, length, heading + 90.0
    heading = (heading + 90.0) % 180.0 - 90.0
    if heading <= -90.0:
        heading += 180.0
    return heading, float(length), float(width), centre


def object_geometry(points: np.ndarray) -> dict[str, Any] | None:
    """Extent, heading and heights of an object from its visible surface points (N x 3)."""

    pts = points[points[:, 2] > TABLE_TOP_Z + ABOVE_TABLE_M]
    if len(pts) < 12:
        return None
    med = np.median(pts[:, :2], axis=0)
    spread = np.median(np.linalg.norm(pts[:, :2] - med, axis=1))
    pts = pts[np.linalg.norm(pts[:, :2] - med, axis=1) <= max(4.0 * spread, 0.03)]
    if len(pts) < 12:
        return None
    top = float(np.percentile(pts[:, 2], 97))
    low = float(pts[:, 2].min())
    standing = pts[pts[:, 2] > low + FOOT_M] if top - low > FOOT_MIN_HEIGHT_M else pts
    if len(standing) < 12:
        standing = pts
    heading, length, width, mid = _footprint(standing[:, :2])
    return {
        "center_xyz": [
            round(float(mid[0]), 4),
            round(float(mid[1]), 4),
            round((top + TABLE_TOP_Z) / 2, 4),
        ],
        "top_z": round(top, 4),
        "height_m": round(top - TABLE_TOP_Z, 4),
        "length_m": round(length, 4),
        "width_m": round(width, 4),
        "long_axis_deg": round(heading, 1),
        # pointing straight down with roll 0 the fingers close across the heading (yaw):
        # yaw = the long axis closes them across the narrow side
        "grasp_yaw": round(heading, 1),
        "points": int(len(pts)),
    }


def _sam3(primitives: Any) -> Any:
    sam3 = getattr(primitives, "sam3_client", None)
    if sam3 is None:
        raise RuntimeError("sam3_client not configured")
    return sam3


def locate(
    primitives: Any, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
) -> dict[str, Any]:
    """Segment an object by words in the top camera and measure it through the depth image."""

    if not isinstance(text_prompt, str) or not text_prompt.strip():
        return {"error": "text_prompt must be a non-empty string"}
    obs = primitives.env.get_obs()
    primitives._last_obs = obs
    cam = _camera(obs, camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    if depth_of(cam) is None or calibration(cam) is None:
        return {
            "error": f"{camera} has no depth image: locate measures from cam_head; "
            "use segment and back_project(..., plane_z=...) on a wrist camera"
        }
    try:
        sam3 = _sam3(primitives)
    except RuntimeError as exc:
        return {"error": str(exc)}
    res = sam3.segment(cam["color"], text_prompt=text_prompt, min_score=float(min_score))
    if not res.found:
        return {"camera": camera, "found": False, "text_prompt": text_prompt}
    mask = np.asarray(res.mask, dtype=bool)
    rows, cols = np.nonzero(mask)
    out: dict[str, Any] = {
        "camera": camera,
        "found": True,
        "text_prompt": text_prompt,
        "score": round(float(res.score), 3),
        "area_px": int(mask.sum()),
        "centroid_rc": [int(rows.mean()), int(cols.mean())] if len(rows) else None,
    }
    points, _valid = world_points(cam, rows, cols)
    geo = object_geometry(points) if len(points) else None
    if geo is None:
        out["geometry_error"] = "too few points above the table (flat, far or hidden)"
        return out
    out.update(geo)
    return out


def back_project(
    primitives: Any,
    row: int,
    col: int,
    camera: str = "cam_head",
    plane_z: float | None = None,
) -> dict[str, Any]:
    """The world point at a pixel: through the depth image, or on the plane ``z = plane_z``."""

    obs = primitives.env.get_obs()
    primitives._last_obs = obs
    cam = _camera(obs, camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    cal = calibration(cam)
    if cal is None:
        return {
            "error": "the observation has no camera calibration: sim-exam must run with "
            "--depth-calibration"
        }
    shape = np.asarray(cam["color"]).shape
    row, col = int(row), int(col)
    if not (0 <= row < shape[0] and 0 <= col < shape[1]):
        return {"error": f"pixel ({row}, {col}) is outside the {shape[0]}x{shape[1]} image"}
    k, t = cal
    ray = rays(k, t, np.array([row]), np.array([col]))[0]
    origin = t[:3, 3]
    if plane_z is None:
        depth = depth_of(cam)
        if depth is None:
            return {
                "error": f"{camera} has no depth image: pass plane_z, the height of the "
                "surface the pixel shows (e.g. the table top)"
            }
        d = float(depth[row, col])
        if not (math.isfinite(d) and d > 0):
            return {"error": f"no depth at pixel ({row}, {col}): it looks past everything"}
        xyz = origin + ray * d
        surface = "depth"
    else:
        plane_z = float(plane_z)
        if abs(ray[2]) < 1e-9 or (plane_z - origin[2]) / ray[2] <= 0:
            return {"error": f"the ray of pixel ({row}, {col}) never meets z = {plane_z}"}
        d = (plane_z - origin[2]) / ray[2]
        xyz = origin + ray * d
        surface = "plane"
    return {
        "camera": camera,
        "pixel": [row, col],
        "world_xyz": [round(float(v), 4) for v in xyz],
        "depth_m": round(float(d), 4),
        "surface": surface,
    }


#: Read-only tools: nothing in the scene changes.
locate._readonly = True  # type: ignore[attr-defined]
back_project._readonly = True  # type: ignore[attr-defined]

__all__ = ["back_project", "calibration", "locate", "object_geometry", "rays", "world_points"]
