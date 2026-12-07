"""Lens distortion of the work cameras.

A camera may carry ``distortion: {"model": "opencv_brown_conrady", "coeffs":
[k1, k2, p1, p2, k3]}`` in normalized optical coordinates, as calibrated on
the real camera. Both renderers are pinhole: they render a pinhole canvas
``margin`` pixels larger on every side, with the same focal lengths and
principal point, and ``LensWarp`` resamples it into the distorted image. Pixel
centres sit at ``i + 0.5`` (``core/cameras.py``). Cameras without nonzero
coefficients are pinhole and pass through unchanged.
"""

from functools import lru_cache

import cv2
import numpy as np

MODEL = "opencv_brown_conrady"
TERMINATION = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12)


def coefficients(camera):
    """``[k1, k2, p1, p2, k3]`` of ``camera``, or ``None`` for a pinhole camera."""
    distortion = camera.get("distortion") or {}
    values = np.asarray(distortion.get("coeffs", []), float)
    if not values.size or not values.any():
        return None
    if distortion.get("model") != MODEL or values.shape != (5,):
        raise ValueError(f"Unsupported lens distortion: {distortion}")
    if not np.isfinite(values).all():
        raise ValueError("Lens distortion coefficients must be finite")
    return values


def _matrix(intrinsics):
    return np.array(
        [
            [intrinsics["fx"], intrinsics.get("skew", 0.0), intrinsics["cx"]],
            [0, intrinsics["fy"], intrinsics["cy"]],
            [0, 0, 1.0],
        ]
    )


def project(camera, optical):
    """Continuous pixel coordinates of optical-frame points (``z > 0``)."""
    optical = np.asarray(optical, float).reshape(-1, 3)
    values = coefficients(camera)
    if values is None:
        values = np.zeros(5)
    pixels, _ = cv2.projectPoints(
        optical, np.zeros(3), np.zeros(3), _matrix(camera["intrinsics"]), values
    )
    return pixels.reshape(-1, 2)


def undistort(camera, pixels):
    """Normalized pinhole coordinates seen at distorted continuous ``pixels``."""
    pixels = np.asarray(pixels, float).reshape(-1, 1, 2)
    values = coefficients(camera)
    matrix = _matrix(camera["intrinsics"])
    if values is None:
        return cv2.undistortPoints(pixels, matrix, None).reshape(-1, 2)
    return cv2.undistortPointsIter(
        pixels, matrix, values, None, None, TERMINATION
    ).reshape(-1, 2)


@lru_cache(maxsize=16)
def _warp(key):
    width, height, fx, fy, cx, cy, skew, coeffs = key
    camera = {
        "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "skew": skew},
        "distortion": {"model": MODEL, "coeffs": list(coeffs)},
    }
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    normalized = undistort(camera, np.stack((u, v), axis=-1)).reshape(height, width, 2)
    pinhole = np.stack(
        (
            fx * normalized[..., 0] + skew * normalized[..., 1] + cx,
            fy * normalized[..., 1] + cy,
        ),
        axis=-1,
    )
    outside = np.maximum(
        np.maximum(-pinhole, 0).max(axis=(0, 1)),
        np.maximum(pinhole - [width, height], 0).max(axis=(0, 1)),
    )
    margin = int(np.ceil(outside.max())) + 2
    # cv2.remap samples integer pixel centres: shift by the canvas margin
    # and from the i + 0.5 convention to OpenCV's.
    maps = (pinhole + margin - 0.5).astype(np.float32)
    return margin, maps[..., 0].copy(), maps[..., 1].copy()


def common_margin(cameras):
    """Canvas margin that serves every camera of ``cameras`` (pixels)."""
    return max(LensWarp(camera).margin for camera in cameras)


class LensWarp:
    """Pinhole canvas of a distorted camera and the resampling back to it.

    The canvas (``canvas_size``, ``canvas_intrinsics``) is the camera to
    render: pinhole, wider by ``margin`` on every side. ``margin`` defaults to
    what the lens needs; renderers that tile cameras of one size pass
    ``common_margin``. ``apply`` turns a canvas image into the camera's image
    (a crop for a pinhole camera).
    """

    def __init__(self, camera, width=None, height=None, *, margin=None):
        width = int(width or camera["width"])
        height = int(height or camera["height"])
        intrinsics = camera["intrinsics"]
        values = coefficients(camera)
        self.distorted = values is not None
        self.size = (width, height)
        if not self.distorted:
            self.margin = int(margin or 0)
            self.canvas_intrinsics = {
                **intrinsics,
                "cx": intrinsics["cx"] + self.margin,
                "cy": intrinsics["cy"] + self.margin,
            }
            self.map_x = self.map_y = None
            return
        key = (
            width,
            height,
            float(intrinsics["fx"]),
            float(intrinsics["fy"]),
            float(intrinsics["cx"]),
            float(intrinsics["cy"]),
            float(intrinsics.get("skew", 0.0)),
            tuple(float(v) for v in values),
        )
        needed, map_x, map_y = _warp(key)
        self.margin = needed if margin is None else int(margin)
        if self.margin < needed:
            raise ValueError(f"Lens margin {self.margin} px is below {needed} px")
        self.map_x = map_x + (self.margin - needed)
        self.map_y = map_y + (self.margin - needed)
        self.canvas_intrinsics = {
            **intrinsics,
            "cx": intrinsics["cx"] + self.margin,
            "cy": intrinsics["cy"] + self.margin,
        }

    @property
    def canvas_size(self):
        return (self.size[0] + 2 * self.margin, self.size[1] + 2 * self.margin)

    def apply(self, image, *, nearest=False):
        """Resample a canvas image (H, W[, C]); ``nearest`` for depth and ids."""
        image = np.asarray(image)
        if image.shape[:2] != self.canvas_size[::-1]:
            raise ValueError(f"Expected a {self.canvas_size} canvas, got {image.shape}")
        if not self.distorted:
            m = self.margin
            return image[m : image.shape[0] - m, m : image.shape[1] - m]
        if nearest:
            # Any dtype (instance ids are int64): index the nearest canvas pixel.
            rows = np.clip(np.rint(self.map_y), 0, image.shape[0] - 1).astype(np.intp)
            cols = np.clip(np.rint(self.map_x), 0, image.shape[1] - 1).astype(np.intp)
            return image[rows, cols]
        return cv2.remap(
            image,
            self.map_x,
            self.map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
