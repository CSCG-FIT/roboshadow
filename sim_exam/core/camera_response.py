"""Per-camera sensor response applied to rendered 8-bit sRGB images.

A scene camera may carry ``response``, the part of a real camera's image
that the shared renderer lighting cannot reproduce per camera:

- ``white_balance``: linear-RGB channel gains.
- ``exposure``: one linear gain on all channels.

Both are fixed, so a surface keeps its colour whatever else is in view; the
scene's lighting does not change, so a locked camera needs no metering.
The renderer output is decoded to linear RGB, scaled and encoded again;
values above 1 clip like a saturated sensor. Cameras without ``response``
are returned unchanged.
"""

from functools import lru_cache

import cv2
import numpy as np


def _decode_table():
    c = np.arange(256, dtype=np.float64) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(
        np.float32
    )


DECODE = _decode_table()


def encode(linear):
    c = np.clip(linear, 0, 1)
    srgb = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    return np.rint(srgb * 255).astype(np.uint8)


@lru_cache(maxsize=64)
def _lut(white_balance, exposure):
    gain = np.asarray(white_balance, dtype=np.float32) * np.float32(exposure)
    # The response is fixed per channel, so one 256-entry table per channel.
    lut = np.ascontiguousarray(encode(DECODE[:, None] * gain).reshape(1, 256, 3))
    lut.setflags(write=False)
    return lut


def response_lut(response):
    """Cached read-only ``(1, 256, 3)`` uint8 LUT for ``cv2.LUT``, or ``None``."""
    if not response:
        return None
    white_balance = tuple(float(value) for value in response["white_balance"])
    return _lut(white_balance, float(response["exposure"]))


def respond(rgb, response, *, in_place=False):
    """``rgb`` (H, W, 3) uint8 sRGB as the camera's sensor would deliver it."""
    lut = response_lut(response)
    if lut is None:
        return rgb
    image = np.asarray(rgb)
    if image.dtype == np.uint8 and image.ndim >= 1 and image.shape[-1] == 3:
        if image.size == 0:
            return (
                image
                if (in_place and image is rgb and image.flags.writeable)
                else image.copy()
            )
        if image.ndim == 3 and image.flags.c_contiguous:
            dst = (
                image if (in_place and image is rgb and image.flags.writeable) else None
            )
            return cv2.LUT(image, lut, dst=dst)
        contiguous = np.ascontiguousarray(image)
        flat = contiguous.reshape(-1, 1, 3)
        dst = (
            flat if (in_place and contiguous is rgb and image.flags.writeable) else None
        )
        return cv2.LUT(flat, lut, dst=dst).reshape(image.shape)
    return lut[0][image, np.arange(3)]
