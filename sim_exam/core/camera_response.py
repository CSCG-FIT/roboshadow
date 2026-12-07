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


def respond(rgb, response):
    """``rgb`` (H, W, 3) uint8 sRGB as the camera's sensor would deliver it."""
    if not response:
        return rgb
    gain = np.asarray(response["white_balance"], dtype=np.float32) * np.float32(
        response["exposure"]
    )
    # The response is fixed per channel, so one 256-entry table per channel.
    table = encode(DECODE[:, None] * gain)
    return table[rgb, np.arange(3)]
