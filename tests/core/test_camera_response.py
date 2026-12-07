"""A camera response is a fixed white balance and exposure on the rendered image."""

import numpy as np

from sim_exam.core.camera_response import DECODE, encode, respond

RESPONSE = {"white_balance": [0.9, 1.0, 1.1], "exposure": 1.5}


def test_no_response_returns_the_rendered_image():
    rgb = np.random.default_rng(0).integers(0, 256, (4, 5, 3), dtype=np.uint8)
    assert respond(rgb, None) is rgb


def test_response_is_a_fixed_linear_channel_gain():
    grey = encode(np.full((8, 8, 3), 0.2))
    out = DECODE[respond(grey, RESPONSE)][0, 0]
    np.testing.assert_allclose(out, [0.27, 0.3, 0.33], atol=0.005)


def test_a_surface_keeps_its_colour_whatever_else_is_in_view():
    # A grey patch beside a dark or a bright surround: an auto-exposing
    # camera would draw it differently, a locked one does not.
    patch = encode(np.full((8, 8, 3), 0.2))
    dark = np.concatenate([patch, encode(np.full((8, 56, 3), 0.01))], axis=1)
    bright = np.concatenate([patch, encode(np.full((8, 56, 3), 0.8))], axis=1)
    np.testing.assert_array_equal(
        respond(dark, RESPONSE)[:, :8], respond(bright, RESPONSE)[:, :8]
    )


def test_bright_values_clip_like_a_saturated_sensor():
    white = np.full((2, 2, 3), 250, np.uint8)
    assert (respond(white, RESPONSE) == 255).all()
    assert respond(np.zeros((2, 2, 3), np.uint8), RESPONSE).max() == 0
