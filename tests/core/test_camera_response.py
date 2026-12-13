"""A camera response is a fixed white balance and exposure on the rendered image."""

import numpy as np
import pytest

from sim_exam.core.camera_response import DECODE, encode, respond, response_lut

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


def test_lut_matches_reference_for_all_values_and_preserves_input():
    gain = np.asarray(RESPONSE["white_balance"], dtype=np.float32) * np.float32(
        RESPONSE["exposure"]
    )
    reference_table = encode(DECODE[:, None] * gain)
    ramp = np.stack([np.arange(256, dtype=np.uint8)] * 3, axis=-1).reshape(16, 16, 3)
    original = ramp.copy()
    mapped = respond(ramp, RESPONSE)
    np.testing.assert_array_equal(mapped, reference_table[ramp, np.arange(3)])
    np.testing.assert_array_equal(ramp, original)
    assert mapped is not ramp

    # Non-contiguous slice (e.g. RGBA[..., :3]) matches reference too.
    rgba = np.random.default_rng(7).integers(0, 256, (10, 12, 4), dtype=np.uint8)
    sliced = rgba[..., :3]
    assert not sliced.flags.c_contiguous
    np.testing.assert_array_equal(
        respond(sliced, RESPONSE), reference_table[sliced, np.arange(3)]
    )

    # In-place mode writes directly into a contiguous writable buffer.
    buf = ramp.copy()
    in_place = respond(buf, RESPONSE, in_place=True)
    assert in_place is buf
    np.testing.assert_array_equal(in_place, mapped)


def test_cached_lut_is_read_only_and_empty_array_contract_matches_reference():
    lut = response_lut(RESPONSE)
    assert lut is not None and not lut.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        lut.fill(0)

    # Empty valid uint8 RGB returns an empty uint8 RGB array.
    empty_u8 = np.empty((0, 4, 3), dtype=np.uint8)
    out_u8 = respond(empty_u8, RESPONSE)
    assert out_u8.shape == (0, 4, 3) and out_u8.dtype == np.uint8
    assert out_u8 is not empty_u8

    # Empty non-uint8 RGB preserves original uint8 output dtype.
    empty_i16 = np.empty((0, 4, 3), dtype=np.int16)
    out_i16 = respond(empty_i16, RESPONSE)
    assert out_i16.shape == (0, 4, 3) and out_i16.dtype == np.uint8

    # Empty 4-channel input still fails broadcasting just like the reference path.
    with pytest.raises(IndexError):
        respond(np.empty((0, 4, 4), dtype=np.uint8), RESPONSE)
