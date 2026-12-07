"""Lens distortion of the work cameras (core/lens.py)."""

import numpy as np
import pytest

from sim_exam.core.lens import LensWarp, common_margin, project, undistort

CAMERA = {
    "width": 960,
    "height": 540,
    "intrinsics": {"fx": 682.4, "fy": 680.8, "cx": 488.1, "cy": 281.9},
    "distortion": {
        "model": "opencv_brown_conrady",
        "coeffs": [0.0944, -0.1632, 0.0, 0.0, 0.0],
    },
}


def test_projection_and_undistortion_invert_each_other():
    u, v = np.meshgrid(np.linspace(0, 960, 13), np.linspace(0, 540, 9))
    pixels = np.stack((u.ravel(), v.ravel()), axis=1)
    normalized = undistort(CAMERA, pixels)
    optical = np.c_[normalized, np.ones(len(normalized))] * 0.7
    np.testing.assert_allclose(project(CAMERA, optical), pixels, atol=1e-6)
    pinhole = {**CAMERA, "distortion": {"model": 2, "coeffs": [0.0] * 5}}
    np.testing.assert_allclose(
        project(pinhole, optical) - pixels,
        (normalized - undistort(pinhole, pixels)) * [682.4, 680.8],
        atol=1e-6,
    )


def test_warp_puts_a_canvas_point_where_the_lens_projects_it():
    lens = LensWarp(CAMERA)
    width, height = lens.canvas_size
    canvas = np.zeros((height, width), np.float32)
    point = np.array([0.42, -0.21, 1.0])
    # The pinhole canvas sees the point at the undistorted projection.
    k = lens.canvas_intrinsics
    u, v = k["fx"] * point[0] + k["cx"], k["fy"] * point[1] + k["cy"]
    canvas[int(v) - 3 : int(v) + 4, int(u) - 3 : int(u) + 4] = 1.0
    image = lens.apply(canvas)
    assert image.shape == (540, 960)
    rows, cols = np.nonzero(image > 0.5)
    expected = project(CAMERA, point)[0]
    # Pixel centres sit at i + 0.5.
    assert cols.mean() + 0.5 == pytest.approx(expected[0], abs=1.0)
    assert rows.mean() + 0.5 == pytest.approx(expected[1], abs=1.0)


def test_nearest_warp_keeps_integer_ids_and_pinhole_cameras_crop():
    lens = LensWarp(CAMERA)
    width, height = lens.canvas_size
    ids = np.arange(width * height, dtype=np.int64).reshape(height, width)
    warped = lens.apply(ids, nearest=True)
    assert warped.dtype == np.int64
    assert set(np.unique(warped)) <= set(ids.ravel())
    pinhole = {**CAMERA, "distortion": None}
    shared = common_margin([CAMERA, pinhole])
    assert shared == lens.margin
    crop = LensWarp(pinhole, margin=shared)
    assert crop.canvas_intrinsics["cx"] == CAMERA["intrinsics"]["cx"] + shared
    np.testing.assert_array_equal(crop.apply(ids), ids[shared:-shared, shared:-shared])
    with pytest.raises(ValueError, match="below"):
        LensWarp(CAMERA, margin=lens.margin - 1)
