"""The drawn water surface stays on the measured samples."""

import numpy as np
import pytest

from sim_exam.core.fluid_surface import extract_surface


def lattice(spacing, shape):
    axes = [np.arange(n) * spacing for n in shape]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


@pytest.mark.parametrize("spacing", [0.002, 0.003])  # D1 and T2 water samples
def test_surface_ends_within_one_sample_radius_of_the_outer_samples(spacing):
    # Water resting one radius off a vessel wall must not be drawn through it.
    block = lattice(spacing, (10, 10, 10))
    vertices, faces = extract_surface(block, spacing**3, device="cpu")
    assert len(faces)
    beyond = np.r_[vertices.max(0) - block.max(0), block.min(0) - vertices.min(0)]
    assert np.all(beyond > 0.5 * spacing / 2)
    assert np.all(beyond < spacing / 2)


@pytest.mark.parametrize("spacing", [0.002, 0.003])
def test_single_layer_spill_is_one_connected_sheet(spacing):
    import trimesh

    rng = np.random.default_rng(0)
    sheet = lattice(spacing, (30, 30, 1))
    sheet += rng.normal(0, 0.15 * spacing, sheet.shape) * [1, 1, 0.3]
    vertices, faces = extract_surface(sheet, spacing**3, device="cpu")
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    assert len(mesh.split(only_watertight=False)) == 1


def test_an_isolated_droplet_is_drawn():
    vertices, faces = extract_surface(np.zeros((1, 3)), 0.002**3, device="cpu")
    assert len(faces)
    assert np.abs(vertices).max() < 0.001
