"""Coordinate contract for S2's [world X, world Y] ink atlas."""

import numpy as np


def atlas_image(atlas):
    """Convert [X,Y,...] to top-left image [row=-Y,col=X,...]."""
    return np.swapaxes(np.asarray(atlas), 0, 1)[::-1].copy()


def paper_texture_uv(vertices):
    """Native/glTF top-left UVs for the 240x260mm paper's local vertices.

    Native add_mesh consumes these directly. Trimesh uses bottom-left
    UVs internally and flips V on GLB export, so that route must flip V once.
    """
    vertices = np.asarray(vertices)
    return np.column_stack(
        ((vertices[:, 0] + 0.12) / 0.24, 1 - (vertices[:, 1] + 0.13) / 0.26)
    ).astype(np.float32)
