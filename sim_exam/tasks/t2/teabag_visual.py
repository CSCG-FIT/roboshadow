"""Detailed tea-bag appearance embedded in the measured FEM grid.

The physical bag is a 6 x 2 x 8 hexahedral grid of 4 mm cells (189 nodes). The
visual surface below is a pillow-shaped filter-paper envelope with crimped top
and bottom seams, folded side edges and a staple where the string attaches.
Every visual vertex stores trilinear weights of the eight nodes of the rest
cell that contains it, so it follows the measured node positions exactly and
never moves or constrains the simulated material.
"""

from functools import lru_cache

import numpy as np

CELL_M = 0.004
DIMS = (6, 2, 8)
SIZE_M = np.array(DIMS) * CELL_M  # 24 x 8 x 32 mm
SEAM_M = 0.0035
EDGE_HALF_M = 0.00018
PILLOW_HALF_M = 0.0032
STAPLE_SIZE_M = np.array([0.0055, 0.0011, 0.0013])


def _grid_nodes():
    nx, ny, nz = (d + 1 for d in DIMS)
    k, j, i = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    return np.stack([i, j, k], axis=-1).reshape(-1, 3) * CELL_M


def _half_thickness(x, z):
    """Pillow half-thickness (m) over the bag face; thin at seams and folds."""
    u = np.clip((x - SIZE_M[0] / 2) / (SIZE_M[0] / 2), -1, 1)
    across = (1 - u**2) ** 0.35
    inner = np.clip(
        np.minimum(z - SEAM_M, SIZE_M[2] - SEAM_M - z) / 0.004, 0, 1
    )  # smooth rise out of each seam
    along = inner**2 * (3 - 2 * inner)
    return EDGE_HALF_M + (PILLOW_HALF_M - EDGE_HALF_M) * across * along


@lru_cache(maxsize=1)
def bag_surface(columns=49, rows=65):
    """Rest-frame surface relative to the grid origin.

    Returns (vertices[N,3] m, triangles[M,3], uv[N,2]). Front sheet (+Y) uses
    the left half of the texture, back sheet the right half; a narrow strip
    closes the folded perimeter.
    """
    x = np.linspace(0, SIZE_M[0], columns)
    z = np.linspace(0, SIZE_M[2], rows)
    xx, zz = np.meshgrid(x, z)
    half = _half_thickness(xx, zz)
    seam = (zz < SEAM_M) | (zz > SIZE_M[2] - SEAM_M)
    # Heat-crimped seams: a fine ridge pattern pressed into both sheets.
    half = np.where(
        seam,
        EDGE_HALF_M + 0.00012 * (0.5 + 0.5 * np.cos(2 * np.pi * xx / 0.0011)),
        half,
    )
    center_y = SIZE_M[1] / 2
    vertices, uv = [], []
    for sign, u_offset in [(1, 0.0), (-1, 0.5)]:
        y = center_y + sign * half
        xs = xx if sign > 0 else SIZE_M[0] - xx  # mirror so the back reads upright
        vertices.append(np.stack([xx, y, zz], axis=-1).reshape(-1, 3))
        uv.append(
            np.stack(
                [u_offset + 0.5 * xs / SIZE_M[0], zz / SIZE_M[2]], axis=-1
            ).reshape(-1, 2)
        )
    vertices = np.concatenate(vertices)
    uv = np.concatenate(uv)
    count = rows * columns
    triangles = []
    for sheet, flip in [(0, False), (count, True)]:
        for r in range(rows - 1):
            for c in range(columns - 1):
                a = sheet + r * columns + c
                b, d, e = a + 1, a + columns, a + columns + 1
                quad = [[a, d, b], [b, d, e]]
                triangles += [t[::-1] for t in quad] if flip else quad
    # Perimeter strip joining the two sheets (fold / seam edge).
    ring = (
        [c for c in range(columns)]
        + [r * columns + columns - 1 for r in range(1, rows)]
        + [(rows - 1) * columns + c for c in range(columns - 2, -1, -1)]
        + [r * columns for r in range(rows - 2, 0, -1)]
    )
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        triangles += [[a, b, a + count], [b, b + count, a + count]]
    return (
        vertices.astype(np.float64),
        np.asarray(triangles, dtype=np.int32),
        uv.astype(np.float32),
    )


@lru_cache(maxsize=1)
def staple_surface():
    """Small folded steel staple through the top seam, below the string start."""
    half = STAPLE_SIZE_M / 2
    center = np.array([SIZE_M[0] / 2, SIZE_M[1] / 2, SIZE_M[2] - 0.0016])
    corners = np.array(
        [[sx, sy, sz] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)], float
    )
    vertices = center + corners * half
    faces = np.array(
        [
            [0, 2, 1],
            [1, 2, 3],
            [4, 5, 6],
            [5, 7, 6],
            [0, 1, 4],
            [1, 5, 4],
            [2, 6, 3],
            [3, 6, 7],
            [0, 4, 2],
            [2, 4, 6],
            [1, 3, 5],
            [3, 7, 5],
        ],
        dtype=np.int32,
    )
    return vertices, faces


def embedding(points, rest_nodes, origin):
    """Eight node indices and trilinear weights per point (rest frame)."""
    nodes = np.asarray(rest_nodes, float) - np.asarray(origin, float)
    expected = _grid_nodes()
    order = np.lexsort(np.round(expected / CELL_M).astype(int).T[::-1])
    measured = np.lexsort(np.round(nodes / CELL_M).astype(int).T[::-1])
    if (
        len(nodes) != len(expected)
        or np.abs(nodes[measured] - expected[order]).max() > 1e-6
    ):
        raise ValueError("Tea-bag visual requires the authored 6x2x8 FEM rest grid")
    lookup = np.empty(len(nodes), dtype=int)
    lookup[order] = measured  # grid index -> model node index
    nx, ny, _ = (d + 1 for d in DIMS)
    local = np.asarray(points, float) / CELL_M
    cell = np.clip(np.floor(local).astype(int), 0, np.array(DIMS) - 1)
    t = np.clip(local - cell, 0, 1)
    indices, weights = [], []
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                i, j, k = cell[:, 0] + dx, cell[:, 1] + dy, cell[:, 2] + dz
                grid = k * nx * ny + j * nx + i
                indices.append(lookup[grid])
                weights.append(
                    (t[:, 0] if dx else 1 - t[:, 0])
                    * (t[:, 1] if dy else 1 - t[:, 1])
                    * (t[:, 2] if dz else 1 - t[:, 2])
                )
    return np.stack(indices, axis=1), np.stack(weights, axis=1)


def deform(nodes, embedded):
    indices, weights = embedded
    return np.einsum("nk,nkd->nd", weights, np.asarray(nodes)[indices])


def vertex_normals(vertices, triangles):
    v = np.asarray(vertices, float)
    face = np.cross(
        v[triangles[:, 1]] - v[triangles[:, 0]], v[triangles[:, 2]] - v[triangles[:, 0]]
    )
    normals = np.zeros_like(v)
    for k in range(3):
        np.add.at(normals, triangles[:, k], face)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
