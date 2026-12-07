"""Extract a continuous visual surface from measured fluid material points.

This module never changes physics. The surface is the zero set of Zhu and
Bridson's implicit function (SIGGRAPH 2005): at each grid node, the distance
to the kernel-weighted mean of the nearby samples minus a drawn radius. A
flat layer of samples ends within one sample radius of its centres, so water
resting one radius off a vessel wall stays inside the wall instead of crossing
it, and a single layer of spilled samples stays one connected sheet. All
disconnected splashes remain in the field.
"""

from functools import lru_cache

import numpy as np

# Kernel support of the weighted mean, in sample spacings (twice the radius).
SUPPORT_SPACINGS = 2.0
# Drawn radius per sample radius. At the full radius, settled T2 kettle water
# still crossed the 1.4 mm wall by up to 0.27 mm where the body bulges; at 0.8
# no vertex leaves the outer wall and a single layer still forms one sheet.
RADIUS_SCALE = 0.8


@lru_cache(maxsize=1)
def _field_kernel():
    import warp as wp

    @wp.kernel
    def implicit_field(
        grid: wp.uint64,
        points: wp.array(dtype=wp.vec3),
        origin: wp.vec3,
        spacing: float,
        support: float,
        radius: float,
        field: wp.array3d(dtype=float),
    ):
        i, j, k = wp.tid()
        node = origin + spacing * wp.vec3(float(i), float(j), float(k))
        weight = float(0.0)
        mean = wp.vec3(0.0)
        for p in wp.hash_grid_query(grid, node, support):
            s = wp.length(node - points[p]) / support
            if s < 1.0:
                w = (1.0 - s * s) * (1.0 - s * s) * (1.0 - s * s)
                weight += w
                mean += w * points[p]
        # Positive inside the water; nodes without samples are outside.
        value = radius - support
        if weight > 0.0:
            value = radius - wp.length(node - mean / weight)
        field[i, j, k] = value

    return implicit_field


def extract_surface(points, sample_volume_m3, *, spacing=0.0015, device="cuda:0"):
    import warp as wp

    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Fluid surface requires finite nonempty measured points")
    radius = RADIUS_SCALE * float(sample_volume_m3) ** (1 / 3) / 2
    support = SUPPORT_SPACINGS * 2 * radius
    pad = int(np.ceil(support / spacing)) + 2
    origin = np.floor(points.min(0) / spacing) * spacing - pad * spacing
    dims = np.ceil((points.max(0) - origin) / spacing).astype(int) + pad + 1
    if np.prod(dims) > 12_000_000:
        # Spilled water can cover a large sparse domain. Reconstruct occupied
        # tiles with a halo, then retain each triangle in exactly one tile.
        # This preserves distant droplets without allocating all empty space.
        tile_size = 96 * spacing
        bins = np.floor(points / tile_size).astype(int)
        meshes, offset = [], 0
        for tile in np.unique(bins, axis=0):
            low = tile * tile_size
            high = low + tile_size
            halo = support + 3 * spacing
            use = np.all((points >= low - halo) & (points <= high + halo), axis=1)
            vertices, faces = extract_surface(
                points[use], sample_volume_m3, spacing=spacing, device=device
            )
            if not len(faces):
                continue
            center = vertices[faces].mean(axis=1)
            keep = np.all((center >= low) & (center < high), axis=1)
            meshes.append((vertices, faces[keep] + offset))
            offset += len(vertices)
        if not meshes:
            return np.empty((0, 3), np.float32), np.empty((0, 3), np.int32)
        return np.concatenate([v for v, _ in meshes]), np.concatenate(
            [f for _, f in meshes]
        )
    with wp.ScopedDevice(device):
        samples = wp.array(points, dtype=wp.vec3)
        cells = max(1, int(np.ceil(np.max(points.max(0) - points.min(0)) / support)))
        grid = wp.HashGrid(*([min(128, cells)] * 3))
        grid.build(samples, support)
        field = wp.zeros(tuple(int(d) for d in dims), dtype=float)
        wp.launch(
            _field_kernel(),
            dim=tuple(int(d) for d in dims),
            inputs=[
                grid.id,
                samples,
                wp.vec3(*origin.astype(np.float32)),
                spacing,
                support,
                radius,
                field,
            ],
        )
        mc = wp.MarchingCubes(*map(int, dims))
        mc.surface(field, 0.0)
        vertices = mc.verts.numpy() * spacing + origin
        faces = mc.indices.numpy().reshape(-1, 3)
    if len(faces):
        import trimesh

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        # Smooth grid-sized scallops in the display without moving fluid state.
        trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=0.53, iterations=6)
        vertices = np.asarray(mesh.vertices, np.float32)
    return vertices, faces


SURFACE_CAPACITY = 120_000
"""Triangle slots a reconstructed fluid surface buffer starts with."""


def packed_surface(
    points, sample_volume_m3, *, origin, capacity=SURFACE_CAPACITY, device="cuda:0"
):
    """The measured surface as ``(vertices, triangles)``, a soup of slots.

    Vertices are relative to ``origin``, three per slot. The buffer keeps
    ``capacity`` slots, so renderers update it in place; unused slots collapse
    to a point and are never hit. A surface with more triangles gets a buffer
    half again its size, so a spreading spill re-registers it only a few times.
    """
    import warp as wp

    vertices, faces = extract_surface(points, sample_volume_m3, device=device)
    # The reconstruction's device buffers (samples, hash grid, field, marching
    # cubes) are released when extract_surface returns. Let that finish before
    # the renderers rebuild their mesh from the result: otherwise the first
    # capture of a T2 L3 kettle, taken before any physics step, intermittently
    # ended in "CUDA error 700: illegal memory access" (12 of 15 runs on one
    # node, 0 of 15 with this wait).
    wp.synchronize_device(device)
    if len(faces) > capacity:
        capacity = len(faces) * 3 // 2
    packed = np.zeros((capacity * 3, 3), dtype=np.float32)
    packed[: len(faces) * 3] = vertices[faces].reshape(-1, 3) - origin
    return packed, np.arange(capacity * 3, dtype=np.int32).reshape(-1, 3)
