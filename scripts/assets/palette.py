"""Palette texture shared by asset generators (from the former Piper materials script)."""

import numpy as np
import trimesh
from PIL import Image


def palette_mesh(mesh, rgb, metal, rough):
    """One texture material encodes per-face finish without changing vertices."""
    labels = np.column_stack(
        (rgb, np.round(np.asarray(metal) * 255), np.round(np.asarray(rough) * 255))
    ).astype(np.uint8)
    palette, inverse = np.unique(labels, axis=0, return_inverse=True)
    tile = 8
    width = len(palette) * tile
    color = np.zeros((tile, width, 3), np.uint8)
    mr = np.zeros_like(color)
    for i, p in enumerate(palette):
        color[:, i * tile : (i + 1) * tile] = p[:3]
        mr[:, i * tile : (i + 1) * tile] = [255, p[4], p[3]]
    flat = trimesh.Trimesh(
        vertices=mesh.vertices[mesh.faces].reshape(-1, 3),
        faces=np.arange(len(mesh.faces) * 3).reshape(-1, 3),
        vertex_normals=mesh.vertex_normals[mesh.faces].reshape(-1, 3),
        process=False,
    )
    uv = np.column_stack(((inverse + 0.5) / len(palette), np.full(len(inverse), 0.5)))
    flat.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.repeat(uv, 3, axis=0),
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(color),
            metallicRoughnessTexture=Image.fromarray(mr),
            roughnessFactor=1.0,
            metallicFactor=1.0,
        ),
    )
    return flat
