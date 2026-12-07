"""Authored normals must survive material grouping, transforms and GLB export."""

import copy
import io

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import geometry_mesh, visual_mesh
from sim_exam.core.vulkan import shaded_glb


@pytest.mark.parametrize("groups", [1, 2])
def test_grouped_authored_normals_reach_export_without_moving_geometry(
    tmp_path, monkeypatch, groups
):
    monkeypatch.setenv("SIM_EXAM_ASSETS", str(tmp_path))
    source = trimesh.Scene()
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    normal = np.array([0.35, 0, np.sqrt(1 - 0.35**2)])
    part_rotation = Rotation.from_euler("y", 23, degrees=True)
    expected = {}
    for index in range(groups):
        name = f"surface-{index}"
        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=[[0, 1, 2]],
            vertex_normals=np.tile(normal, (3, 1)),
            process=False,
        )
        mesh.visual = trimesh.visual.texture.TextureVisuals(
            uv=[[0, 0], [1, 0], [0, 1]],
            material=trimesh.visual.material.PBRMaterial(
                name=name, baseColorFactor=[100 + index * 50, 120, 180, 255]
            ),
        )
        rotation = Rotation.from_euler("z", 31 * (index + 1), degrees=True)
        pose = np.eye(4)
        pose[:3, :3] = rotation.as_matrix()
        pose[:3, 3] = [index * 2, 0.2, index * 0.1]
        source.add_geometry(mesh, transform=pose)
        expected[name] = (
            ((vertices @ rotation.as_matrix().T + pose[:3, 3]) * 0.2)
            @ part_rotation.as_matrix().T,
            normal @ rotation.as_matrix().T @ part_rotation.as_matrix().T,
        )
    (tmp_path / "source.glb").write_bytes(source.export(file_type="glb"))
    asset = dict(
        visual=[
            dict(
                shape="mesh",
                path="source.glb",
                preserve_material=True,
                preserve_material_groups=True,
                preserve_vertex_normals=True,
                scale=[0.2] * 3,
                quaternion=part_rotation.as_quat().tolist(),
            )
        ],
        collision=[dict(shape="box", size=[1, 2, 3])],
        mass=2.5,
        inertia=[1, 2, 3],
    )
    original = copy.deepcopy(asset)
    combined = geometry_mesh(asset["visual"][0])
    assert len(combined.faces) == groups
    blob = shaded_glb(visual_mesh(asset))
    assert asset == original
    exported = trimesh.load(
        io.BytesIO(blob), file_type="glb", force="scene", process=False
    )
    assert len(exported.geometry) == groups
    for mesh in exported.geometry.values():
        positions, wanted = expected[mesh.visual.material.name]
        np.testing.assert_allclose(mesh.vertices, positions, rtol=0, atol=1e-7)
        np.testing.assert_allclose(
            mesh.vertex_normals, np.tile(wanted, (3, 1)), rtol=0, atol=1e-6
        )
        np.testing.assert_allclose(mesh.visual.uv, [[0, 0], [1, 0], [0, 1]], atol=1e-7)
