"""Actual Vulkan regression: printed glass and multiple dielectric interfaces."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from sim_exam.paths import REPO_ROOT


@pytest.mark.render
def test_transmission_texture_and_closed_glass_layers(tmp_path):
    # Renderer_offline cannot safely reinitialize its Vulkan/DLSS context twice
    # in one process. Keep this integration test independent of other renders.
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def render_transmission_layers(tmp_path):
    from sim_exam.core.vulkan import Z_TO_Y, OfflineSceneRenderer, studio_project
    from sim_exam.tasks import generate_scene

    scene = generate_scene("D1", 1, 0)
    scene.bodies = []
    scene.robots = []
    project = studio_project()
    project["renderer"].update(rtxMaxBounces=16, rtxSecondaryRayOffset=0.00002)
    scene.metadata["offline_project"] = project
    # The material's linear red channel contains a non-transmitting white
    # printed left half and clear right half. Deliberately share it with MR,
    # as in the supplied laboratory glassware atlas.
    texture = np.zeros((16, 16, 3), np.uint8)
    texture[..., 1] = 20
    texture[:, 8:, 0] = 255
    plane = trimesh.Trimesh(
        vertices=[
            [-0.18, -0.14, 0.12],
            [0.18, -0.14, 0.12],
            [0.18, 0.14, 0.12],
            [-0.18, 0.14, 0.12],
        ],
        faces=[[0, 1, 2], [0, 2, 3]],
        process=False,
    )
    plane.visual = trimesh.visual.TextureVisuals(
        uv=[[0, 0], [1, 0], [1, 1], [0, 1]],
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=[255, 255, 255, 255],
            metallicFactor=0,
            roughnessFactor=1,
            metallicRoughnessTexture=Image.fromarray(texture),
        ),
    )

    def extensions(tree):
        material = tree["materials"][0]
        material["extensions"] = {
            "KHR_materials_transmission": {
                "transmissionFactor": 1,
                "transmissionTexture": material["pbrMetallicRoughness"][
                    "metallicRoughnessTexture"
                ],
            },
            "KHR_materials_ior": {"ior": 1.47},
        }
        tree["extensionsUsed"] = list(material["extensions"])

    path = tmp_path / "print.glb"
    plane.export(path, tree_postprocessor=extensions)
    with OfflineSceneRenderer(
        scene, (), tmp_path / "render", width=320, height=240
    ) as renderer:
        instance = renderer.renderer.load_mesh_file(str(path))
        assert renderer.renderer.set_instance_transform(instance, Z_TO_Y)

        def add(mesh, material):
            # Flat face normals keep each slab's interfaces planar.
            vertices = mesh.triangles.reshape(-1, 3).astype(np.float32)
            handle = renderer.renderer.add_mesh(
                vertices,
                np.arange(len(vertices), dtype=np.uint32).reshape(-1, 3),
                normals=np.repeat(mesh.face_normals, 3, axis=0).astype(np.float32),
                material=material,
            )
            assert renderer.renderer.add_instance(handle, Z_TO_Y) >= 0

        # Eight more entry/exit surfaces must transmit to the blue backdrop.
        # A three-bounce import limit or ignoring the atlas makes this fail.
        for z in (0.025, 0.05, 0.075, 0.1):
            slab = trimesh.creation.box(extents=[0.5, 0.4, 0.003])
            slab.apply_translation([0, 0, z])
            add(
                slab,
                dict(
                    base_color=[1, 1, 1],
                    roughness=0.001,
                    ior=1.47,
                    transmission=1.0,
                    max_bounces=16,
                ),
            )
        backdrop = trimesh.creation.box(extents=[0.6, 0.5, 0.002])
        add(
            backdrop,
            dict(
                base_color=[0, 0, 0],
                emissive=[0.01, 0.02, 0.8],
                roughness=1,
                metallic=0,
            ),
        )
        rgb = renderer.capture(
            {}, eye=[0, 0, 0.7], center=[0, 0, 0], up=[0, 1, 0], fov=40, spp=128
        )[..., :3].astype(float)
        Image.fromarray(rgb.astype(np.uint8)).save(tmp_path / "transmission.png")
        printed = rgb[95:145, 65:110].mean(axis=(0, 1))
        clear = rgb[95:145, 210:255].mean(axis=(0, 1))
        assert printed[0] > clear[0] + 60, (printed, clear)
        assert clear[2] > clear[0] + 80, (printed, clear)
        assert clear[2] > 130, clear


if __name__ == "__main__":
    render_transmission_layers(Path(sys.argv[1]))
