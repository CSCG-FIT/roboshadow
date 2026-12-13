"""Measured deformable surfaces shared by the two offline episode renderers."""

import copy

import numpy as np

from sim_exam.core.vulkan import Z_TO_Y
from sim_exam.paths import asset_root


def soft_string_tubes(feedback):
    cable = (feedback or {}).get("soft_cable", {})
    if cable.get("schema") != "f2.flat-cable.v4":
        return {}
    from sim_exam.tasks.t3.cable_geometry import snapshot_surface

    vertices, triangles, normals = snapshot_surface(cable)
    srgb = np.asarray(cable["color_srgb"], float) / 255
    color = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return {"soft_cable": (vertices, triangles, normals, color.tolist(), 0.5)}


def measured_scene(scene, feedback):
    """Remove only rest-shape previews with a supported measured replacement."""
    replacements = soft_string_tubes(feedback)
    for mechanism in scene.mechanisms:
        if mechanism.get("kind") == "xpbd_flat_ribbon":
            data = (feedback or {}).get(mechanism["id"], {})
            if data.get("schema") != "f2.flat-cable.v4":
                raise ValueError(
                    "Flat cable review requires measured surface sections from both terminations"
                )
    preview_ids = {
        mechanism["preview_body"]
        for mechanism in scene.mechanisms
        if mechanism.get("preview_body") and mechanism["id"] in replacements
    }
    result = copy.deepcopy(scene)
    result.bodies = [body for body in result.bodies if body["id"] not in preview_ids]
    if any("initial_state_only" in body.get("tags", []) for body in result.bodies):
        raise ValueError(
            "Deformable review requires measured surface data; cannot render a frozen initial shape"
        )
    return result


class MeasuredSoftMeshes:
    def __init__(self, renderer, feedback):
        self.renderer = renderer
        self.handles = {}
        self.instances = {}
        for name, (vertices, triangles, normals, color, roughness) in soft_string_tubes(
            feedback
        ).items():
            state = feedback[name]
            if state.get("material_directory"):
                from sim_exam.tasks.t3.cable_geometry import ribbon_uvs

                directory = asset_root() / state["material_directory"]
                uv = ribbon_uvs(
                    len(state["section_positions"]) + 2,
                    state["material_length_m"],
                    state,
                )
                handle = renderer.add_mesh(
                    vertices,
                    triangles,
                    normals=normals,
                    texcoords0=uv,
                    material={
                        "base_color": [1, 1, 1],
                        "roughness": 1.0,
                        "metallic": 0.0,
                        "base_color_texture": str(directory / "basecolor.png"),
                        "normal_texture": str(directory / "normal.png"),
                        "metallic_roughness_texture": str(
                            directory / "metallic-roughness.png"
                        ),
                    },
                    dynamic=True,
                )
            else:
                handle = renderer.add_mesh(
                    vertices,
                    triangles,
                    normals=normals,
                    base_color=color,
                    roughness=roughness,
                    dynamic=True,
                )
            if handle < 0:
                raise RuntimeError(f"Soft surface upload failed: {name}")
            self.instances[name] = renderer.add_instance(
                handle, np.array(Z_TO_Y, np.float32)
            )
            self.handles[name] = handle

    def update(self, feedback):
        meshes = soft_string_tubes(feedback)
        if meshes.keys() != self.handles.keys():
            raise ValueError(
                "Measured soft surface missing or changed within the trajectory"
            )
        for name, handle in self.handles.items():
            vertices, _, normals, _, _ = meshes[name]
            self.renderer.update_mesh_vertices(handle, vertices, normals)
            # Refresh the instance bounds after deformation, even when its
            # world transform is unchanged (e.g. a clamped-head gravity probe).
            self.renderer.set_instance_transform(
                self.instances[name], np.array(Z_TO_Y, np.float32)
            )
