"""Contact-coupled XPBD ribbon, flexible from the IGES head's rear face.

Three transverse lanes carry material orientation, contact width and torsion.
Both terminations are elastically attached to rigid heads; the preconnected end
is a table fixture. Every exposed section evolves in the solver.
"""

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from sim_exam.core.physics import Mechanism
from sim_exam.tasks.t3.cable_geometry import (
    LANE_COUNT,
    jacket_texture,
    ribbon_uvs,
    root_section,
    snapshot_surface,
)

MASS_PER_M = 0.025
STRETCH_KE, STRETCH_KD = 80.0, 0.003
WIDTH_KE, WIDTH_KD = 60.0, 0.003
SHEAR_KE, SHEAR_KD = 10.0, 0.001
BEND_KE, BEND_KD = 0.6, 0.0006
ANCHOR_KE, ANCHOR_KD, ANCHOR_LIMIT = 100.0, 0.008, 1.0


@wp.kernel
def cable_anchor_force(
    p: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    pf: wp.array(dtype=wp.vec3),
    q: wp.array(dtype=wp.transform),
    qd: wp.array(dtype=wp.spatial_vector),
    bf: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    starts: wp.array(dtype=int),
    plugs: wp.array(dtype=int),
    anchor_local: wp.array(dtype=wp.vec3),
    ke: float,
    kd: float,
    limit: float,
):
    index = wp.tid()
    endpoint = index // wp.static(LANE_COUNT)
    lane = index % wp.static(LANE_COUNT)
    node = starts[endpoint] + lane
    plug = plugs[endpoint]
    anchor = wp.transform_point(q[plug], anchor_local[index])
    arm = anchor - wp.transform_point(q[plug], body_com[plug])
    anchor_velocity = wp.spatial_top(qd[plug]) + wp.cross(
        wp.spatial_bottom(qd[plug]), arm
    )
    force = ke * (anchor - p[node]) + kd * (anchor_velocity - v[node])
    norm = wp.length(force)
    if norm > limit:
        force *= limit / norm
    wp.atomic_add(pf, node, force)
    wp.atomic_add(bf, plug, wp.spatial_vector(-force, wp.cross(arm, -force)))


class SoftCable(Mechanism):
    name = "soft_cable"
    solver = "mujoco_xpbd"

    def __init__(self, scene):
        self.scene = scene
        self.spec = scene.metadata["soft_cable"]
        self.latest = {}

    def build(self, builder, scene, body_ids):
        self.plug = body_ids["plug"]
        self.end_plug = body_ids[self.spec["end_body"]]
        self.radius = self.spec["thickness_m"] / 2
        self.rest = np.asarray(self.spec["rest_sections"], np.float32)
        self.section_count = self.spec["section_count"]
        if self.rest.shape != (self.section_count, LANE_COUNT, 3):
            raise ValueError("Invalid flat cable rest sections")
        self.start = len(builder.particle_q)
        mass = (
            MASS_PER_M
            * self.spec["flexible_length_m"]
            / self.rest.shape[0]
            / LANE_COUNT
        )
        for point in self.rest.reshape(-1, 3):
            builder.add_particle(
                wp.vec3(*map(float, point)), wp.vec3(), mass=mass, radius=self.radius
            )
        self.end = len(builder.particle_q)

        def spring(i, j, stiffness, damping):
            builder.add_spring(
                self.start + i, self.start + j, ke=stiffness, kd=damping, control=0.0
            )

        for section in range(self.section_count):
            for lane in range(LANE_COUNT):
                i = section * LANE_COUNT + lane
                # All transverse pairs keep each cross section flat and resist
                # its collapse; longitudinal/diagonal springs allow bending.
                for other in range(lane + 1, LANE_COUNT):
                    spring(i, section * LANE_COUNT + other, WIDTH_KE, WIDTH_KD)
                if section + 1 < self.section_count:
                    spring(i, i + LANE_COUNT, STRETCH_KE, STRETCH_KD)
                    if lane + 1 < LANE_COUNT:
                        spring(i, i + LANE_COUNT + 1, SHEAR_KE, SHEAR_KD)
                        spring(i + 1, i + LANE_COUNT, SHEAR_KE, SHEAR_KD)
                if section + 2 < self.section_count:
                    spring(i, i + 2 * LANE_COUNT, BEND_KE, BEND_KD)

    def attach(self, env):
        if env.solver not in {"xpbd", "mujoco_xpbd", "mujoco_xpbd_sph"}:
            raise ValueError("The flat cable requires an XPBD deformable solver")
        self.mass_kg = float(
            env.model.particle_mass.numpy()[self.start : self.end].sum()
        )
        # The first contact spheres sit just outside the rigid rear face, so
        # their attachment does not fight the solid head's collision proxy.
        self.anchors = root_section(self.spec, stand_off=self.radius + 0.00025)
        self.anchor_local = wp.array(
            np.concatenate((self.anchors, self.anchors[::-1])),
            dtype=wp.vec3,
            device=env.model.device,
        )
        self.anchor_starts = wp.array(
            [self.start, self.end - LANE_COUNT], dtype=int, device=env.model.device
        )
        self.anchor_bodies = wp.array(
            [self.plug, self.end_plug], dtype=int, device=env.model.device
        )
        env.model.soft_contact_ke = 10000.0
        env.model.soft_contact_kd = 10.0
        env.model.soft_contact_mu = 0.6
        self.rest_length = float(
            np.linalg.norm(np.diff(self.rest.mean(axis=1), axis=0), axis=1).sum()
            + self.radius
            + 0.00025
            + self.radius
            + 0.00025
        )
        self.scene.metadata["soft_cable"].update(
            mass_kg=self.mass_kg,
            collision_radius_m=self.radius,
            model="three-lane XPBD spring ribbon between two elastic terminations, with two-way rigid contact",
            anchor_stiffness_per_lane_n_m=ANCHOR_KE,
            rest_length_m=self.rest_length,
        )
        self.after_step(env, 0.0)

    def before_substep(self, env, time):
        s = env.runtime.state
        # The two terminations read the same state and can run together.
        wp.launch(
            cable_anchor_force,
            2 * LANE_COUNT,
            inputs=[
                s.particle_q,
                s.particle_qd,
                s.particle_f,
                s.body_q,
                s.body_qd,
                s.body_f,
                env.model.body_com,
                self.anchor_starts,
                self.anchor_bodies,
                self.anchor_local,
                ANCHOR_KE,
                ANCHOR_KD,
                ANCHOR_LIMIT,
            ],
            device=env.model.device,
        )

    def after_step(self, env, time):
        points = (
            env.runtime.get_particle_state()
            .position[0][self.start : self.end]
            .reshape(self.section_count, LANE_COUNT, 3)
        )
        body = env.runtime.get_body_state([self.plug, self.end_plug])
        rotation = Rotation.from_quat(body.orientation[0, 0])
        position = body.position[0, 0]
        root = rotation.apply(root_section(self.spec)) + position
        anchors = rotation.apply(self.anchors) + position
        tail_rotation = Rotation.from_quat(body.orientation[0, 1])
        tail_position = body.position[0, 1]
        tip = tail_rotation.apply(root_section(self.spec)[::-1]) + tail_position
        tail_anchors = tail_rotation.apply(self.anchors[::-1]) + tail_position
        center = points.mean(axis=1)
        self.latest = {
            "schema": "f2.flat-cable.v4",
            "cross_section": "stadium",
            "section_positions": points.tolist(),
            "root_positions": root.tolist(),
            "tip_positions": tip.tolist(),
            "node_positions": center.tolist(),
            "node_count": len(center),
            "particle_count": len(points) * LANE_COUNT,
            "mass_kg": self.mass_kg,
            "width_m": self.spec["width_m"],
            "thickness_m": self.spec["thickness_m"],
            "color_srgb": self.spec["color_srgb"],
            "material_directory": self.spec["material_directory"],
            "material_length_m": self.spec["flexible_length_m"],
            "anchor_gap_m": float(np.linalg.norm(anchors - points[0], axis=1).max()),
            "end_anchor_gap_m": float(
                np.linalg.norm(tail_anchors - points[-1], axis=1).max()
            ),
            "length_m": float(
                np.linalg.norm(
                    np.diff(
                        np.vstack([root.mean(axis=0), center, tip.mean(axis=0)]), axis=0
                    ),
                    axis=1,
                ).sum()
            ),
            "rest_length_m": self.rest_length,
            "lowest_node_z_m": float(points[:, :, 2].min()),
            "finite": bool(np.isfinite(points).all()),
        }

    def snapshot(self):
        return self.latest

    def _mesh(self, env):
        vertices, triangles, _ = snapshot_surface(self.latest)
        body = env.runtime.get_body_state([self.plug])
        vertices = (
            Rotation.from_quat(body.orientation[0, 0])
            .inv()
            .apply(vertices - body.position[0, 0])
        )
        return vertices.astype(np.float32), triangles

    def visual_meshes(self, env):
        vertices, triangles = self._mesh(env)
        return [
            dict(
                name="f2_soft_cable",
                body="plug",
                vertices=vertices,
                triangles=triangles,
                color=[*self.spec["color_srgb"], 255],
                texture=jacket_texture(self.spec),
                texture_uv=ribbon_uvs(
                    self.section_count + 2, self.spec["flexible_length_m"], self.spec
                ),
            )
        ]

    def before_capture(self, env, renderer):
        vertices, _ = self._mesh(env)
        renderer.set_mesh_vertices("f2_soft_cable", vertices)
