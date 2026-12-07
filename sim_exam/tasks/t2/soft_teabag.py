"""Task-owned FEM bag and flexible particle string coupled to a free hard tag.

Only elastic forces and native constraints act on the bag, string and tag. The
robot must grasp the tag through finger contact; there are no hand welds or
prescribed payload poses. Particle positions are exposed as measured evidence.
"""

from copy import deepcopy

import numpy as np
import warp as wp

from sim_exam.core.physics import Mechanism


@wp.kernel
def tag_string_force(
    p: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    pf: wp.array(dtype=wp.vec3),
    q: wp.array(dtype=wp.transform),
    qd: wp.array(dtype=wp.spatial_vector),
    bf: wp.array(dtype=wp.spatial_vector),
    node: int,
    tag: int,
    stiffness: float,
    damping: float,
    limit: float,
):
    anchor = wp.transform_point(q[tag], wp.vec3(0.0, 0.0, -0.009))
    arm = anchor - wp.transform_get_translation(q[tag])
    anchor_velocity = wp.spatial_top(qd[tag]) + wp.cross(
        wp.spatial_bottom(qd[tag]), arm
    )
    force = stiffness * (anchor - p[node]) + damping * (anchor_velocity - v[node])
    norm = wp.length(force)
    if norm > limit:
        force *= limit / norm
    wp.atomic_add(pf, node, force)
    wp.atomic_add(bf, tag, wp.spatial_vector(-force, wp.cross(arm, -force)))


class SoftTeabag(Mechanism):
    name = "soft_teabag"
    solver = None

    def __init__(self, scene):
        self.scene = scene
        self.initial = deepcopy(
            next(m for m in scene.mechanisms if m["id"] == self.name)
        )
        self.latest = {}

    def build(self, builder, scene, body_ids):
        spec = self.initial
        initial = np.array(spec["bag_origin_m"])
        self.tag = body_ids["teabag"]
        self.bag_start = len(builder.particle_q)
        young, poisson = spec["youngs_modulus_pa"], spec["poisson_ratio"]
        cells, cell = spec["grid_cells"], spec["cell_m"]
        builder.add_soft_grid(
            pos=wp.vec3(initial),
            rot=wp.quat_identity(),
            vel=wp.vec3(),
            dim_x=cells[0],
            dim_y=cells[1],
            dim_z=cells[2],
            cell_x=cell,
            cell_y=cell,
            cell_z=cell,
            density=spec["density_kg_m3"],
            k_mu=young / (2 * (1 + poisson)),
            k_lambda=young * poisson / ((1 + poisson) * (1 - 2 * poisson)),
            k_damp=0.01,
            particle_radius=0.001,
            label="tea_bag_fem",
        )
        self.bag_end = len(builder.particle_q)
        self.rest = np.array(
            builder.particle_q[self.bag_start : self.bag_end], dtype=np.float32
        )
        rope_start = initial + [0.012, 0.004, 0.034]
        self.rope_start = len(builder.particle_q)
        authored_rope = np.asarray(
            self.initial["rope_rest_positions"],
            dtype=np.float32,
        )
        nodes = spec["rope_nodes"]
        if authored_rope.shape != (nodes, 3) or not np.isfinite(authored_rope).all():
            raise ValueError(
                f"Tea-string rest positions must be {nodes} finite 3D nodes"
            )
        for point in authored_rope:
            builder.add_particle(
                wp.vec3(point),
                wp.vec3(),
                mass=spec["rope_node_mass_kg"],
                radius=spec["rope_radius_m"],
            )
        self.rope_end = len(builder.particle_q)
        self.rope_rest = np.array(
            builder.particle_q[self.rope_start : self.rope_end], dtype=np.float32
        )
        for i in range(self.rope_start, self.rope_end - 1):
            builder.add_spring(
                i, i + 1, ke=spec["rope_stretch_stiffness_n_m"], kd=0.015, control=0.0
            )
        # Weak second-neighbour bending elasticity, not rigid rods or a welded chain.
        for i in range(self.rope_start, self.rope_end - 2):
            builder.add_spring(
                i, i + 2, ke=spec["rope_bending_stiffness_n_m"], kd=0.0003, control=0.0
            )
        distances = np.linalg.norm(self.rest - (rope_start - [0, 0, 0.002]), axis=1)
        for local in np.argsort(distances)[:3]:
            builder.add_spring(
                self.bag_start + int(local),
                self.rope_start,
                ke=150.0,
                kd=0.01,
                control=0.0,
            )

    def attach(self, env):
        if env.solver not in {"xpbd", "mujoco_xpbd", "mujoco_xpbd_sph"}:
            raise ValueError(
                "The soft tea bag requires an XPBD deformable solver; rigid-only solvers are invalid"
            )
        masses = env.model.particle_mass.numpy()
        physics = env.runtime.config.physics
        self.scene.metadata["soft_teabag"]["runtime_physics"] = {
            "dt_s": physics.dt,
            "solver": physics.solver,
            "iterations": physics.iterations,
            "mujoco_solver": physics.mujoco_solver,
            "mujoco_native_contacts": physics.mujoco_native_contacts,
            "mujoco_impratio": physics.mujoco_impratio,
        }
        self.bag_mass_kg = float(masses[self.bag_start : self.bag_end].sum())
        self.rope_mass_kg = float(masses[self.rope_start : self.rope_end].sum())
        self.triangles = env.model.tri_indices.numpy().tolist()
        self.tetrahedra = env.model.tet_indices.numpy().tolist()
        env.model.soft_contact_ke = 10000.0
        env.model.soft_contact_kd = 10.0
        env.model.soft_contact_mu = 0.6
        self.after_step(env, 0.0)

    def before_substep(self, env, time):
        s = env.runtime.state
        wp.launch(
            tag_string_force,
            1,
            inputs=[
                s.particle_q,
                s.particle_qd,
                s.particle_f,
                s.body_q,
                s.body_qd,
                s.body_f,
                self.rope_end - 1,
                self.tag,
                float(self.initial["tag_attachment_stiffness_n_m"]),
                float(self.initial["tag_attachment_damping"]),
                float(self.initial["tag_attachment_force_limit_n"]),
            ],
            device=env.model.device,
        )

    def after_step(self, env, time):
        points = env.runtime.get_particle_state().position[0]
        bag = points[self.bag_start : self.bag_end]
        rope = points[self.rope_start : self.rope_end]
        tag = env.runtime.get_body_state()
        tag_pos = tag.position[0, self.tag]
        from scipy.spatial.transform import Rotation

        anchor = tag_pos + Rotation.from_quat(tag.orientation[0, self.tag]).apply(
            [0, 0, -0.009]
        )
        self.latest = {
            "bag_positions": bag.tolist(),
            "rope_positions": rope.tolist(),
            "bag_particle_count": len(bag),
            "bag_mass_kg": self.bag_mass_kg,
            "rope_mass_kg": self.rope_mass_kg,
            "rope_particle_count": len(rope),
            "tag_anchor_error_m": float(np.linalg.norm(anchor - rope[-1])),
            "rope_length_m": float(np.linalg.norm(np.diff(rope, axis=0), axis=1).sum()),
            "rest_rope_length_m": float(
                np.linalg.norm(np.diff(self.rope_rest, axis=0), axis=1).sum()
            ),
            "finite": bool(np.isfinite(bag).all() and np.isfinite(rope).all()),
            "soft_contact_candidates": int(
                env.runtime.contacts.soft_contact_count.numpy()[0]
            ),
        }
        if time == 0:
            self.scene.metadata["soft_teabag"].update(
                rest_positions=self.rest.tolist(),
                rope_rest_positions=self.rope_rest.tolist(),
                surface_triangles=self.triangles,
                tetrahedra=self.tetrahedra,
            )

    def snapshot(self):
        return self.latest

    def _embedded(self):
        if not hasattr(self, "_embedding"):
            from . import teabag_visual

            origin = self.initial["bag_origin_m"]
            bag, self.bag_triangles, _ = teabag_visual.bag_surface()
            staple, self.staple_triangles = teabag_visual.staple_surface()
            self._embedding = [
                teabag_visual.embedding(points, self.rest, origin)
                for points in (bag, staple)
            ]
        return self._embedding

    def _visual_geometry(self, env):
        """Measured bag detail, staple and string in the tag's local frame."""
        from scipy.spatial.transform import Rotation

        from . import teabag_visual
        from .geometry import rope_surface

        points = env.runtime.get_particle_state().position[0]
        parent = env.runtime.get_body_state([self.tag])
        inverse = Rotation.from_quat(parent.orientation[0, 0]).inv()
        origin = parent.position[0, 0]
        nodes = points[self.bag_start : self.bag_end]
        bag, staple = (
            inverse.apply(teabag_visual.deform(nodes, e) - origin).astype(np.float32)
            for e in self._embedded()
        )
        rope = inverse.apply(points[self.rope_start : self.rope_end] - origin)
        vertices, triangles, _ = rope_surface(rope)
        return bag, staple, vertices.astype(np.float32), triangles

    def visual_meshes(self, env):
        bag, staple, rope, rope_triangles = self._visual_geometry(env)
        return [
            dict(
                name="f1_soft_bag",
                body="teabag",
                vertices=bag,
                triangles=self.bag_triangles,
                color=[214, 204, 170, 255],
            ),
            dict(
                name="f1_bag_staple",
                body="teabag",
                vertices=staple,
                triangles=self.staple_triangles,
                color=[168, 172, 178, 255],
            ),
            dict(
                name="f1_soft_string",
                body="teabag",
                vertices=rope,
                triangles=rope_triangles,
                color=[236, 230, 214, 255],
            ),
        ]

    def before_capture(self, env, renderer):
        bag, staple, rope, _ = self._visual_geometry(env)
        renderer.set_mesh_vertices("f1_soft_bag", bag)
        renderer.set_mesh_vertices("f1_bag_staple", staple)
        renderer.set_mesh_vertices("f1_soft_string", rope)
