"""Pressure-based water coupled to Newton, and measured volume accounting."""

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.physics import Mechanism
from sim_exam.tasks.d1.glassware import inside, sample_water


class Water(Mechanism):
    name = "water"
    solver = "rigid_sph"

    def __init__(self, scene):
        self.scene = scene
        self.initial_ml = scene.metadata["water"]["initial_volume_ml"]
        self.result = {
            "source_ml": self.initial_ml,
            "receiver_ml": 0.0,
            "spilled_ml": 0.0,
            "transit_ml": 0.0,
            "total_ml": self.initial_ml,
            "receiver_peak_ml": 0.0,
            "first_target_time_s": None,
        }
        self.spilled = None
        self.env = None
        # Triangle slots of the rendered surface buffer, once it exists.
        self.surface_slots = None

    def build(self, builder, scene, body_ids):
        source = next(b for b in scene.bodies if b["id"] == "source")
        profile = scene.assets[source["asset_id"]]["cavity_profile"]
        points, self.volume_m3 = sample_water(
            profile, self.initial_ml, scene.metadata["water"]["sample_spacing_m"]
        )
        points = (
            Rotation.from_quat(source["quaternion"]).apply(points) + source["position"]
        )
        self.particle_start = builder.particle_count
        self.count = len(points)
        density = scene.metadata["water"]["density_kg_m3"]
        builder.add_particles(
            pos=points.tolist(),
            vel=np.zeros_like(points).tolist(),
            mass=[self.volume_m3 * density] * self.count,
            radius=[self.volume_m3 ** (1 / 3) / 2] * self.count,
        )
        self.spilled = np.zeros(self.count, dtype=bool)

    def attach(self, env):
        self.env = env
        env.metadata["fluid"] = {
            "solver": "simphysica.solvers.rigid_sph.RigidSPHSolver",
            "material": "Newtonian water with DFSPH density/divergence projection",
            "density_kg_m3": self.scene.metadata["water"]["density_kg_m3"],
            "dynamic_viscosity_pa_s": self.scene.metadata["water"][
                "dynamic_viscosity_pa_s"
            ],
            "sample_count": self.count,
            "sample_volume_m3": self.volume_m3,
            "coupling": "Newton mesh contacts, two-way force/torque feedback",
            "surface_tension": "not modelled; pressure and viscosity are simulated",
        }

    def measured_particles(self):
        return self.env.runtime.get_particle_state(
            particle_ids=np.arange(
                self.particle_start, self.particle_start + self.count
            )
        )

    def after_step(self, env, time):
        particles = self.measured_particles()
        points = particles.position.reshape(-1, 3)
        velocity = particles.velocity.reshape(-1, 3)
        body_state = env.runtime.get_body_state()
        masks, local_points = {}, {}
        for name in ["source", "receiver"]:
            index = env.body_ids[name]
            local = (
                Rotation.from_quat(body_state.orientation[0, index])
                .inv()
                .apply(points - body_state.position[0, index])
            )
            asset_id = next(b["asset_id"] for b in self.scene.bodies if b["id"] == name)
            profile = self.scene.assets[asset_id]["cavity_profile"]
            masks[name] = inside(local, profile)
            local_points[name] = local
        masks["receiver"] &= ~masks["source"]
        from sim_exam.core.station import TABLE_TOP_Z

        escaped = ~masks["source"] & ~masks["receiver"]
        # Include the 2 mm return pads and the ~1 mm fluid contact radius.
        self.spilled |= escaped & (points[:, 2] < TABLE_TOP_Z + 0.006)
        sample_ml = self.volume_m3 * 1e6
        received = float(masks["receiver"].sum() * sample_ml)
        target = self.scene.goal["target_volume_ml"]
        if self.result["first_target_time_s"] is None and received >= target:
            self.result["first_target_time_s"] = float(time)
        peak = max(self.result["receiver_peak_ml"], received)
        self.result.update(
            source_ml=float(masks["source"].sum() * sample_ml),
            receiver_ml=received,
            spilled_ml=float(self.spilled.sum() * sample_ml),
            transit_ml=float((escaped & ~self.spilled).sum() * sample_ml),
            receiver_peak_ml=peak,
            receiver_surface_height_m=(
                float(np.percentile(local_points["receiver"][masks["receiver"], 2], 95))
                if masks["receiver"].any()
                else None
            ),
            kinetic_energy_j=float(
                0.5
                * self.volume_m3
                * self.scene.metadata["water"]["density_kg_m3"]
                * np.sum(velocity**2)
            ),
            maximum_speed_m_s=float(np.linalg.norm(velocity, axis=1).max(initial=0)),
            finite=bool(np.isfinite(points).all() and np.isfinite(velocity).all()),
        )
        self.result["fluid_diagnostics"] = env.runtime.get_fluid_diagnostics()

    def snapshot(self):
        return dict(self.result)

    def _surface(self):
        from sim_exam.core.fluid_surface import SURFACE_CAPACITY, packed_surface

        anchor = next(b for b in self.scene.bodies if b["id"] == "water_initial")
        vertices, triangles = packed_surface(
            self.measured_particles().position,
            self.volume_m3,
            origin=np.asarray(anchor["position"]),
            capacity=self.surface_slots or SURFACE_CAPACITY,
            device=self.env.runtime.device,
        )
        # The buffer only grows, so the renderers register it again rarely.
        self.surface_slots = len(triangles)
        return vertices, triangles

    def visual_meshes(self, env):
        vertices, triangles = self._surface()
        anchor = next(b for b in self.scene.bodies if b["id"] == "water_initial")
        return [
            {
                "name": "water_surface",
                "rebuild_bvh": True,
                "body": "water_initial",
                "vertices": vertices,
                "triangles": triangles,
                "color": [245, 252, 255, 255],
                "material": self.scene.assets[anchor["asset_id"]]["dynamic_material"],
            }
        ]

    def before_capture(self, env, renderer):
        renderer.set_mesh_vertices("water_surface", *self._surface())
