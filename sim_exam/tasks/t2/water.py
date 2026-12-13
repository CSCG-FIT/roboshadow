"""SPH tea water in the pouring vessel, measured by vessel cavity volume.

Water shares the Newton state with the XPBD tea bag (``rigid_xpbd_sph``). The
two materials do not interact: the bag is neither buoyant nor wetted.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.fluid_volume import inside, sample_water
from sim_exam.core.physics import Mechanism
from sim_exam.core.station import TABLE_TOP_Z

# Below the saucer rim height, water outside both vessels has left the service.
SPILL_HEIGHT_M = TABLE_TOP_Z + 0.02


class TeaWater(Mechanism):
    name = "tea_water"
    solver = "rigid_xpbd_sph"

    def __init__(self, scene):
        self.scene = scene
        self.config = scene.metadata["tea_water"]
        # The pouring vessel body (the L3 kettle).
        self.vessel = self.config["vessel"]
        self.initial_ml = self.config["initial_volume_ml"]
        self.result = {
            "pot_ml": self.initial_ml,
            "cup_ml": 0.0,
            "spilled_ml": 0.0,
            "transit_ml": 0.0,
            "total_ml": self.initial_ml,
            "cup_peak_ml": 0.0,
        }
        self.spilled = None
        self.env = None
        self.fluid_particle_range = None
        # Triangle slots of the rendered surface buffer, once it exists.
        self.surface_slots = None

    def _profile(self, body):
        asset = next(b["asset_id"] for b in self.scene.bodies if b["id"] == body)
        return self.scene.assets[asset]["cavity_profile"]

    def build(self, builder, scene, body_ids):
        pot = next(b for b in scene.bodies if b["id"] == self.vessel)
        points, self.volume_m3 = sample_water(
            self._profile(self.vessel), self.initial_ml, self.config["sample_spacing_m"]
        )
        points = Rotation.from_quat(pot["quaternion"]).apply(points) + pot["position"]
        self.particle_start = builder.particle_count
        self.count = len(points)
        density = self.config["density_kg_m3"]
        builder.add_particles(
            pos=points.tolist(),
            vel=np.zeros_like(points).tolist(),
            mass=[self.volume_m3 * density] * self.count,
            radius=[self.volume_m3 ** (1 / 3) / 2] * self.count,
        )
        self.fluid_particle_range = (self.particle_start, self.count)
        self.spilled = np.zeros(self.count, dtype=bool)

    def attach(self, env):
        self.env = env
        physics = env.runtime.config.physics
        env.metadata["fluid"] = {
            "solver": "simphysica.solvers.rigid_xpbd_sph.RigidXPBDSPHSolver",
            "pressure_model": physics.sph_method,
            "fluid_dt_s": physics.sph_dt,
            "material": (
                "incompressible Newtonian water (IISPH implicit pressure)"
                if physics.sph_method == "iisph"
                else "weakly compressible Newtonian water"
            ),
            "density_kg_m3": self.config["density_kg_m3"],
            "dynamic_viscosity_pa_s": env.runtime.config.physics.sph_viscosity,
            "sample_count": self.count,
            "sample_volume_m3": self.volume_m3,
            "coupling": "Newton particle/shape contacts; two-way force/torque on rigid bodies",
            "deformable_interaction": "none: water and the XPBD tea bag do not exchange forces",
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
        bodies = env.runtime.get_body_state()
        masks, local = {}, {}
        for name in [self.vessel, "cup"]:
            index = env.body_ids[name]
            local[name] = (
                Rotation.from_quat(bodies.orientation[0, index])
                .inv()
                .apply(points - bodies.position[0, index])
            )
            masks[name] = inside(local[name], self._profile(name))
        masks["cup"] &= ~masks[self.vessel]
        escaped = ~masks[self.vessel] & ~masks["cup"]
        self.spilled |= escaped & (points[:, 2] < SPILL_HEIGHT_M)
        sample_ml = self.volume_m3 * 1e6
        cup = float(masks["cup"].sum() * sample_ml)
        self.result.update(
            pot_ml=float(masks[self.vessel].sum() * sample_ml),
            cup_ml=cup,
            spilled_ml=float(self.spilled.sum() * sample_ml),
            transit_ml=float((escaped & ~self.spilled).sum() * sample_ml),
            cup_peak_ml=max(self.result["cup_peak_ml"], cup),
            cup_surface_height_m=(
                float(np.percentile(local["cup"][masks["cup"], 2], 95))
                if masks["cup"].any()
                else None
            ),
            maximum_speed_m_s=float(np.linalg.norm(velocity, axis=1).max(initial=0)),
            finite=bool(np.isfinite(points).all() and np.isfinite(velocity).all()),
            fluid_diagnostics=env.runtime.get_fluid_diagnostics(),
        )

    def snapshot(self):
        return dict(self.result)

    def _surface(self):
        from sim_exam.core.fluid_surface import SURFACE_CAPACITY, packed_surface

        anchor = next(b for b in self.scene.bodies if b["id"] == "table")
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
        vessel = next(
            body for body in self.scene.bodies if body["id"] == self.config["vessel"]
        )
        return [
            {
                "name": "tea_water_surface",
                "rebuild_bvh": True,
                "body": "table",
                "vertices": vertices,
                "triangles": triangles,
                "color": [245, 252, 255, 255],
                "material": self.scene.assets[vessel["asset_id"]]["dynamic_material"],
            }
        ]

    def before_capture(self, env, renderer):
        renderer.set_mesh_vertices("tea_water_surface", *self._surface())
