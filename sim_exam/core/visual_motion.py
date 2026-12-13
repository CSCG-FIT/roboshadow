"""Visual caster kinematics derived from measured carrier poses, never physics.

Rig descriptors live on assets. There are no task IDs, target trajectories or
physics writes here. Recorded motion is processed before render frame selection.
"""

import math

import numpy as np
from scipy.spatial.transform import Rotation

VERSION = "measured-displacement-casters-v1"


def rigid(pose):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("Visual motion requires a finite measured 7D body pose")
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


def pose(matrix):
    return [
        *matrix[:3, 3].tolist(),
        *Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist(),
    ]


def render_asset(asset):
    rig = asset.get("visual_rig")
    return {**asset, "visual": [rig["base_visual"]]} if rig else asset


class VisualMotion:
    """Stateful odometry for cosmetic wheel parts; repeated poses are idempotent."""

    def __init__(self, scene):
        self.rigs = {}
        self.parts = {}
        self.parents = {}
        self.state = {}
        for body in scene.bodies:
            rig = scene.assets[body["asset_id"]].get("visual_rig")
            if rig is None:
                continue
            if rig["type"] != "rolling_casters_v1":
                raise ValueError(f"Unsupported visual rig: {rig['type']}")
            for key in ("wheel_radius_m", "alignment_distance_m"):
                if not math.isfinite(rig[key]) or rig[key] <= 0:
                    raise ValueError(f"Visual rig {key} must be finite and positive")
            if not math.isfinite(rig["trail_m"]) or rig["trail_m"] < 0:
                raise ValueError("Visual caster trail must be finite and nonnegative")
            self.rigs[body["id"]] = rig
            for index, caster in enumerate(rig["casters"]):
                for part in ("fork", "wheel"):
                    label = f"{body['id']}/visual_caster_{index}/{part}"
                    self.parts[label] = {
                        "visual": [caster[f"{part}_visual"]],
                        "preserve_material": True,
                    }
                    self.parents[label] = body["id"]

    def metadata(self):
        if not self.rigs:
            return None
        return {
            "algorithm": VERSION,
            "source": "measured carrier body poses",
            "kind": "derived visual kinematics; not physical wheel-joint measurements",
            "body_ids": list(self.rigs),
            "part_count": len(self.parts),
            "physics_modified": False,
        }

    def update(self, measured):
        result = {}
        for body, rig in self.rigs.items():
            matrix = rigid(measured[body])
            body_yaw = math.atan2(matrix[1, 0], matrix[0, 0])
            for index, caster in enumerate(rig["casters"]):
                key = (body, index)
                pivot = (matrix @ np.r_[caster["pivot_m"], 1])[:3]
                previous = self.state.get(key)
                if previous is None:
                    heading, spin = body_yaw + rig["initial_heading_rad"], 0.0
                else:
                    old_pivot, heading, spin = previous
                    delta = pivot[:2] - old_pivot[:2]
                    distance = float(np.linalg.norm(delta))
                    if distance > 1e-8:
                        # Small spatial steps keep bends stable across capture rates.
                        steps = max(1, math.ceil(distance / 0.0005))
                        step = delta / steps
                        direction = math.atan2(delta[1], delta[0])
                        gain = -math.expm1(
                            -distance / steps / rig["alignment_distance_m"]
                        )
                        for _ in range(steps):
                            error = (direction - heading + math.pi) % (
                                2 * math.pi
                            ) - math.pi
                            updated = heading + error * gain
                            forward = np.array(
                                [
                                    math.cos((heading + updated) / 2),
                                    math.sin((heading + updated) / 2),
                                ]
                            )
                            spin += float(step @ forward) / rig["wheel_radius_m"]
                            heading = updated
                self.state[key] = (pivot.copy(), heading, spin)
                # Kingpins stay vertical on the planar carrier. The tire axle
                # trails the kingpin, then spins about its local horizontal Y.
                fork = np.eye(4)
                fork[:3, :3] = Rotation.from_euler("z", heading).as_matrix()
                fork[:3, 3] = pivot
                wheel = fork.copy()
                wheel[:3, 3] += fork[:3, :3] @ [
                    -rig["trail_m"],
                    0,
                    rig["wheel_radius_m"],
                ]
                wheel[:3, :3] = (
                    fork[:3, :3] @ Rotation.from_euler("y", spin).as_matrix()
                )
                prefix = f"{body}/visual_caster_{index}"
                result[prefix + "/fork"] = pose(fork)
                result[prefix + "/wheel"] = pose(wheel)
        return result


def visual_frames(scene, frames):
    """Use every original sample even when the caller renders stills or a stride."""
    motion = VisualMotion(scene)
    if not motion.rigs:
        return [{} for _ in frames], None
    return [motion.update(poses) for poses in frames], motion.metadata()
