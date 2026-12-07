"""Continuous metre/second carrier references, independent of the simulator.

Each level's shape, extents and speed come from task.yaml (levels.N.layout).
"""

import numpy as np

from sim_exam.tasks import config
from sim_exam.tasks.common.randomization import stream

# The cart's drive law (mechanism.py): a bounded planar PD force towards the
# route point.
STIFFNESS_N_M = 80.0
DAMPING_N_S_M = 8.0
FORCE_LIMIT_N = 5.0

CONFIG = config.load(__file__)


class CarrierPath:
    def __init__(self, level, seed, phase=0.0, parameters=None):
        self.level = level
        layout = config.level_layout(CONFIG, level)
        if parameters is None:
            rng = stream(seed, "D2", level, "motion")
            parameters = {
                "kind": layout["trajectory"],
                "path": layout["path"],
                "speed": layout["speed_mps"],
                "phase": phase,
                "offset": rng.uniform(
                    -layout["center_jitter_m"], layout["center_jitter_m"], 2
                ).tolist()
                if level < 3
                else [0.0, 0.0],
                "yaw": float(
                    np.deg2rad(
                        rng.uniform(
                            -layout["line_yaw_jitter_deg"],
                            layout["line_yaw_jitter_deg"],
                        )
                    )
                )
                if level < 3
                else 0.0,
                "direction": int(rng.choice([-1, 1])) if level < 3 else 1,
            }
        self.parameters = dict(parameters)
        self.direction = parameters["direction"]
        self.translation = np.asarray(parameters["offset"])
        c, s = np.cos(parameters["yaw"]), np.sin(parameters["yaw"])
        self.rotation = np.array([[c, -s], [s, c]])
        phase = parameters["phase"]
        self.phase = phase
        self.kind = parameters["kind"]
        self.path = parameters["path"]
        self.speed = parameters["speed"]
        if self.kind == "figure_eight":
            amplitude = self.path["amplitude_m"]
            self.angles = np.linspace(0, 2 * np.pi, 16385)
            points = np.column_stack(
                [amplitude * np.sin(self.angles), amplitude * np.sin(2 * self.angles)]
            )
            self.lengths = np.r_[
                0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))
            ]
            self.offset = np.interp(phase % (2 * np.pi), self.angles, self.lengths)
        elif self.kind == "random_polyline":
            path = self.path
            corners = path["corners"]
            if "points" in parameters:
                self.points = np.asarray(parameters["points"])
                self.pauses = np.asarray(parameters["pauses"])
            else:
                rng = stream(seed, "D2", level, "corners")
                self.points = rng.uniform(
                    [path["x_m"][0], path["y_m"][0]],
                    [path["x_m"][1], path["y_m"][1]],
                    (corners, 2),
                )
                # Explicit reversals repeat the corner two entries before.
                for i in range(path["reversal_first"], corners, path["reversal_every"]):
                    self.points[i] = self.points[i - 2]
                self.pauses = np.where(
                    rng.random(corners) < path["stop_probability"],
                    rng.uniform(*path["stop_s"], corners),
                    0.0,
                )
                self.pauses[path["fixed_stop"]["corner"]] = path["fixed_stop"][
                    "duration_s"
                ]
            self.ends = np.roll(self.points, -1, axis=0)
            self.travel_times = (
                np.linalg.norm(self.ends - self.points, axis=1) / self.speed
            )
            self.parameters.update(
                points=self.points.tolist(), pauses=self.pauses.tolist()
            )
            self.boundaries = np.r_[0, np.cumsum(self.travel_times + self.pauses)]
        low, high = np.asarray(layout["path_bounds_xy_m"]).T
        bounds = self.envelope()
        if np.any(bounds[0] < low) or np.any(bounds[1] > high):
            raise ValueError(
                "D2 reference path leaves its configured reachable envelope"
            )

    def envelope(self):
        """Exact polyline/line bounds and a conservative figure-eight enclosure."""
        if self.kind == "random_polyline":
            points = self.points
        else:
            center = np.array([self.path["x_m"], 0.0])
            if self.kind == "line":
                half = self.path["half_length_m"]
                local = np.array([[0.0, -half], [0.0, half]])
            else:
                extent = self.path["amplitude_m"]
                local = np.array(
                    [[x, y] for x in (-extent, extent) for y in (-extent, extent)]
                )
            points = center + local @ self.rotation.T + self.translation
        return np.array([points.min(axis=0), points.max(axis=0)])

    def position(self, time):
        point = self._position(time * self.direction)
        center = (
            np.array([self.path.get("x_m", 0.3), 0.0])
            if self.kind != "random_polyline"
            else np.zeros(2)
        )
        return center + self.rotation @ (point - center) + self.translation

    def _position(self, time):
        if self.kind == "line":
            half = self.path["half_length_m"]
            return np.array(
                [
                    self.path["x_m"],
                    half
                    - abs(
                        (time * self.speed + self.phase / (2 * np.pi) * 4 * half + half)
                        % (4 * half)
                        - 2 * half
                    ),
                ]
            )
        if self.kind == "figure_eight":
            amplitude = self.path["amplitude_m"]
            distance = (self.offset + time * self.speed) % self.lengths[-1]
            angle = np.interp(distance, self.lengths, self.angles)
            return np.array(
                [
                    self.path["x_m"] + amplitude * np.sin(angle),
                    amplitude * np.sin(2 * angle),
                ]
            )
        local_time = time % self.boundaries[-1]
        i = min(
            int(np.searchsorted(self.boundaries, local_time, side="right")) - 1,
            len(self.points) - 1,
        )
        fraction = min(
            1.0, (local_time - self.boundaries[i]) / max(self.travel_times[i], 1e-12)
        )
        return self.points[i] + fraction * (self.ends[i] - self.points[i])
