"""Snap-fit physics for P3 and connection-based scoring.

``SnapFit`` wires ``simphysica.runtime.snap_fit`` (a BrickSim port) into the
environment: bricks are ordinary scene bodies, and the mechanism adopts their
two collision boxes, allocates the weld pool while the model is built, and
runs the assembly monitor and breakage check between physics substeps. A
brick counts only while it is clutched into the baseplate's component, at the
target stud cells and layer; placing it without pressing it home scores zero.
"""

from __future__ import annotations

import os

import numpy as np

from sim_exam.core.physics import Mechanism
from sim_exam.core.reward import tolerance_kernel
from sim_exam.tasks.p3.objects import SYSTEMS


def _snap(state):
    return (state or {}).get("mechanisms", {}).get("snap_fit", {})


class SnapFit(Mechanism):
    name = "snap_fit"
    solver = "rigid"

    def __init__(self, scene):
        self.scene = scene
        self.params = scene.config["params"]
        self.bodies = [
            body
            for body in scene.bodies
            if {"b3_brick", "b3_baseplate"} & set(body["tags"])
        ]
        self.baseplate = next(
            b["id"] for b in self.bodies if "b3_baseplate" in b["tags"]
        )
        self.layout = None
        self.system = None
        self.part_of = {}
        self._substeps = 0
        self._interval = 1

    def _config(self):
        from simphysica.runtime.snap_fit import BreakageConfig, SnapFitConfig

        return SnapFitConfig(
            required_force=self.params["snap_force_n"],
            breakage=BreakageConfig(preload=self.params["clutch_preload_n"]),
            # Diagnostics only: pickle the inputs of every breaking solve.
            debug_dump_dir=os.environ.get("P3_SNAP_DUMP_DIR") or None,
        )

    def build(self, builder, scene, body_ids):
        from scipy.spatial.transform import Rotation

        from simphysica.runtime.snap_fit import BrickSpec, BrickSystem, SnapFitBuilder

        shapes = {label: index for index, label in enumerate(builder.shape_label)}
        parts = SnapFitBuilder(builder, self._config())
        for body in self.bodies:
            asset = scene.assets[body["asset_id"]]
            info = asset["brick"]
            unit, plate, diameter, height = SYSTEMS[info["system"]]
            spec = BrickSpec(
                info["length"],
                info["width"],
                info["height"],
                system=BrickSystem(unit, plate, diameter, height),
                mass_override=body["mass"] if not body["static"] else None,
            )
            pose = None
            if body["static"]:
                pose = np.eye(4)
                pose[:3, :3] = Rotation.from_quat(body["quaternion"]).as_matrix()
                pose[:3, 3] = body["position"]
            self.part_of[body["id"]] = parts.register_brick(
                spec,
                body=body_ids[body["id"]],
                body_shape=shapes[f"{body['id']}/collision_0"],
                top_shape=shapes[f"{body['id']}/collision_1"],
                label=body["id"],
                fixed_pose=pose,
            )
        self.layout = parts.finalize()

    def attach(self, env):
        from simphysica.runtime.snap_fit import SnapFitSystem

        self.system = SnapFitSystem(env.runtime, self.layout, self._config())
        period = self.params.get("snap_update_s", 0.004)
        self._interval = max(1, round(period / env.dt))

    def before_substep(self, env, time):
        # Contacts and weld reactions still describe the previous substep here,
        # and new welds/filters take effect before the next collision pass.
        if self._substeps % self._interval == 0:
            self.system.update(time)
        self._substeps += 1

    def after_step(self, env, time):
        self.system.update(time)

    def anchored(self):
        """Stud cells and layer of every part clutched to the baseplate."""
        if self.system is None:
            return {}
        names = {index: name for name, index in self.part_of.items()}
        base = self.part_of[self.baseplate]
        base_spec = self.layout.parts[base].spec
        transforms = self.system.topology.component_transforms(base)
        result = {}
        for part, relative in transforms.items():
            if part == base:
                continue
            spec = self.layout.parts[part].spec
            unit = spec.system.unit_length
            quarter = (
                int(round(np.arctan2(relative[1, 0], relative[0, 0]) / (np.pi / 2))) % 4
            )
            extent = (
                (spec.length, spec.width)
                if quarter % 2 == 0
                else (spec.width, spec.length)
            )
            corner = (
                relative[:2, 3] / unit
                + np.array([base_spec.length, base_spec.width]) / 2
                - np.array(extent) / 2
            )
            cell = np.rint(corner).astype(int)
            layer = int(
                round((relative[2, 3] - base_spec.body_height) / spec.body_height)
            )
            result[names[part]] = {
                "cells": sorted(
                    [int(cell[0] + i), int(cell[1] + j)]
                    for i in range(extent[0])
                    for j in range(extent[1])
                ),
                "layer": layer,
            }
        return result

    @staticmethod
    def _event_record(event, names):
        record = {
            "kind": event.kind,
            "stud": names[event.connection[0]],
            "hole": names[event.connection[1]],
            "time": event.time,
        }
        if event.utilization:
            # Diagnostics only: why the breakage model cut this connection.
            record["max_utilization"] = max(event.utilization.values())
            record["hole_internal_wrench"] = event.internal_wrench.get(
                event.connection[1]
            )
        return record

    def snapshot(self):
        if self.system is None:
            return {}
        names = {index: name for name, index in self.part_of.items()}
        return {
            "connections": [
                {
                    "stud": names[stud],
                    "hole": names[hole],
                    "offset": list(segment.offset),
                    "yaw_quarter_turns": segment.yaw_c4,
                }
                for (stud, hole), segment in sorted(self.system.connections.items())
            ],
            "events": [
                self._event_record(event, names) for event in self.system.events
            ],
            "anchored": self.anchored(),
        }


def snapped(ev, state, target):
    goal_target = ev.goal["targets"][target]
    actual = _snap(state).get("anchored", {}).get(goal_target["body"])
    return (
        actual is not None
        and actual["layer"] == goal_target["layer"]
        and actual["cells"] == goal_target["cells"]
    )


def complete(ev, state):
    return all(snapped(ev, state, i) for i in range(len(ev.goal["targets"])))


def quality(ev, state):
    """Spec P3 ``s(e_i; tau)``: grid offset of each clutched brick [m]."""
    anchored = _snap(state).get("anchored", {})
    unit = SYSTEMS[ev.scene.metadata["brick_system"]][0]
    tau = ev.scene.config["tolerance"]["position_m"]
    scores, errors = [], {}
    for target in ev.goal["targets"]:
        actual = anchored.get(target["body"])
        if actual is None or actual["layer"] != target["layer"]:
            scores.append(0.0)
            continue
        error = (
            np.linalg.norm(
                np.mean(actual["cells"], axis=0) - np.mean(target["cells"], axis=0)
            )
            * unit
        )
        errors[target["body"]] = float(error)
        scores.append(tolerance_kernel(error, tau))
    events = _snap(state).get("events", [])
    return float(np.mean(scores)), {
        "grid_errors_m": errors,
        "snap_events": len([e for e in events if e["kind"] == "attach"]),
        "break_events": len([e for e in events if e["kind"] == "break"]),
    }
