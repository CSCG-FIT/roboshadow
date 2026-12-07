"""The real station's arm-separation gate, for policies driven through XPolicyLab.

On the real station (the safety gate of its agent stack) every absolute joint or TCP
command of a policy is solved into joints and checked before it reaches the arms; one
that would bring the two arms into each other is not commanded, and the arm holds its
last command. The simulator has no such gate of its own, so two arms that meet end the
episode on a guarded stop (``protective_stop``, cause ``collision``) where the real
station would have held them.

:class:`ArmGate` is that check with the arms' real volume: points sampled every
:data:`POINT_SPACING_M` on the collision geometry of ``link1`` .. ``link8`` (the V100
gripper housing and the wrist camera, its mount and cable are part of ``link6``, the
fingers are ``link7`` / ``link8``), placed by the controller's own kinematic chain
(:class:`sim_exam.core.control.ArmIK`).  A link-axis distance, as the real station
measures, misses the housing: in earlier policy evaluations two of every five arm-arm
stops happened with the axes more than 0.12 m apart.

With a ``table`` (:func:`table_top`) it also holds an arm whose hand (``link6`` ..
``link8``, all collision vertices: :func:`hand_vertices`) would be commanded, or would
come to rest when braked after the command, below the table top (or the mount plate's,
which stands 8 mm proud) plus :data:`TABLE_CLEARANCE_M`: a policy that drives the hand
into the table would otherwise press on it until the overload stop (docs/xpolicylab.md).

The gate reads only the commanded joint targets and, once, the table's place in the
scene, never the measured state; it changes which joint target an arm is given, never
a body.
"""

from __future__ import annotations

import functools
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from sim_exam.paths import asset_root

#: Distance between sampled surface points (m).
POINT_SPACING_M = 0.008
#: Closest two arms' surfaces may be brought by a command (m).
CLEARANCE_M = 0.02
#: A held arm may still be commanded towards the other while it gets no closer than this.
GAIN_M = 1e-4
LINKS = tuple(f"link{number}" for number in range(1, 9))
#: Fixed links whose collision geometry rides on a moving one.
FIXED = {"gripper_base": "link6"}
#: The hand: the wrist with the gripper housing and wrist camera, and the fingers.
HAND = ("link6", "link7", "link8")
#: Lowest a hand's surface may be commanded above a support surface (m); 0 is the
#: surface itself.
TABLE_CLEARANCE_M = 0.0
#: The station's support surfaces (``core.station.add_station``): the table, and the
#: robots' mounting plate that stands 8 mm proud of it under both arm bases.
SUPPORT_BODIES = ("table", "mount_plate")


def table_top(scene):
    """The top faces of the station's support surfaces in ``scene``: one
    ``(id, top z, centre xy, world-to-body 2 x 2 rotation, half extents xy)`` per body
    of :data:`SUPPORT_BODIES` that the scene has (each a box or plane ``size`` thick
    about its origin, turned about the vertical at most), or None without a table."""
    surfaces = []
    for name in SUPPORT_BODIES:
        body = next((b for b in scene.bodies if b["id"] == name), None)
        if body is None:
            continue
        size = scene.assets[body["asset_id"]]["size"]
        rotation = Rotation.from_quat(body["quaternion"]).as_matrix()
        if not np.allclose(rotation[2], [0, 0, 1], atol=1e-6):
            raise ValueError(f"the table gate needs a level {name}")
        x, y, z = body["position"]
        surfaces.append(
            (
                name,
                float(z + size[2] / 2),
                np.array([x, y], float),
                rotation[:2, :2].T,
                np.asarray(size[:2], float) / 2,
            )
        )
    if not surfaces or surfaces[0][0] != "table":
        return None
    return surfaces


#: Static station fixtures an arm can strike side-on: the top camera's column and its
#: housing and bracket.  The real station keeps the arms off its pole the same way.
OBSTACLE_BODIES = ("column", "top_camera_housing", "top_camera_bracket")


def station_obstacles(scene):
    """The collision boxes of :data:`OBSTACLE_BODIES` in ``scene``: one ``(id, centre,
    world-to-box 3 x 3 rotation, half extents)`` per box, in the world frame."""
    out = []
    for name in OBSTACLE_BODIES:
        body = next((b for b in scene.bodies if b["id"] == name), None)
        if body is None:
            continue
        pose = Rotation.from_quat(body["quaternion"])
        for part in scene.assets[body["asset_id"]].get("collision", []):
            if part["shape"] != "box":
                raise ValueError(f"the arm gate needs box collision on {name}")
            rotation = pose * Rotation.from_quat(part.get("quaternion", [0, 0, 0, 1]))
            centre = np.asarray(body["position"], float) + pose.apply(
                part.get("position", [0, 0, 0])
            )
            out.append(
                (
                    name,
                    centre,
                    rotation.as_matrix().T,
                    np.asarray(part["size"], float) / 2,
                )
            )
    return out


def _transform(origin):
    matrix = np.eye(4)
    if origin is not None:
        rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]
        matrix[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
        matrix[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
    return matrix


def _mesh(path):
    vertices, faces = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            vertices.append([float(v) for v in line.split()[1:4]])
        elif line.startswith("f "):
            faces.append([int(v.split("/")[0]) - 1 for v in line.split()[1:4]])
    return np.asarray(vertices, float), np.asarray(faces, int)


def _surface(vertices, faces, spacing, rng):
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    count = max(len(vertices), int(area.sum() / spacing**2 * 4))
    chosen = rng.choice(len(faces), count, p=area / area.sum())
    r1, r2 = rng.random(count), rng.random(count)
    s = np.sqrt(r1)
    points = (
        (1 - s)[:, None] * a[chosen]
        + (s * (1 - r2))[:, None] * b[chosen]
        + (s * r2)[:, None] * c[chosen]
    )
    return np.vstack([points, vertices])


def link_points(robot, spacing=POINT_SPACING_M):
    """Surface points of each moving link's collision geometry, in that link's frame:
    the URDF's meshes and the scene's ``collision_additions`` (the wrist camera, its
    mount and cable on ``link6``).  Deterministic for the same robot entry."""
    additions = json.dumps(robot.get("collision_additions", {}), sort_keys=True)
    return _link_points(robot["urdf"], additions, spacing)


@functools.lru_cache(maxsize=8)
def _link_points(urdf, additions, spacing):
    from sim_exam.core.assets import geometry_mesh

    path = asset_root() / urdf
    document = ET.parse(path).getroot()
    rng = np.random.default_rng(0)
    parts = {name: [] for name in LINKS}
    for link in document.findall("link"):
        name = link.get("name")
        owner = FIXED.get(name, name)
        if owner not in parts:
            continue
        for collision in link.findall("collision"):
            mesh = collision.find("geometry/mesh")
            if mesh is None:
                continue
            vertices, faces = _mesh(path.parent / mesh.get("filename"))
            local = _surface(vertices, faces, spacing, rng)
            frame = _transform(collision.find("origin"))
            parts[owner].append(local @ frame[:3, :3].T + frame[:3, 3])
    for owner, shapes in json.loads(additions).items():
        owner = FIXED.get(owner, owner)
        for shape in shapes:
            if owner not in parts or shape["shape"] == "plane":
                continue
            mesh = geometry_mesh(shape)
            parts[owner].append(
                _surface(
                    np.asarray(mesh.vertices), np.asarray(mesh.faces), spacing, rng
                )
            )
    out = {}
    for name, chunks in parts.items():
        if not chunks:
            continue
        points = np.vstack(chunks)
        keys = np.floor(points / spacing).astype(np.int64)
        _, keep = np.unique(keys, axis=0, return_index=True)
        out[name] = points[np.sort(keep)]
    return out


def hand_vertices(robot):
    """The convex-hull vertices of each hand link's collision geometry (URDF meshes and
    ``collision_additions``), in that link's frame.  Unlike :func:`link_points`, which
    keeps one sample per 8 mm cell, they give a link's lowest point exactly: a thinned
    sample can sit up to a cell above it, and the table gate needs millimetres."""
    additions = json.dumps(robot.get("collision_additions", {}), sort_keys=True)
    return _hand_vertices(robot["urdf"], additions)


@functools.lru_cache(maxsize=8)
def _hand_vertices(urdf, additions):
    from scipy.spatial import ConvexHull

    from sim_exam.core.assets import geometry_mesh

    path = asset_root() / urdf
    parts = {name: [] for name in HAND}
    for link in ET.parse(path).getroot().findall("link"):
        owner = FIXED.get(link.get("name"), link.get("name"))
        if owner not in parts:
            continue
        for collision in link.findall("collision"):
            mesh = collision.find("geometry/mesh")
            if mesh is None:
                continue
            vertices, _ = _mesh(path.parent / mesh.get("filename"))
            frame = _transform(collision.find("origin"))
            parts[owner].append(vertices @ frame[:3, :3].T + frame[:3, 3])
    for owner, shapes in json.loads(additions).items():
        owner = FIXED.get(owner, owner)
        for shape in shapes:
            if owner in parts and shape["shape"] != "plane":
                parts[owner].append(np.asarray(geometry_mesh(shape).vertices))
    out = {}
    for name, chunks in parts.items():
        if chunks:
            points = np.vstack(chunks)
            out[name] = points[ConvexHull(points).vertices]
    return out


class ArmGate:
    """Refuses joint targets that bring the two arms' surfaces within ``clearance_m``
    and, with a ``table`` (:func:`table_top`), a hand's surface below the table or mount plate top
    plus ``table_clearance_m``.

    ``arms`` are the controller's :class:`~sim_exam.core.control.ArmIK` per side and
    ``robots`` the scene's robot entries (their URDFs give the collision meshes).
    """

    def __init__(
        self,
        arms,
        robots,
        *,
        clearance_m=CLEARANCE_M,
        table=None,
        table_clearance_m=TABLE_CLEARANCE_M,
        obstacles=None,
    ):
        self.arms = arms
        self.clearance_m = float(clearance_m)
        self.table = table
        self.table_clearance_m = float(table_clearance_m)
        self.obstacles = obstacles or []
        self.points = {}
        self.hands = {}
        self.bounds = {}
        self.trees = {}
        for side in arms:
            robot = next(r for r in robots if r["id"] == side)
            self.points[side] = link_points(robot)
            if table is not None:
                # Every vertex gives the lowest point exactly; the surface samples
                # also find a hull edge that crosses a raised plate's side wall.
                self.hands[side] = {
                    name: np.vstack([vertices, self.points[side][name]])
                    for name, vertices in hand_vertices(robot).items()
                }
            self.bounds[side] = {
                name: (
                    pts.mean(0),
                    float(np.linalg.norm(pts - pts.mean(0), axis=1).max()),
                )
                for name, pts in self.points[side].items()
            }
            self.trees[side] = {
                name: cKDTree(pts) for name, pts in self.points[side].items()
            }
        self.held = 0

    def frames(self, side, joints):
        """World transforms of ``link1`` .. ``link8`` at the eight joint values."""
        return self.arms[side].link_transforms(joints)

    def clearance(self, left, right, cutoff=0.1):
        """Closest distance (m) between the arms' surfaces at the joint values given,
        or ``cutoff`` when no link pair comes closer than that."""
        frames = {
            "left": self.frames("left", left),
            "right": self.frames("right", right),
        }
        best = float(cutoff)
        for a, (ca, ra) in self.bounds["left"].items():
            ta = frames["left"][a]
            wa = ta[:3, :3] @ ca + ta[:3, 3]
            for b, (cb, rb) in self.bounds["right"].items():
                tb = frames["right"][b]
                wb = tb[:3, :3] @ cb + tb[:3, 3]
                if np.linalg.norm(wa - wb) - ra - rb >= best:
                    continue
                # link a's points in link b's frame, against b's tree
                relative = np.linalg.solve(tb, ta)
                local = self.points["left"][a] @ relative[:3, :3].T + relative[:3, 3]
                gap, _ = self.trees["right"][b].query(local, distance_upper_bound=best)
                best = min(best, float(gap.min()))
        return best

    def table_height(self, side, joints):
        """Height (m) of ``side``'s lowest hand point above the support surface under
        it (:func:`table_top`) at the eight joint values, the least over the surfaces,
        or None when no hand point is over one."""
        frames = self.frames(side, joints)
        world = np.vstack(
            [
                vertices @ frames[name][:3, :3].T + frames[name][:3, 3]
                for name, vertices in self.hands[side].items()
            ]
        )
        best = None
        for _, top, centre, rotation, half in self.table:
            local = (world[:, :2] - centre) @ rotation.T
            # A sample can sit up to one spacing beside the side wall it crosses.
            over = np.all(np.abs(local) <= half + POINT_SPACING_M, axis=1)
            if over.any():
                low = float(world[over, 2].min()) - top
                best = low if best is None else min(best, low)
        return best

    def obstacle_clearance(self, side, joints, cutoff=0.1):
        """Closest distance (m) from ``side``'s surface to a station obstacle
        (:func:`station_obstacles`) at the eight joint values, with the obstacle's
        id, or ``(cutoff, None)`` when none comes closer than that."""
        best, which = float(cutoff), None
        frames = self.frames(side, joints)
        for name, (centre, radius) in self.bounds[side].items():
            frame = frames[name]
            middle = frame[:3, :3] @ centre + frame[:3, 3]
            near = [
                o
                for o in self.obstacles
                if np.linalg.norm(middle - o[1]) - radius - np.linalg.norm(o[3]) < best
            ]
            if not near:
                continue
            world = self.points[side][name] @ frame[:3, :3].T + frame[:3, 3]
            for obstacle, box, rotation, half in near:
                outside = np.maximum(np.abs((world - box) @ rotation.T) - half, 0)
                gap = float(np.linalg.norm(outside, axis=1).min())
                if gap < best:
                    best, which = gap, obstacle
        return best, which

    def refusal(self, side, target, current, other, stop=None):
        """Why ``side`` may not be given the eight joint values ``target`` (it holds
        ``current``; the other arm is commanded ``other``), or None.  A target that keeps
        the arms apart, or brings them no closer than they are, is admitted.  For the
        table, ``stop`` is where the arm would come to rest if held right after
        ``target`` (the controller's braking distance): both must keep the hand above
        the table top plus ``table_clearance_m``, or be no lower than ``current``."""
        pair = (target, other) if side == "left" else (other, target)
        then = self.clearance(*pair, cutoff=self.clearance_m)
        if then < self.clearance_m:
            now = self.clearance(
                *((current, other) if side == "left" else (other, current)),
                cutoff=self.clearance_m,
            )
            if then < now - GAIN_M:
                self.held += 1
                return f"the arms would come within {then:.3f} m of each other"
        if self.obstacles:
            poses = (target, *([] if stop is None else [stop]))
            then, obstacle = min(
                (self.obstacle_clearance(side, q, self.clearance_m) for q in poses),
                key=lambda pair: pair[0],
            )
            if then < self.clearance_m:
                now, _ = self.obstacle_clearance(side, current, self.clearance_m)
                if then < now - GAIN_M:
                    self.held += 1
                    return f"the arm would come within {then:.3f} m of the {obstacle}"
        if self.table is None:
            return None
        heights = [
            h
            for h in (
                self.table_height(side, joints)
                for joints in (target, *([] if stop is None else [stop]))
            )
            if h is not None
        ]
        then = min(heights, default=None)
        if then is None or then >= self.table_clearance_m:
            return None
        now = self.table_height(side, current)
        if now is not None and then >= now:
            return None
        self.held += 1
        return f"the hand would reach {then * 1000:.1f} mm from the table or mount plate top"
