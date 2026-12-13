"""Read-only association of the native Hanoi ring holes and finite peg shafts.

Ring walls remain separate convex solids. Their vertical inner faces bound
the narrowest complete channel through each ring; the native end chamfers
only widen this channel. Association therefore requires a full shaft section
through the whole thickness, rather than proximity to a target position.
"""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import geometry_mesh


@dataclass(frozen=True)
class PegGeometry:
    """Native body-frame axis line ``origin + axis * t`` and axial bounds.

    ``origin`` is the point on the shaft line nearest the body origin.
    ``bounds``, ``base_top`` and ``base_bottom`` are coordinates along
    ``axis``, measured from that point, in metres. The cylinder radius is
    analytic, not a mesh fit.
    """

    origin: tuple[float, float, float]
    axis: tuple[float, float, float]
    radius: float
    bounds: tuple[float, float]
    base_top: float
    base_bottom: float


@dataclass(frozen=True)
class RingGeometry:
    """Body-frame hole inequalities ``nx*x + ny*y <= limit`` and thickness."""

    hole_planes: tuple[tuple[float, float, float], ...]
    z_bounds: tuple[float, float]


def _pose(body):
    position = np.asarray(body["position"], float)
    quaternion = np.asarray(body["quaternion"], float)
    if (
        position.shape != (3,)
        or quaternion.shape != (4,)
        or not np.isfinite(position).all()
        or not np.isfinite(quaternion).all()
        or np.linalg.norm(quaternion) == 0
    ):
        raise ValueError("Hanoi geometry requires finite measured rigid poses")
    return position, Rotation.from_quat(quaternion)


def _cylinder(part):
    if part["shape"] != "cylinder" or "scale" in part:
        raise ValueError("Hanoi pegs require their native analytic cylinders")
    size = np.asarray(part["size"], float)
    if (
        size.shape != (3,)
        or not np.isfinite(size).all()
        or np.any(size <= 0)
        or not np.isclose(size[0], size[1], rtol=0, atol=1e-12)
    ):
        raise ValueError("Hanoi peg cylinders require positive circular dimensions")
    center, rotation = _pose(
        dict(
            position=part.get("position", [0, 0, 0]),
            quaternion=part.get("quaternion", [0, 0, 0, 1]),
        )
    )
    return center, rotation.apply([0, 0, 1]), size[0] / 2, size[2] / 2


def _peg_geometry(parts):
    if len(parts) != 2:
        raise ValueError("Hanoi pegs require the native base and shaft pair")
    cylinders = [_cylinder(part) for part in parts]
    shaft_index = max(
        range(2), key=lambda index: cylinders[index][3] / cylinders[index][2]
    )
    center, axis, radius, half_length = cylinders[shaft_index]
    if half_length <= radius:
        raise ValueError("Hanoi peg has no slender native shaft")
    coordinate = float(axis @ center)
    origin = center - axis * coordinate
    base_center, base_axis, base_radius, base_half_length = cylinders[1 - shaft_index]
    cosine = float(np.clip(axis @ base_axis, -1, 1))
    base_coordinate = float(axis @ (base_center - origin))
    base_extent = base_half_length * abs(cosine) + base_radius * np.sqrt(
        max(0.0, 1 - cosine**2)
    )
    return PegGeometry(
        tuple(origin),
        tuple(axis),
        float(radius),
        (coordinate - half_length, coordinate + half_length),
        base_coordinate + base_extent,
        base_coordinate - base_extent,
    )


def _ring_geometry(parts):
    if len(parts) != 6 or any(part["shape"] != "convex" for part in parts):
        raise ValueError("Hanoi rings require their six separate native convex walls")
    vertices = [np.asarray(geometry_mesh(part).vertices) for part in parts]
    all_vertices = np.concatenate(vertices)
    low, high = all_vertices.min(axis=0), all_vertices.max(axis=0)
    probe = (low + high) / 2
    planes = []
    for wall in vertices:
        equations = ConvexHull(wall).equations
        vertical = equations[np.abs(equations[:, 2]) <= 1e-12]
        if len(vertical) == 0:
            raise ValueError("Hanoi ring wall has no vertical central-hole face")
        signed = vertical[:, :3] @ probe + vertical[:, 3]
        equation = vertical[int(np.argmax(signed))]
        if signed.max() <= 0:
            raise ValueError("Hanoi ring wall does not surround an empty central hole")
        normal = -equation[:2]
        length = np.linalg.norm(normal)
        plane = np.r_[normal / length, equation[3] / length]
        if any(np.allclose(plane, other, rtol=0, atol=1e-10) for other in planes):
            raise ValueError("Hanoi ring walls do not define six distinct hole faces")
        planes.append(plane)
    planes = np.asarray(planes)
    # Normals must positively span the plane; otherwise the alleged hole is
    # an open channel, and assigning a ring to a nearby peg would be unsafe.
    normal_hull = ConvexHull(planes[:, :2])
    if np.any(normal_hull.equations[:, 2] >= -1e-12):
        raise ValueError("Hanoi ring central hole must be bounded")
    return (
        RingGeometry(tuple(map(tuple, planes)), (float(low[2]), float(high[2]))),
        all_vertices,
    )


class HanoiGeometry:
    """Resolve unique full hole/shaft engagements from current measurements.

    ``locations`` returns ``None`` while a shaft, continued down through its
    solid base, does not span the whole thickness, when its tilted cross-section exceeds a hole face, or if more
    than one peg could match. Contact slop comes only from the task's native
    contact tolerance; scoring position and angular tolerances are not used.
    """

    def __init__(self, scene):
        game = scene.goal["hanoi"]
        tolerance = scene.config["params"]["hanoi_rules"]["contact_tolerance_m"]
        if isinstance(tolerance, bool) or not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Hanoi contact tolerance must be finite and nonnegative")
        self.contact_tolerance = float(tolerance)
        bodies = {body["id"]: body for body in scene.bodies}
        self.pegs = MappingProxyType(
            {
                name: _peg_geometry(scene.assets[bodies[name]["asset_id"]]["collision"])
                for name in game["pegs"]
            }
        )
        rings, self._vertices = {}, {}
        for name in game["rings"]:
            rings[name], vertices = _ring_geometry(
                scene.assets[bodies[name]["asset_id"]]["collision"]
            )
            vertices.setflags(write=False)
            self._vertices[name] = vertices
        self.rings = MappingProxyType(rings)

    def _engaged(self, state, ring, peg):
        ring_position, ring_rotation = _pose(state["bodies"][ring])
        peg_position, peg_rotation = _pose(state["bodies"][peg])
        shaft, hole = self.pegs[peg], self.rings[ring]
        origin = ring_rotation.inv().apply(
            peg_position + peg_rotation.apply(shaft.origin) - ring_position
        )
        axis = (ring_rotation.inv() * peg_rotation).apply(shaft.axis)
        cosine = abs(float(axis[2]))
        if cosine <= 1e-12:
            return False
        parameters = (np.asarray(hole.z_bounds) - origin[2]) / axis[2]
        # A tilted cylinder's cross-section at fixed ring Z is an ellipse.
        # Requiring this whole section to stay below the shaft's top cap
        # rejects a ring merely hung on the tip of a peg. Below, the solid
        # base continues the shaft and stops a threaded ring: measured
        # landing contacts penetrate it by up to about a millimetre for a
        # frame, so the lower limit is the base's underside, not its top.
        cap_span = shaft.radius * np.linalg.norm(axis[:2]) / cosine
        if (
            parameters.min() - cap_span
            < min(shaft.bounds[0], shaft.base_bottom) - self.contact_tolerance
            or parameters.max() + cap_span > shaft.bounds[1] + self.contact_tolerance
        ):
            return False
        centres = origin + parameters[:, None] * axis
        planes = np.asarray(hole.hole_planes)
        section_radii = shaft.radius * np.sqrt(
            1 + (planes[:, :2] @ axis[:2] / axis[2]) ** 2
        )
        # Along the shaft each face's lateral support is affine in ring Z;
        # both thickness endpoints therefore bound every intervening slice.
        return bool(
            np.all(
                centres[:, :2] @ planes[:, :2].T + section_radii
                <= planes[:, 2] + self.contact_tolerance
            )
        )

    def locations(self, state):
        """Map each ring to its uniquely threaded peg, or ``None``."""
        result = {}
        for ring in self.rings:
            matches = [peg for peg in self.pegs if self._engaged(state, ring, peg)]
            result[ring] = matches[0] if len(matches) == 1 else None
        return result

    def ring_projected_height(self, state, ring, peg):
        """Full native ring bounds along the measured peg axis, in metres.

        Coordinates share the peg's body-frame axial origin and can be used
        to order rings without reconstructing a placement target.
        """
        ring_position, ring_rotation = _pose(state["bodies"][ring])
        peg_position, peg_rotation = _pose(state["bodies"][peg])
        shaft = self.pegs[peg]
        origin = peg_position + peg_rotation.apply(shaft.origin)
        axis = peg_rotation.apply(shaft.axis)
        vertices = ring_position + ring_rotation.apply(self._vertices[ring])
        coordinates = (vertices - origin) @ axis
        return float(coordinates.min()), float(coordinates.max())
