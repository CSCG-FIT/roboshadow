"""Pressure/tilt/history brush and tolerant-mask scoring at 2 pixels per mm."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

from sim_exam.core.physics import Mechanism
from sim_exam.tasks.s2.objects import MAX_TILT_DEG, paper_surface_z

SCALE = 2000
ORIGIN = np.array([0.18, -0.13])
SHAPE = (480, 520)
# L3 copies from the desk copybook without tracing. Each character's target is
# first fitted to its ink by a shift and a uniform scale about its box centre,
# so a correct glyph written a few millimetres off is not failed stroke by
# stroke. Box containment still uses the printed boxes.
ALIGN_LEVELS = (3,)
ALIGN_MAX_SHIFT_M = 0.01
ALIGN_SCALES = (0.85, 1.15)
ALIGN_MIN_INK_PIXELS = 20


def raster(paths, width=0.002):
    image = Image.new("1", (SHAPE[1], SHAPE[0]))
    draw = ImageDraw.Draw(image)
    for path in paths:
        points = [tuple(((np.asarray(p) - ORIGIN) * SCALE)[::-1]) for p in path]
        draw.line(points, fill=1, width=max(1, round(width * SCALE)), joint="curve")
    return np.array(image, dtype=bool)


def tolerant_f(ink, target, radius):
    if not ink.any() or not target.any():
        return 0.0
    precision = np.mean(distance_transform_edt(~target)[ink] <= radius * SCALE)
    recall = np.mean(distance_transform_edt(~ink)[target] <= radius * SCALE)
    return float(2 * precision * recall / max(precision + recall, 1e-12))


def path_distance(points, path):
    """Mean measured-point distance to the continuous target polyline."""
    points, path = np.asarray(points), np.asarray(path)
    start, delta = path[:-1], np.diff(path, axis=0)
    t = np.sum(
        (points[:, None, :] - start[None, :, :]) * delta[None, :, :], axis=2
    ) / np.maximum(np.sum(delta**2, axis=1), 1e-12)
    nearest = start[None, :, :] + np.clip(t, 0, 1)[..., None] * delta[None, :, :]
    return float(
        np.min(np.linalg.norm(points[:, None, :] - nearest, axis=2), axis=1).mean()
    )


def transform_strokes(strokes, center, scale, shift):
    """Strokes scaled about ``center`` and shifted (metres)."""
    center = np.asarray(center)
    return [
        (center + scale * (np.asarray(stroke) - center) + shift).tolist()
        for stroke in strokes
    ]


def _lookup(field, points):
    index = np.rint(points).astype(int)
    inside = (
        (index[..., 0] >= 0)
        & (index[..., 0] < SHAPE[0])
        & (index[..., 1] >= 0)
        & (index[..., 1] < SHAPE[1])
    )
    values = field[
        np.clip(index[..., 0], 0, SHAPE[0] - 1), np.clip(index[..., 1], 0, SHAPE[1] - 1)
    ]
    return np.where(inside, values, np.inf)


def _thin(points, count=1500):
    return (
        points[:: int(np.ceil(len(points) / count))] if len(points) > count else points
    )


def align_character(ink, strokes, center, radius):
    """(scale, shift_m) that best fits a character's target to its ink.

    Grid search over ALIGN_SCALES and +/-ALIGN_MAX_SHIFT_M, then a pixel-level
    refinement, maximising the tolerant F value (both directions within
    ``radius``). Ties keep the transform closest to identity.
    """
    ink_points = _thin(np.argwhere(ink).astype(float))
    target = raster(strokes, 0.002)
    target_points = _thin(np.argwhere(target).astype(float))
    if len(ink_points) < ALIGN_MIN_INK_PIXELS or not len(target_points):
        return 1.0, np.zeros(2)
    target_distance = distance_transform_edt(~target)
    ink_distance = distance_transform_edt(~ink)
    middle = (np.asarray(center) - ORIGIN) * SCALE
    limit, r = ALIGN_MAX_SHIFT_M * SCALE, radius * SCALE

    def best(scales, shifts):
        shifts = shifts[np.max(np.abs(shifts), axis=1) <= limit + 1e-9]
        result = None
        for scale in scales:
            # Ink mapped back into the target frame, and target onto the ink.
            back = middle + (ink_points[None] - middle - shifts[:, None]) / scale
            forward = middle + scale * (target_points[None] - middle) + shifts[:, None]
            precision = np.mean(_lookup(target_distance, back) <= r / scale, axis=1)
            recall = np.mean(_lookup(ink_distance, forward) <= r, axis=1)
            f = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
            f -= 1e-6 * (np.linalg.norm(shifts, axis=1) / limit + abs(scale - 1))
            i = int(np.argmax(f))
            if result is None or f[i] > result[0]:
                result = (f[i], scale, shifts[i])
        return result

    def grid(center, half, step):
        values = np.arange(-half, half + step / 2, step)
        x, y = np.meshgrid(center[0] + values, center[1] + values, indexing="ij")
        return np.column_stack([x.ravel(), y.ravel()])

    low, high = ALIGN_SCALES
    _, scale, shift = best(np.linspace(low, high, 7), grid(np.zeros(2), limit, 2.0))
    _, scale, shift = best(
        np.clip(scale + np.array([-0.025, -0.0125, 0, 0.0125, 0.025]), low, high),
        grid(shift, 2.0, 1.0),
    )
    return float(scale), shift / SCALE


class Brush(Mechanism):
    name = "brush"

    def __init__(self, scene):
        self.scene = scene
        self.paper_z = paper_surface_z(scene)
        self.previous = None
        self.samples = []
        self.segments = []
        self.contact = False
        self.tip_clear_of_paper = False
        self.simulation = None
        self._last_tip = None
        self._last_axis = None
        self._last_time = 0.0
        self.last_ink_time = 0.0
        self._last_ink_pixels = 0
        self.alignments = None
        self._aligned_pixels = None
        self._aligned_targets = None
        self.result = {
            "stroke_coverage": [],
            "stroke_order_tau": [],
            "char_quality": [],
            "char_in_box": [],
            "ink_pixels": 0,
        }

    def attach(self, env):
        from simphysica.runtime import BrushConfig, BrushSimulation

        self.simulation = BrushSimulation(
            BrushConfig(
                origin_m=tuple(ORIGIN),
                shape=SHAPE,
                pixels_per_m=SCALE,
                paper_z_m=self.paper_z,
                max_tilt_rad=np.deg2rad(MAX_TILT_DEG),
                depletion=0.0,
                ink_rate=self.scene.config["params"]["ink_rate"],
            ),
            device=env.model.device,
        )
        self.targets = [
            raster([stroke], 0.002)
            for char in self.scene.goal["characters"]
            for stroke in char["strokes"]
        ]

    def after_step(self, env, time):
        state = env.snapshot()
        body = state["bodies"]["brush"]
        rotation = Rotation.from_quat(body["quaternion"])
        axis = rotation.apply([0, 0, 1])
        tip_local = self.scene.assets[body["asset_id"]]["tool_tip_m"]
        tip = np.array(body["position"]) + rotation.apply(tip_local)
        elapsed = time - self._last_time
        previous_tip = tip if self._last_tip is None else self._last_tip
        previous_axis = axis if self._last_axis is None else self._last_axis
        # Subdivide the measured 10 Hz segment for time-invariant brush memory;
        # this is interpolation, not an assertion of additional sensor samples.
        count = max(1, int(np.ceil(elapsed / 0.01)))
        for fraction in np.linspace(1 / count, 1, count):
            interpolated_axis = previous_axis * (1 - fraction) + axis * fraction
            interpolated_axis /= np.linalg.norm(interpolated_axis)
            self.simulation.step(
                previous_tip * (1 - fraction) + tip * fraction,
                interpolated_axis,
                elapsed / count,
            )
        paper_limit = ORIGIN + np.array(SHAPE) / SCALE
        on_paper = np.all(tip[:2] >= ORIGIN) and np.all(tip[:2] <= paper_limit)
        touching = bool(self.simulation.contact and on_paper)
        self.tip_clear_of_paper = bool(tip[2] > self.paper_z + 0.001)
        if touching:
            if not self.contact:
                self.segments.append([])
            self.segments[-1].append(tip[:2].tolist())
            self.samples.append(
                {
                    "time": time,
                    "tip": tip.tolist(),
                    "depth_m": float(self.paper_z - tip[2]),
                    "tilt_rad": float(np.arccos(np.clip(axis[2], -1, 1))),
                }
            )
        self.contact = touching
        self._last_tip, self._last_axis, self._last_time = tip, axis, time
        self._score()

    def _align(self, ink, ownership, r):
        """Per-character strokes and stroke targets, fitted to the ink at L3."""
        chars = self.scene.goal["characters"]
        if getattr(self.scene, "level", None) not in ALIGN_LEVELS:
            return [char["strokes"] for char in chars], self.targets
        count = int(ink.sum())
        # Refit once the brush is off the paper and the ink has changed; while
        # writing keep the last fit (strokes only pass with the brush lifted).
        if self.alignments is None or (
            count != self._aligned_pixels and not self.contact
        ):
            self.alignments = [
                align_character(
                    ink & (ownership == i), char["strokes"], char["center"], r
                )
                for i, char in enumerate(chars)
            ]
            self._aligned_pixels = count
            self._aligned_targets = None
        strokes = [
            transform_strokes(char["strokes"], char["center"], scale, shift)
            for char, (scale, shift) in zip(chars, self.alignments)
        ]
        if self._aligned_targets is None:
            self._aligned_targets = [
                raster([stroke], 0.002) for char in strokes for stroke in char
            ]
        return strokes, self._aligned_targets

    def _score(self):
        ink = self.simulation.opacity_numpy() > 0.1
        r = self.scene.config["tolerance"]["position_m"]
        ink_distance = (
            distance_transform_edt(~ink) if ink.any() else np.full(SHAPE, 1e9)
        )
        xs = ORIGIN[0] + np.arange(SHAPE[0])[:, None] / SCALE
        ys = ORIGIN[1] + np.arange(SHAPE[1])[None, :] / SCALE
        ownership = np.argmin(
            np.stack(
                [
                    (xs - char["center"][0]) ** 2 + (ys - char["center"][1]) ** 2
                    for char in self.scene.goal["characters"]
                ]
            ),
            axis=0,
        )
        char_strokes, targets = self._align(ink, ownership, r)
        all_targets = np.logical_or.reduce(targets)
        target_distance = distance_transform_edt(~all_targets) / SCALE
        excess = []
        for target in targets:
            distance = distance_transform_edt(~target) / SCALE
            nearby = ink & (distance <= 3 * r)
            excess.append(
                float(np.mean(target_distance[nearby] > r)) if nearby.any() else 1.0
            )
        coverage = [
            float(np.mean(ink_distance[target] <= r * SCALE)) for target in targets
        ]
        # Every separate contact stroke is assigned to its nearest target; extra
        # contacts or duplicate traces fail the order gate instead of vanishing.
        assigned = []
        paths = [s for strokes in char_strokes for s in strokes]
        for segment in self.segments:
            assigned.append(
                int(np.argmin([path_distance(segment, path) for path in paths]))
            )
        qualities, orders, contained = [], [], []
        offset = 0
        for char_index, char in enumerate(self.scene.goal["characters"]):
            center, side = np.array(char["center"]), char["side_m"]
            box = (abs(xs - center[0]) <= side / 2) & (abs(ys - center[1]) <= side / 2)
            target = raster(char_strokes[char_index], 0.004)
            qualities.append(tolerant_f(ink & box, target & box, r))
            local = [
                i - offset
                for i in assigned
                if offset <= i < offset + len(char["strokes"])
            ]
            n = len(char["strokes"])
            inversions = sum(
                local[a] > local[b]
                for a in range(len(local))
                for b in range(a + 1, len(local))
            )
            orders.append(
                (1.0 if n == 1 else float(1 - 4 * inversions / (n * (n - 1))))
                if len(local) == n and len(set(local)) == n
                else 0.0
            )
            # The rubric measures INK area, not a count of sampled tip points.
            # Assign pixels to the nearest character frame before measuring the
            # outside fraction; this retains marks between/outside the boxes.
            char_ink = ink & (ownership == char_index)
            contained.append(
                float(np.sum(char_ink & box) / np.sum(char_ink))
                if char_ink.any()
                else 0.0
            )
            offset += n
        count = int(ink.sum())
        if count != self._last_ink_pixels:
            self.last_ink_time = self._last_time
        self._last_ink_pixels = count
        self.result = {
            "contact": bool(self.contact),
            "tip_clear_of_paper": self.tip_clear_of_paper,
            "ink_quiet_s": self._last_time - self.last_ink_time,
            "stroke_coverage": coverage,
            "stroke_excess": excess,
            "stroke_order_tau": orders,
            "char_quality": qualities,
            "char_in_box": contained,
            "char_alignment": [
                {"scale": scale, "shift_m": [float(v) for v in shift]}
                for scale, shift in (self.alignments or [])
            ],
            "ink_pixels": int(ink.sum()),
            "contact_segments": len(self.segments),
            "samples": len(self.samples),
            "raster_device": str(self.simulation.device),
        }

    def snapshot(self):
        return self.result

    def before_capture(self, env, renderer):
        """Expose the measured GPU ink atlas through every normal observation."""
        from sim_exam.core.assets import visual_mesh

        paper = next(body for body in self.scene.bodies if body["id"] == "paper")
        mesh = visual_mesh(self.scene.assets[paper["asset_id"]])
        vertices = np.asarray(mesh.triangles).reshape(-1, 3)
        # The solver atlas is indexed [world x, world y], unlike a conventional
        # image. Map every visual triangle (including the tracing/grid) to it.
        uv = np.column_stack(
            ((vertices[:, 1] + 0.13) / 0.26, 1 - (vertices[:, 0] + 0.12) / 0.24)
        )
        renderer.set_body_texture(
            "paper", self.texture().astype(np.float32) / 255, uv=uv
        )

    def texture(self):
        if not hasattr(self, "_paper_background"):
            from sim_exam.core.assets import texture_images

            printed, _ = texture_images(self.scene.assets["rice_paper"])
            printed = np.asarray(printed.resize(SHAPE, Image.Resampling.LANCZOS))
            # Inverse of ink.atlas_image: image [row=-Y,col=X] -> atlas [X,Y].
            self._paper_background = np.swapaxes(printed[::-1], 0, 1).copy()
        image = self._paper_background.copy()
        opacity = self.simulation.opacity_numpy()[..., None]
        # Darken the observed pigment without changing measured deposition,
        # stroke footprints or the opacity used for scoring.
        opacity = 1 - np.power(
            1 - np.clip(opacity, 0, 1),
            self.scene.config["params"]["ink_optical_density"],
        )
        image = np.rint(
            image * (1 - opacity) + np.array([16, 18, 18]) * opacity
        ).astype(np.uint8)
        return image
