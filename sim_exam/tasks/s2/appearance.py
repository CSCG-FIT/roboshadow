"""Paper-space ink appearance derived from measured S2 opacity.

Artistic optical density, fixed paper fibers and restrained edge feathering;
not calibrated paper-fluid simulation. Never modifies the physics atlas.
"""

from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from sim_exam.tasks.s2.brush import SHAPE, Brush
from sim_exam.tasks.s2.ink import atlas_image


class InkAppearance:
    """Deterministic, paper-space optical-density and fiber approximation."""

    scale = 4

    def __init__(self, scene):
        brush = Brush(scene)
        brush.simulation = SimpleNamespace(opacity_numpy=lambda: np.zeros(SHAPE))
        base = Image.fromarray(atlas_image(brush.texture()))
        self.size = tuple(n * self.scale for n in base.size)
        self.base = np.asarray(base.resize(self.size, Image.Resampling.BICUBIC))
        self.base = self.base.astype(np.float32)
        shape = self.base.shape[:2]
        rng = np.random.default_rng(20260923)

        def field(sigma):
            value = gaussian_filter(
                rng.standard_normal(shape).astype(np.float32), sigma
            )
            return value / max(float(value.std()), 1e-6)

        self.grain = field(0.65)
        self.cloud = field(14)
        self.fiber = (field((0.55, 6)) + field((5, 0.7))) * 0.5
        self.paper = np.clip(
            self.base + (0.8 * self.cloud + 0.6 * self.grain + self.fiber)[..., None],
            0,
            255,
        )
        # Sub-texel displacement is bounded to 0.10 mm at 8 pixels/mm.
        self.coords = np.indices(shape, dtype=np.float32)
        self.coords[0] += 0.8 * np.tanh(field(1.2))
        self.coords[1] += 0.8 * np.tanh(field(1.2))

    def compose(self, opacity, style):
        original = np.asarray(atlas_image(opacity), np.float32)
        alpha = np.asarray(
            Image.fromarray(original).resize(self.size, Image.Resampling.BILINEAR)
        ).copy()
        if style == "current":
            image = self.base * (1 - alpha[..., None])
            image += np.array([32, 28, 26]) * alpha[..., None]
            return Image.fromarray(np.rint(image).astype(np.uint8))

        alpha = map_coordinates(alpha, self.coords, order=1, mode="nearest")
        optical = -np.log1p(-(np.clip(alpha, 0, 0.9999) ** 1.08))
        absorption = np.clip(
            1 + 0.16 * self.cloud + 0.13 * self.fiber + 0.06 * self.grain, 0.4, 1.8
        )
        strength = 3.2 if style == "xuan" else 2.8
        pigment = 1 - np.exp(-strength * optical * absorption)
        # Restrained fiber relief, stronger only in the optional dry study.
        # These holes are visual approximations, not observed individual hairs.
        tooth = np.clip((self.fiber - 0.7) * 0.2, 0, 0.55)
        pigment *= 1 - tooth * (0.15 if style == "xuan" else 1.0)
        # Finite-support, low-density feathering (radius <= 0.25 mm).
        feather = gaussian_filter(pigment, 0.7, radius=2)
        feather *= np.clip(0.8 + 0.3 * self.fiber, 0.15, 1.5)
        pigment = 1 - (1 - pigment) * (1 - 0.06 * feather)
        image = self.paper * (1 - pigment[..., None])
        image += np.array([16, 18, 18]) * pigment[..., None]
        return Image.fromarray(np.rint(np.clip(image, 0, 255)).astype(np.uint8))
