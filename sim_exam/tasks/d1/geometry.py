"""D1 glassware geometry helpers."""

import numpy as np


def circular_outlet(position, normal, radius, height):
    """Lowest world-space point of an open circular rim; spin is irrelevant."""
    normal = np.asarray(normal)
    gravity = np.array([0.0, 0.0, -1.0])
    down = gravity - np.dot(gravity, normal) * normal
    down = (
        np.array([1.0, 0, 0])
        if np.linalg.norm(down) < 1e-9
        else down / np.linalg.norm(down)
    )
    return np.asarray(position) + height * normal + radius * down
