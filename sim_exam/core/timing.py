"""Shared deadline quantization for fixed-step physics and measured scoring."""

import math


def remaining_substeps(time_s, deadline_s, dt):
    """Whole physical steps that fit before the deadline, never extending it."""
    if not math.isfinite(deadline_s) or deadline_s < 0:
        raise ValueError("Task deadline must be finite nonnegative seconds or None")
    # Absorb arithmetic noise at integer ticks, not a fraction of a real step.
    return max(0, math.floor((deadline_s - time_s) / dt + 1e-8))
