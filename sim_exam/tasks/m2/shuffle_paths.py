"""Planar cup exchange paths with continuous segment clearance constraints."""

from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from sim_exam.tasks import config

# The receiving bowl (task.yaml: layout.bowl_xy_m).
LAYOUT = config.load(__file__)["layout"]
BOWL_XY = LAYOUT["bowl_xy_m"]
SETTINGS = LAYOUT["exchange_path"]


@lru_cache(maxsize=128)
def safe_exchange(slots, pairs, seed=0, bowl_xy=tuple(BOWL_XY)):
    # SLSQP's least-squares steps run in BLAS. With several threads their
    # rounding, and so the planned paths and the L3 timeout, depended on the
    # machine's thread count (49.330275 s with one thread, 49.330261 s with
    # all); one thread makes scenes and their hashes the same everywhere.
    with threadpool_limits(limits=1, user_api="blas"):
        return _safe_exchange(slots, pairs, seed, bowl_xy)


def _safe_exchange(slots, pairs, seed, bowl_xy):
    before = np.asarray(slots, dtype=float)
    after = before.copy()
    moving = sorted({i for pair in pairs for i in pair})
    for a, b in pairs:
        after[a], after[b] = before[b], before[a]
    count, intervals = len(before), 12
    # The receiving bowl is a stationary obstacle for all cup movements.
    base = np.tile(np.vstack([before, bowl_xy]), (intervals + 1, 1, 1))
    base[-1, :count] = after
    index = np.full(base.shape, -1, dtype=int)
    index[1:-1, moving] = np.arange((intervals - 1) * len(moving) * 2).reshape(
        intervals - 1, len(moving), 2
    )
    pairs_to_check = [
        (a, b)
        for a, b in combinations(range(count + 1), 2)
        if a in moving or b in moving
    ]
    left, right = np.array(pairs_to_check).T
    clearance = np.array(
        [
            SETTINGS["bowl_clearance_m"] if b == count else SETTINGS["cup_clearance_m"]
            for a, b in pairs_to_check
        ]
    )

    def unpack(x):
        points = base.copy()
        points[1:-1, moving] = x.reshape(intervals - 1, len(moving), 2)
        return points

    rng = np.random.default_rng(seed)
    guide = base.copy()
    bends = rng.uniform(*SETTINGS["radial_bend"], len(pairs))
    for step, u in enumerate(np.linspace(0, 1, intervals + 1)):
        for pair_index, (a, b) in enumerate(pairs):
            direction = 1 if (seed >> pair_index) & 1 else -1
            center = (before[a] + before[b]) / 2
            v = (before[a] - before[b]) / 2
            angle = direction * np.pi * u
            c, s = np.cos(angle), np.sin(angle)
            bend = 1 + bends[pair_index] * np.sin(np.pi * u)
            offset = np.array([[c, -s], [s, c]]) @ v * bend
            guide[step, a], guide[step, b] = center + offset, center - offset
    guide[1:-1, moving] += rng.uniform(
        -SETTINGS["waypoint_jitter_m"],
        SETTINGS["waypoint_jitter_m"],
        (intervals - 1, len(moving), 2),
    )

    def objective(x):
        points = unpack(x)
        velocity = np.diff(points, axis=0)
        gradient = np.zeros_like(points)
        gradient[:-1] -= 2 * velocity
        gradient[1:] += 2 * velocity
        difference = points - guide
        gradient += 2 * SETTINGS["guide_weight"] * difference
        return float(
            np.sum(velocity**2) + SETTINGS["guide_weight"] * np.sum(difference**2)
        ), gradient[1:-1, moving].ravel()

    def clearance_values(x, jacobian=False):
        points = unpack(x)
        difference = points[:, left] - points[:, right]
        delta = np.diff(difference, axis=0)
        t = np.clip(
            -np.sum(difference[:-1] * delta, axis=2)
            / np.maximum(np.sum(delta**2, axis=2), 1e-20),
            0,
            1,
        )
        nearest = difference[:-1] + t[..., None] * delta
        if not jacobian:
            return (np.sum(nearest**2, axis=2) - clearance**2).ravel()
        jac = np.zeros((intervals * len(left), len(x)))
        for step in range(intervals):
            for pair_index, (a, b) in enumerate(pairs_to_check):
                row = step * len(left) + pair_index
                for node, weight in (
                    (step, 1 - t[step, pair_index]),
                    (step + 1, t[step, pair_index]),
                ):
                    for cup, sign in ((a, 1), (b, -1)):
                        columns = index[node, cup]
                        valid = columns >= 0
                        jac[row, columns[valid]] += (
                            sign * 2 * weight * nearest[step, pair_index, valid]
                        )
        return jac

    # Twelve outward arcs, then four direction choices per retry scale.
    scales = SETTINGS["retry_radius_scales"]
    for trial in range(12 + 4 * len(scales)):
        initial = base.copy()
        for step, u in enumerate(np.linspace(0, 1, intervals + 1)):
            for pair_index, (a, b) in enumerate(pairs):
                sign = -1 if trial & (1 << pair_index) else 1
                c, s = np.cos(np.pi * u), sign * np.sin(np.pi * u)
                center = (before[a] + before[b]) / 2
                v = (before[a] - before[b]) / 2
                if trial < 12:
                    v = v * (
                        1
                        + (0.10 if trial < 4 else 0.05)
                        * np.sin(np.pi * u)
                        / np.linalg.norm(v)
                    )
                else:
                    scale = scales[(trial - 12) // 4]
                    v = v * (1 + (scale - 1) * np.sin(np.pi * u))
                offset = np.array([[c, -s], [s, c]]) @ v
                initial[step, a], initial[step, b] = center + offset, center - offset
        guess = initial[1:-1, moving] + rng.normal(
            0, 0.003, (intervals - 1, len(moving), 2)
        )
        result = minimize(
            objective,
            guess.ravel(),
            jac=True,
            method="SLSQP",
            bounds=SETTINGS["bounds_xy_m"] * ((intervals - 1) * len(moving)),
            constraints={
                "type": "ineq",
                "fun": clearance_values,
                "jac": lambda x: clearance_values(x, True),
            },
            options={"maxiter": 200, "ftol": 1e-10},
        )
        if result.success and np.min(clearance_values(result.x)) >= -1e-8:
            points = unpack(result.x)[:, :count]
            # Re-time every segment so no cup exceeds the level speed.
            distances = np.linalg.norm(np.diff(points, axis=0), axis=2).max(axis=1)
            return points, np.r_[0, np.cumsum(distances)]
    raise ValueError("No collision-free M2 exchange path found")
