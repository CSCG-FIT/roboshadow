"""Independent episode random streams and bounded, recorded layout sampling."""

import hashlib

import numpy as np


def stream(seed, task, level, channel):
    """Stable across processes; adding draws in one channel cannot shift another.

    The salt is the task's ``source_id`` (its former ID where it was renumbered),
    so a renumbered task still draws the same layouts.
    """
    from sim_exam.tasks.config import source_id

    digest = hashlib.sha256(f"{source_id(task)}/{level}/{channel}".encode()).digest()
    words = np.frombuffer(digest[:16], dtype="<u4").tolist()
    return np.random.default_rng(np.random.SeedSequence([int(seed), *words]))


def record(scene, **values):
    """Record choices in config_hash; physical plans also belong in mechanisms."""
    scene.config.setdefault("randomization", {}).update(values)


def distinct_orders(rng, values, count=2):
    orders = []
    for _ in range(128):
        order = [values[int(i)] for i in rng.permutation(len(values))]
        if order not in orders:
            orders.append(order)
        if len(orders) == count:
            return orders
    raise ValueError("Cannot sample enough distinct orders")


def assign_slots(rng, candidates):
    """Random bipartite matching; no piece silently falls back to a fixed slot."""
    names = sorted(candidates, key=lambda name: len(candidates[name]))
    choices = {name: rng.permutation(candidates[name]).tolist() for name in names}
    assigned = {}

    def visit(index):
        if index == len(names):
            return True
        name = names[index]
        for slot in choices[name]:
            if slot not in assigned.values():
                assigned[name] = slot
                if visit(index + 1):
                    return True
                del assigned[name]
        return False

    if not visit(0):
        raise ValueError("No non-overlapping assignment of staging slots")
    return assigned


def jitter_xy(rng, xy, amount):
    return (np.asarray(xy, float) + rng.uniform(-amount, amount, 2)).tolist()
