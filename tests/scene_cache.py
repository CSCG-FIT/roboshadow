"""``generate_scene`` that builds each scene once per test session.

Generation is deterministic (the snapshot check in ``tests/architecture``
regenerates every task in a fresh process, and ``test_sim_core`` regenerates
the example in this one), and some scenes take seconds to build (M2 plans its shuffle paths,
the R tasks read their recordings), so tests share one build of every
``(task, level, seed, split, variant)``. Each call returns its own deep copy,
so a test may change the scene it gets.
"""

import copy
import functools

from sim_exam.tasks import generate_scene as _generate_scene


@functools.cache
def _built(identity, level, seed, split, variant):
    return _generate_scene(identity, level, seed, split=split, variant=variant)


def generate_scene(identity, level=1, seed=0, *, split="test", variant=None):
    return copy.deepcopy(_built(identity, level, seed, split, variant))
