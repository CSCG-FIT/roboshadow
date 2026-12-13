"""RoboShadow (package ``sim_exam``): simulation manipulation benchmark for the
dual-Piper workstation.

Importing this package never loads the simulator; Warp, Newton and the solver
are imported only when a PhysicsEnvironment is created. Layers, top to bottom:

    paths.py, io.py   file locations (assets, data, caches, renderer), atomic writes
    core/             scene model and hashes, workstation, physics, control,
                      contacts, cameras and observations, scoring
    tasks/            task registry, task.yaml, scene generation, scene snapshots
    episodes/         run (a --policy module), xpolicylab, hold and teleop with
                      their shared recorder policy_episode, replay, provenance
    review/           offline rendering, videos and WebP, task review plugins

``python -m sim_exam`` is the command line (docs/architecture.md). Batch
evaluation over a seed table is orchestrated from outside the package by
``scripts/eval`` (docs/batch-evaluation.md), which starts one such command per
episode.
"""

from sim_exam.tasks import generate_scene, task_catalog

__all__ = ["generate_scene", "task_catalog"]
