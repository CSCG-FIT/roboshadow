"""Snapshot-shaped states built from a scene without physics."""

from sim_exam.core.scene import Scene


def initial_state(scene: Scene):
    """The authored initial poses as a snapshot-shaped state (no physics)."""
    return {
        "time": 0.0,
        "bodies": {
            b["id"]: {**b, "linear_velocity": [0, 0, 0], "angular_velocity": [0, 0, 0]}
            for b in scene.bodies
        },
        "contacts": [],
        "grippers": {},
    }
