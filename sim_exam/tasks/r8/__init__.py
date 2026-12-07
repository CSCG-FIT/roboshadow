"""R8: Real replay: Tower of Hanoi.

Teleoperated episode "hannuo" on the real rig, rebuilt in simulation. The
source tower is kept on its peg while the pegs' poses are randomised. The
game's rules are checked from measured motion, whatever policy moves the rings.
"""

from dataclasses import replace

from sim_exam.core.contacts import robot_contact_bodies
from sim_exam.tasks import config
from sim_exam.tasks.common import real_replay

CONFIG = config.load(__file__)
_SHARED = real_replay.definition(CONFIG)


def build(level_config, seed, split, rng):
    scene = _SHARED.build(level_config, seed, split, rng)
    settings = scene.config["params"]["hanoi_rules"]
    pegs = list(settings["pegs"])
    bodies = {body["id"]: body for body in scene.bodies}
    for goal in scene.goals:
        rings = sorted(
            (target["body"] for target in goal["targets"]),
            key=lambda ring: max(scene.assets[bodies[ring]["asset_id"]]["size"][:2]),
            reverse=True,
        )
        goal["hanoi"] = dict(
            pegs=pegs,
            rings=rings,
            source_peg=settings["source_peg"],
            target_peg=settings["target_peg"],
            minimum_moves=2 ** len(rings) - 1,
        )
        for checkpoint in goal["checkpoints"]:
            checkpoint["predicate"] = "hanoi_placed"
        goal["success_conditions"] = [
            dict(id="legal_hanoi_complete", predicate="hanoi_complete", args={})
        ]
        goal["failure_conditions"] = [
            dict(
                id="illegal_hanoi_move",
                predicate="hanoi_violation",
                args={},
                reason="illegal_hanoi_move",
            )
        ]
        goal["quality"]["metric"] = "hanoi_targets"
    return scene


def mechanisms(scene):
    from sim_exam.tasks.r8.game import HanoiTracking

    return [HanoiTracking(scene)]


def _tracking(state):
    return state.get("mechanisms", {}).get("hanoi", {})


def placed(ev, state, target):
    measured = _tracking(state)
    goal = ev.goal["targets"][target]
    return (
        measured.get("legal", False)
        and goal["body"] in measured.get("stacks", {}).get(goal["relative_to"], [])
        and _SHARED.predicates["real_placed"](ev, state, target)
    )


def ring_placed(ev, state, body, peg, stack_below):
    measured = _tracking(state)
    return (
        measured.get("legal", False)
        and measured.get("active") is None
        and measured.get("stacks", {}).get(peg) == [*stack_below, body]
        and body not in robot_contact_bodies(state)
        and ev.stable(
            [body],
            ev.scene.config["params"]["hanoi_rules"]["settle_s"],
            state,
            released=True,
        )
    )


def complete(ev, state):
    measured = _tracking(state)
    return (
        measured.get("legal", False)
        and measured.get("complete", False)
        and len(measured.get("moves", [])) >= ev.goal["hanoi"]["minimum_moves"]
        and _SHARED.predicates["real_all_placed"](ev, state)
    )


def violation(ev, state):
    return bool(_tracking(state).get("violations", []))


def quality(ev, state):
    measured = _tracking(state)
    value, extra = _SHARED.metrics["real_targets"](ev, state)
    return (value if measured.get("legal", False) else 0.0), {
        **extra,
        "hanoi_legal": measured.get("legal", False),
        "hanoi_moves": len(measured.get("moves", [])),
        "hanoi_violations": measured.get("violations", []),
    }


TASK = replace(
    _SHARED,
    build=build,
    mechanisms=mechanisms,
    predicates={
        **_SHARED.predicates,
        "hanoi_placed": placed,
        "hanoi_ring_placed": ring_placed,
        "hanoi_complete": complete,
        "hanoi_violation": violation,
    },
    metrics={**_SHARED.metrics, "hanoi_targets": quality},
)
