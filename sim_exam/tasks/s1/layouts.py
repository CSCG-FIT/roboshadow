"""Seeded move/reconstruction exercises and rule-verified mate catalog."""

import json
from dataclasses import replace
from functools import lru_cache

from sim_exam.paths import asset_path
from sim_exam.tasks import config
from sim_exam.tasks.common.randomization import stream
from sim_exam.tasks.s1.rules import (
    Piece,
    apply_move,
    in_check,
    legal_moves,
    mate_moves,
    pseudo_moves,
    reachable_square,
    validate_position,
)

CONFIG = config.load(__file__)
CATALOG = "tasks/a3/mate-catalog.json"


def authored_pieces(entries):
    return tuple(
        Piece(e["id"], e["side"], e["kind"], tuple(e["square"])) for e in entries
    )


def single_move(seed):
    spec = config.level_layout(CONFIG, 1)
    positions = stream(seed, "S1", 1, "layout")
    kinds = stream(seed, "S1", 1, "identity")
    goals = stream(seed, "S1", 1, "goals")
    for _ in range(256):
        squares = [
            tuple(s) for s in positions.permutation(spec["sample_squares"]).tolist()[:3]
        ]
        if any(max(abs(a - b) for a, b in zip(squares[0], s)) < 2 for s in squares[1:]):
            continue
        mover = Piece(
            "moving_piece", "red", str(kinds.choice(spec["piece_kinds"])), squares[0]
        )
        pieces = (
            mover,
            Piece(
                "context_black",
                "black",
                str(
                    kinds.choice(
                        [
                            kind
                            for kind in spec["piece_kinds"]
                            if reachable_square(
                                Piece("context_black", "black", kind, squares[1])
                            )
                        ]
                    )
                ),
                squares[1],
            ),
            Piece(
                "context_red",
                "red",
                str(
                    kinds.choice(
                        [kind for kind in spec["piece_kinds"] if kind != mover.kind]
                    )
                ),
                squares[2],
            ),
        )
        destinations = [
            s
            for s in pseudo_moves(pieces, mover)
            if list(s) in spec["sample_squares"]
            and all(max(abs(a - b) for a, b in zip(s, t)) >= 2 for t in squares[1:])
        ]
        if len(destinations) >= 2:
            return pieces, [
                [(mover.id, destinations[int(i)])]
                for i in goals.choice(len(destinations), 2, replace=False)
            ]
    raise ValueError("No reachable single-piece move exercise")


def reconstruction(seed=0):
    spec = config.level_layout(CONFIG, 2)
    kinds = [(side, kind) for side in ("red", "black") for kind in spec["piece_kinds"]]
    rng = stream(seed, "S1", 2, "identity")
    selected = [kinds[int(i)] for i in rng.choice(len(kinds), 6, replace=False)]
    rng = stream(seed, "S1", 2, "layout")
    squares = spec["target_layouts"][int(rng.integers(len(spec["target_layouts"])))]
    goals_rng = stream(seed, "S1", 2, "goals")
    arrangements = []
    for _ in range(128):
        order = [squares[int(i)] for i in goals_rng.permutation(len(squares))]
        if order not in arrangements and all(
            reachable_square(Piece(f"placed_{i}", side, kind, tuple(square)))
            for i, ((side, kind), square) in enumerate(zip(selected, order))
        ):
            arrangements.append(order)
        if len(arrangements) == 2:
            break
    else:
        raise ValueError("Cannot construct two distinct legal reconstruction diagrams")
    moved = tuple(
        Piece(f"placed_{i}", side, kind, tuple(arrangements[0][i]))
        for i, (side, kind) in enumerate(selected)
    )
    return authored_pieces(spec["preset"]) + moved, [
        [(p.id, tuple(s)) for p, s in zip(moved, order)] for order in arrangements
    ]


def analyze(pieces):
    validate_position(pieces)
    mates = mate_moves(pieces)
    checking = [
        m
        for m in legal_moves(pieces, "red")
        if in_check(apply_move(pieces, *m), "black")
    ]
    if (
        in_check(pieces, "red")
        or in_check(pieces, "black")
        or len(mates) != 1
        or len(checking) - 1 < 2
    ):
        raise ValueError(
            "Puzzle requires a quiet position, unique mate and two nonmating checks"
        )
    return mates, checking


@lru_cache(maxsize=1)
def catalog():
    return json.loads(asset_path(CATALOG).read_text())["positions"]


def tactical_puzzle(seed=0, split="test"):
    entries = [p for p in catalog() if p["split"] == split]
    rng = stream(seed, "S1", 3, "layout")
    entry = entries[int(rng.integers(len(entries)))]
    pieces = authored_pieces(entry["pieces"])
    mirror = bool(rng.integers(2))
    if mirror:
        pieces = tuple(
            replace(p, square=(8 - p.square[0], p.square[1])) for p in pieces
        )
    mates, checking = analyze(pieces)
    return (
        pieces,
        mates,
        {
            "catalog": CATALOG,
            "family": entry["family"],
            "catalog_id": entry["id"],
            "mirror": mirror,
            "capture": any(p.square == mates[0][1] for p in pieces),
            "checking_nonmates": [m for m in checking if m not in mates],
        },
    )
