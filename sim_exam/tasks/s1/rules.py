"""Independent Xiangqi legality and mate search; coordinates are (file, rank)."""

from collections import Counter
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Piece:
    id: str
    side: str
    kind: str
    square: tuple[int, int]


def palace(side, x, y):
    return 3 <= x <= 5 and (7 <= y <= 9 if side == "red" else 0 <= y <= 2)


def validate_position(board):
    """Necessary static legality of a full position, without inventing a history."""
    limits = {
        "king": 1,
        "advisor": 2,
        "elephant": 2,
        "horse": 2,
        "rook": 2,
        "cannon": 2,
        "pawn": 5,
    }
    if len({p.id for p in board}) != len(board) or len(
        {p.square for p in board}
    ) != len(board):
        raise ValueError("Chess piece identities and occupied squares must be unique")
    counts = Counter((p.side, p.kind) for p in board)
    for side in ("red", "black"):
        if counts[side, "king"] != 1:
            raise ValueError("A full chess position needs exactly one king per side")
        if any(counts[side, kind] > maximum for kind, maximum in limits.items()):
            raise ValueError("Chess position exceeds the starting piece inventory")
    if any(not reachable_square(piece) for piece in board):
        raise ValueError("Chess piece occupies an unreachable initial intersection")


def reachable_square(piece):
    """Whether this kind can occupy the square under its movement restrictions."""
    x, y = piece.square
    if piece.side not in {"red", "black"} or piece.kind not in {
        "king",
        "advisor",
        "elephant",
        "horse",
        "rook",
        "cannon",
        "pawn",
    }:
        return False
    if not (isinstance(x, int) and isinstance(y, int) and 0 <= x < 9 and 0 <= y < 10):
        return False
    rank = y if piece.side == "black" else 9 - y
    if piece.kind == "king":
        return palace(piece.side, x, y)
    if piece.kind == "advisor":
        return (x, rank) in {(3, 0), (5, 0), (4, 1), (3, 2), (5, 2)}
    if piece.kind == "elephant":
        return (x, rank) in {(2, 0), (6, 0), (0, 2), (4, 2), (8, 2), (2, 4), (6, 4)}
    if piece.kind == "pawn":
        return rank >= 3 and (rank >= 5 or x % 2 == 0)
    return True


def pseudo_moves(board, piece):
    x, y = piece.square
    occupied = {p.square: p for p in board}
    for a in range(9):
        for b in range(10):
            dx, dy = a - x, b - y
            if (a, b) == (x, y) or (
                (a, b) in occupied and occupied[a, b].side == piece.side
            ):
                continue
            kind = piece.kind
            legal = False
            if kind in {"rook", "cannon"} and (dx == 0 or dy == 0):
                n = max(abs(dx), abs(dy))
                count = sum(
                    (x + dx * i // n, y + dy * i // n) in occupied for i in range(1, n)
                )
                legal = count == (1 if kind == "cannon" and (a, b) in occupied else 0)
            elif kind == "horse" and sorted([abs(dx), abs(dy)]) == [1, 2]:
                leg = (x + dx // 2, y) if abs(dx) == 2 else (x, y + dy // 2)
                legal = leg not in occupied
            elif kind == "elephant" and abs(dx) == abs(dy) == 2:
                legal = (x + dx // 2, y + dy // 2) not in occupied and (
                    b >= 5 if piece.side == "red" else b <= 4
                )
            elif kind == "advisor":
                legal = abs(dx) == abs(dy) == 1 and palace(piece.side, a, b)
            elif kind == "king":
                legal = abs(dx) + abs(dy) == 1 and palace(piece.side, a, b)
                if dx == 0 and (a, b) in occupied and occupied[a, b].kind == "king":
                    legal = not any(
                        (x, j) in occupied for j in range(min(y, b) + 1, max(y, b))
                    )
            elif kind == "pawn":
                legal = dx == 0 and dy == (-1 if piece.side == "red" else 1)
                crossed = y <= 4 if piece.side == "red" else y >= 5
                legal |= crossed and abs(dx) == 1 and dy == 0
            if legal:
                yield a, b


def apply_move(board, identity, destination):
    return tuple(
        replace(p, square=tuple(destination)) if p.id == identity else p
        for p in board
        if p.id == identity or p.square != tuple(destination)
    )


def in_check(board, side):
    king = next((p for p in board if p.side == side and p.kind == "king"), None)
    return king is None or any(
        king.square in pseudo_moves(board, p) for p in board if p.side != side
    )


def legal_moves(board, side):
    for piece in board:
        if piece.side == side:
            for destination in pseudo_moves(board, piece):
                victim = next((p for p in board if p.square == destination), None)
                # A move ends at checkmate, never by removing the opposing king.
                if victim and victim.kind == "king":
                    continue
                if not in_check(apply_move(board, piece.id, destination), side):
                    yield piece.id, destination


def mate_moves(board, side="red"):
    opponent = "black" if side == "red" else "red"
    return [
        (identity, destination)
        for identity, destination in legal_moves(board, side)
        if in_check(result := apply_move(board, identity, destination), opponent)
        and not any(legal_moves(result, opponent))
    ]
