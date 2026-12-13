"""V3 S1: physical disk moves, diagram reconstruction and verified mate-in-one."""

from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.contacts import held_by
from sim_exam.core.reward import tolerance_kernel
from sim_exam.core.scene import Checkpoint, Scene, add_body, primitive_asset
from sim_exam.core.station import TABLE_TOP_Z, add_station, reference_view
from sim_exam.core.station_appearance import visual_asset
from sim_exam.tasks import config
from sim_exam.tasks.common.randomization import record, stream
from sim_exam.tasks.s1.geometry import (
    board_rotation,
    grid_lines,
    in_tray,
    nearest_square,
    point,
    tilt,
    tray_position,
)
from sim_exam.tasks.s1.layouts import (
    reconstruction,
    single_move,
    tactical_puzzle,
)
from sim_exam.tasks.s1.rules import Piece, apply_move, mate_moves
from sim_exam.tasks.s1.visuals import apply_visual, piece_collision

CONFIG = config.load(__file__)
STILL_S = 1.0
"""A released piece counts once it has stayed still this long (also in prompts)."""
FLAT_RAD = 0.15
"""A piece lies flat while its axis is tilted less than this."""


def placed(ev, state, target):
    t = ev.goal["targets"][target]
    b = state["bodies"][t["body"]]
    return (
        np.linalg.norm(np.subtract(t["position"], b["position"]))
        <= ev.tolerance["position_m"]
        and tilt(b["quaternion"]) < FLAT_RAD
        and held_by(t["body"], state) is None
        and ev.stable([t["body"]], STILL_S, state, released=True)
    )


def resting_pieces(ev, state):
    """Pieces the move leaves on their points; None when no mate matches (L3)."""
    moved = {t["body"] for t in ev.goal["targets"]}
    if ev.scene.level == 3:
        solution = matching_mate(ev, state)
        if solution is None:
            return None
        moved = set(solution)
    return [
        b["id"]
        for b in ev.scene.bodies
        if "chess_piece" in b["tags"] and b["id"] not in moved
    ]


def disturbance(ev, state, identity):
    """Peak horizontal offset (m) and tilt (rad) of a piece, including now."""
    tracking = state.get("mechanisms", {}).get("chess", {})
    start = next(b for b in ev.scene.bodies if b["id"] == identity)["position"]
    b = state["bodies"][identity]
    offset = float(np.linalg.norm(np.subtract(b["position"], start)[:2]))
    return (
        max(tracking.get("maximum_initial_offset_m", {}).get(identity, 0.0), offset),
        max(
            tracking.get("maximum_tilt_rad", {}).get(identity, 0.0),
            tilt(b["quaternion"]),
        ),
    )


def undisturbed(ev, state):
    """No resting piece was knocked over, pushed off its point or left tilted.

    A brush that leaves the piece on its point only lowers Q (``brushed``).
    """
    tracking = state.get("mechanisms", {}).get("chess", {})
    if ev.scene.level == 2 and tracking.get("dislodged_after_placement", []):
        return False
    pieces = resting_pieces(ev, state)
    if pieces is None:
        return False
    p = ev.scene.config["params"]
    for identity in pieces:
        offset, peak_tilt = disturbance(ev, state, identity)
        if (
            offset > ev.tolerance["position_m"]
            or peak_tilt > np.radians(p["knock_over_tilt_deg"])
            or tilt(state["bodies"][identity]["quaternion"]) > FLAT_RAD
            or held_by(identity, state) is not None
        ):
            return False
    return True


def brushed(ev, state):
    """Pieces that should stay put but were touched by the robot or nudged."""
    tracking = state.get("mechanisms", {}).get("chess", {})
    pieces = resting_pieces(ev, state) or []
    contacted = set(tracking.get("robot_contacted_pieces", []))
    limit = ev.scene.config["params"]["brush_offset_m"]
    result = {
        identity
        for identity in pieces
        if identity in contacted or disturbance(ev, state, identity)[0] > limit
    }
    return sorted(result | set(tracking.get("contacted_after_placement", [])))


def chess_mechanisms(scene):
    from sim_exam.tasks.s1.tracking import ChessTracking

    return [ChessTracking(scene)]


def grasp_mating_piece(ev, state):
    return any(
        held_by(identity, state) is not None
        for identity, _ in ev.scene.metadata["mate_solutions"]
    )


def matching_mate(ev, state):
    source = tuple(
        Piece(p["id"], p["side"], p["kind"], tuple(p["square"]))
        for p in ev.scene.metadata["position"]
    )
    tau = ev.tolerance["position_m"]
    measured = {}
    removed = set()
    for piece in source:
        b = state["bodies"][piece.id]
        if held_by(piece.id, state) is not None:
            return None
        if tilt(b["quaternion"]) > FLAT_RAD:
            return None
        square, error = nearest_square(ev.scene.config, b["position"])
        if error <= tau:
            measured[piece.id] = square
        elif in_tray(ev.scene.config, b["position"], tau):
            removed.add(piece.id)
        else:
            return None
    if len(set(measured.values())) != len(measured):
        return None
    for identity, destination in mate_moves(source):
        expected = apply_move(source, identity, destination)
        captured = {piece.id for piece in source} - {piece.id for piece in expected}
        if {
            piece.id: piece.square for piece in expected
        } == measured and captured == removed:
            if ev.stable([piece.id for piece in source], STILL_S, state, released=True):
                return {identity, *captured}
    return None


def is_mate(ev, state):
    return matching_mate(ev, state) is not None


def captured_removed(ev, state):
    moved = matching_mate(ev, state)
    return moved is not None and any(
        in_tray(
            ev.scene.config,
            state["bodies"][identity]["position"],
            ev.tolerance["position_m"],
        )
        for identity in moved
    )


def quality(ev, state):
    if ev.scene.level == 3:
        verified = is_mate(ev, state)
        base, info = float(verified), {"verified_mate": verified}
    else:
        errors = [
            float(
                np.linalg.norm(
                    np.subtract(state["bodies"][t["body"]]["position"], t["position"])
                )
            )
            for t in ev.goal["targets"]
        ]
        base = float(
            np.mean([tolerance_kernel(e, ev.tolerance["position_m"]) for e in errors])
        )
        info = {"point_offset_m": errors}
    touched = brushed(ev, state)
    cost = ev.scene.config["params"]["brush_quality_cost"] * len(touched)
    return max(0.0, base - cost), {**info, "brushed_pieces": touched}


def red_piece_name(layout, kind):
    """Instruction name of a red piece, quoting the glyph printed on it."""
    entry = layout["red_piece_names"].get(kind)
    return f'red {entry["name"]} marked "{entry["glyph"]}"' if entry else "red piece"


def build(level_config, seed, split, rng):
    scene = Scene(
        "S1", level_config["level"], seed, split, level_config["name"], level_config
    )
    layout = config.level_layout(CONFIG, scene.level)
    add_station(scene)
    p = level_config["params"]
    board = primitive_asset(
        "xiangqi_board",
        [p["board_size_m"], p["board_size_m"], p["board_thickness_m"]],
        "#d1b784",
    )
    apply_visual(board, "board-full")
    add_body(
        scene,
        "board",
        board,
        [p["board_center_x"], 0, TABLE_TOP_Z + p["board_thickness_m"] / 2],
        static=True,
        quaternion=board_rotation(level_config).as_quat().tolist(),
    )
    tray_size = p["tray_size_xy"]
    tray = visual_asset(
        primitive_asset("piece_box", [*tray_size, 0.005], "#ab8457"),
        "piece_tray-wood-v1",
    )
    scale = [tray_size[0] / 0.18, tray_size[1] / 0.12, 1]
    tray["visual"][0]["scale"] = scale
    if layout["tray_walls"]:
        for axis in (0, 1):
            for sign in (-1, 1):
                size = [0.18, 0.112, 0.013] if axis == 0 else [0.18, 0.004, 0.013]
                size[axis] = 0.004
                offset = [0, 0, 0.006]
                offset[axis] = sign * ((0.09 if axis == 0 else 0.06) - 0.002)
                tray["collision"].append(
                    {
                        "shape": "box",
                        "size": (np.asarray(size) * scale).tolist(),
                        "position": (np.asarray(offset) * scale).tolist(),
                    }
                )
    add_body(
        scene,
        "piece_box",
        tray,
        [*p["tray_center_xy"], TABLE_TOP_Z + 0.0025],
        static=True,
    )
    puzzle_info = {}
    if scene.level == 1:
        pieces, variants = single_move(seed)
    elif scene.level == 2:
        pieces, variants = reconstruction(seed)
    else:
        pieces, mates, puzzle_info = tactical_puzzle(seed, split)
        variants = [[mates[0]]]
    record(scene, position=[asdict(piece) for piece in pieces], puzzle=puzzle_info)
    rng = stream(seed, "S1", level_config["level"], "tray")
    movable = {identity for identity, _ in variants[0]}
    pitch = layout.get("tray_staging_pitch_m")
    staging = list(rng.permutation(6)) if pitch else []
    staged_count = 0
    for i, piece in enumerate(pieces):
        asset = primitive_asset(
            piece.id,
            [p["diameter_m"]] * 2 + [p["height_m"]],
            "#ceae73" if split == "test" else "#bd975e",
            shape="cylinder",
            mass=0.018,
            pool=split,
            friction=0.85,
            contact_dimension=4,
            torsional_friction=0.003,
            grasp_preload_n=1.5,
            grasp_tilts_deg=[20, 35, 0, 15, 50, 65],
            grasp_directions=[
                [float(np.cos(angle)), float(np.sin(angle)), 0]
                for angle in np.linspace(0, np.pi, 12, endpoint=False)
            ],
            symmetry_axis=[0, 0, 1],
            orientation_symmetries=Rotation.from_euler(
                "z", [[0], [90], [180], [270]], degrees=True
            )
            .as_quat()
            .tolist(),
            semantic={"side": piece.side, "kind": piece.kind},
        )
        apply_visual(asset, f"{piece.side}-{piece.kind}")
        asset["collision"] = [
            piece_collision(f"{piece.side}-{piece.kind}", asset["size"])
        ]
        pos = point(level_config, piece.square)
        if pitch and piece.id in movable:
            slot = staging[staged_count]
            staged_count += 1
            pos = [
                p["tray_center_xy"][0] + (slot % 3 - 1) * pitch,
                p["tray_center_xy"][1] + (slot // 3 - 0.5) * pitch,
                tray_position(level_config)[2],
            ]
        add_body(
            scene,
            piece.id,
            asset,
            pos,
            quaternion=board_rotation(level_config).as_quat().tolist(),
            tags=("chess_piece",),
        )
    for v, moves in enumerate(variants):
        if scene.level == 3:
            victim = next(
                (piece for piece in pieces if piece.square == moves[0][1]), None
            )
        else:
            victim = None
        targets = [
            {
                "body": identity,
                "asset_id": identity,
                "position": point(level_config, square),
                "quaternion": board_rotation(level_config).as_quat().tolist(),
                "square": list(square),
            }
            for identity, square in moves
        ]
        if victim is not None:
            targets.append(
                {
                    "body": victim.id,
                    "asset_id": victim.id,
                    "position": tray_position(level_config),
                    "quaternion": [0, 0, 0, 1],
                    "captured": True,
                }
            )
        cps = [
            Checkpoint(
                f"piece_{i}",
                0.9 / len(targets),
                "chess_placed",
                {"target": i},
                terminal_only=True,
            )
            for i in range(len(targets))
        ]
        if scene.level == 1:
            cps = [
                Checkpoint("grasp_piece", 0.25, "held", {"body": targets[0]["body"]}),
                Checkpoint(
                    "piece_at_target",
                    0.65,
                    "chess_placed",
                    {"target": 0},
                    requires=["grasp_piece"],
                    terminal_only=True,
                ),
            ]
        elif scene.level == 3:
            cps = [
                Checkpoint("grasp_correct_piece", 0.2, "chess_grasp_mating", {}),
                Checkpoint(
                    "move_is_mate",
                    0.55 if victim else 0.7,
                    "chess_mate",
                    {},
                    terminal_only=True,
                ),
            ]
        if victim is not None:
            cps.append(
                Checkpoint(
                    "captured_removed",
                    0.15,
                    "chess_captured_removed",
                    {},
                    terminal_only=True,
                )
            )
        # Leaving the other pieces alone counts only once the move is made.
        cps.append(
            Checkpoint(
                "others_undisturbed",
                0.1,
                "chess_undisturbed",
                {},
                requires=[
                    c.id for c in cps if c.predicate in ("chess_placed", "chess_mate")
                ],
                terminal_only=True,
            )
        )
        view_layout = layout["reference_view"]
        view = {
            **reference_view(
                target=(p["board_center_x"], 0, 0),
                eye=(p["board_center_x"], 0, view_layout["eye_height_m"]),
            ),
            "diagram": True,
            "orthographic_width": view_layout["width_m"],
        }
        scene.goals.append(
            {
                "id": f"diagram_{v}",
                "instruction": layout["instruction"].format(
                    piece=red_piece_name(layout, pieces[0].kind),
                    file=moves[0][1][0] + 1,
                    rank=moves[0][1][1] + 1,
                    files=len(p["board_file_positions_m"]),
                    ranks=len(p["board_rank_positions_m"]),
                    count=len(moves),
                    preset_count=len(pieces) - len(moves),
                    tolerance_mm=1000 * level_config["tolerance"]["position_m"],
                    still_s=STILL_S,
                ),
                "targets": targets,
                "reference_objects": [
                    {
                        "body": b["id"],
                        "asset_id": b["asset_id"],
                        "position": b["position"],
                        "quaternion": b["quaternion"],
                    }
                    for b in scene.bodies
                    if b["id"] == "board"
                    or (
                        "chess_piece" in b["tags"]
                        and b["id"] not in {t["body"] for t in targets}
                    )
                ]
                + targets,
                "checkpoints": [asdict(c) for c in cps],
                # Brushes only lower Q; every hard requirement is a checkpoint.
                "quality": {"metric": "chess_quality", "pass": 0},
                **(
                    {
                        "success_conditions": [
                            {"predicate": "chess_undisturbed", "args": {}}
                        ]
                    }
                    if scene.level == 1
                    else {}
                ),
                "views": [view],
            }
        )
    if scene.level == 3:
        # Mate is a reasoning task: the reference shows the INITIAL position,
        # never a solved-board image that leaks one of the winning moves.
        initial_diagram = [
            {
                "body": b["id"],
                "asset_id": b["asset_id"],
                "position": b["position"],
                "quaternion": b["quaternion"],
            }
            for b in scene.bodies
            if b["id"] == "board" or "chess_piece" in b["tags"]
        ]
        for goal in scene.goals:
            goal["reference_objects"] = initial_diagram
            goal["targets"] = []
            goal["rule_objective"] = "legal_mate_in_one"
            goal["id"] = "mate_in_one"
    scene.metadata.update(
        position=[asdict(piece) for piece in pieces],
        puzzle_analysis=puzzle_info,
        layout_revision="rotated-full-board-v1",
        chess_geometry="piece collision is the convex hull of its rendered mesh; grid is visual only",
        asset_limitations="Full supplied board mesh with continuous photographed wood PBR, redrawn grid and original river ink; pieces retain their original artwork. Physical square coordinates follow the original grid. Station material restoration is a visual approximation, not a scan.",
        mate_solutions=[list(m) for m in mate_moves(pieces)]
        if scene.level == 3
        else [],
    )
    return scene


def finalize_scene(scene):
    from sim_exam.tasks.common.drawings import view
    from sim_exam.tasks.s1.cards import add_cards, diagram

    if scene.level == 2:
        add_cards(scene, config.level_layout(CONFIG, scene.level)["goal_card"])
    else:
        for goal in scene.goals:
            # The rule goal deliberately has no target poses: diagram() then
            # renders only its unsolved initial board, with real piece faces.
            goal["views"] = [view(diagram(scene, goal), "chess_diagram")]
    return scene


TASK = config.definition(
    CONFIG,
    # The board's grid lines follow from its size and centre (geometry.py).
    derive=lambda level, params: grid_lines(params),
    build=build,
    finalize_scene=finalize_scene,
    mechanisms=chess_mechanisms,
    predicates={
        "chess_placed": placed,
        "chess_grasp_mating": grasp_mating_piece,
        "chess_captured_removed": captured_removed,
        "chess_undisturbed": undisturbed,
        "chess_mate": is_mate,
    },
    metrics={"chess_quality": quality},
)
