"""Measured relative construction matching and separate geometry/colour credit."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from sim_exam.core.contacts import held_by
from sim_exam.core.reward import tolerance_kernel


def turnover_error(quaternion, target_quaternion, symmetries):
    """Angle between the actual and desired support faces, ignoring world yaw."""
    actual_up = Rotation.from_quat(quaternion).inv().apply([0, 0, 1])
    desired = Rotation.from_quat(target_quaternion) * Rotation.from_quat(symmetries)
    desired_up = desired.inv().apply([0, 0, 1])
    return float(np.arccos(np.clip(desired_up @ actual_up, -1, 1)).min())


def orientation_error(actual, expected, asset):
    """Rotation error modulo the piece's symmetries (axis only if round)."""
    axis = asset.get("symmetry_axis")
    if axis is not None:
        # Any spin about a round piece's axis is equivalent; flipped ends are
        # covered by its declared orientation symmetries.
        a, b = actual.apply(axis), expected.apply(axis)
        flips = len(asset.get("orientation_symmetries", [[0, 0, 0, 1]])) > 1
        cosine = abs(a @ b) if flips else a @ b
        return float(np.arccos(np.clip(cosine, -1, 1)))
    syms = Rotation.from_quat(asset.get("orientation_symmetries", [[0, 0, 0, 1]]))
    return float(np.min((actual.inv() * expected * syms).magnitude()))


def _assignment(ev, state, anchor_id, symmetry):
    goal, scene = ev.goal, ev.scene
    targets = goal["targets"]
    anchor_target = next(t for t in targets if t["body"] == goal["reference_body"])
    anchor = state["bodies"][anchor_id]
    actual_frame = Rotation.from_quat(anchor["quaternion"]) * Rotation.from_quat(
        symmetry
    )
    target_frame = Rotation.from_quat(anchor_target["quaternion"])
    candidates = [b for b in scene.bodies if "construction_piece" in b["tags"]]
    cost = np.full((len(targets), len(candidates) + len(targets)), 1000.0)
    errors = {}
    for i, t in enumerate(targets):
        expected = scene.assets[t["asset_id"]]
        expected_p = target_frame.inv().apply(
            np.array(t["position"]) - anchor_target["position"]
        )
        expected_r = target_frame.inv() * Rotation.from_quat(t["quaternion"])
        for j, b in enumerate(candidates):
            asset = scene.assets[b["asset_id"]]
            if asset["shape_name"] != expected["shape_name"] or not np.allclose(
                asset["size"], expected["size"], atol=1e-6
            ):
                continue
            actual = state["bodies"][b["id"]]
            p = actual_frame.inv().apply(
                np.array(actual["position"]) - anchor["position"]
            )
            r = actual_frame.inv() * Rotation.from_quat(actual["quaternion"])
            angle = orientation_error(r, expected_r, expected)
            position = float(np.linalg.norm(p - expected_p))
            same_color = asset["color_name"] == expected["color_name"]
            errors[i, j] = {
                "body": b["id"],
                "position": position,
                "angle": float(angle),
                "color": same_color,
            }
            fitted = (
                position <= ev.tolerance["position_m"]
                and angle <= ev.tolerance["rotation_rad"]
            )
            # Preserve already-correct slots when the remaining pieces are
            # still scattered. Their large travel distances must not displace
            # an exact match onto another interchangeable slot.
            credit = (1 + int(same_color)) if fitted else 0
            cost[i, j] = 20 - 5 * credit + min(1, position + 0.05 * angle)
    rows, columns = linear_sum_assignment(cost)
    return {int(i): errors.get((int(i), int(j))) for i, j in zip(rows, columns)}


def assignment(ev, state):
    key = (id(state), state.get("time"))
    cache = getattr(ev, "_construction_match_cache", None)
    if cache is not None and cache[0] == key:
        return cache[1]
    expected = next(
        t for t in ev.goal["targets"] if t["body"] == ev.goal["reference_body"]
    )
    asset = ev.scene.assets[expected["asset_id"]]
    anchors = [
        b["id"]
        for b in ev.scene.bodies
        if "construction_piece" in b["tags"]
        and ev.scene.assets[b["asset_id"]]["shape_name"] == asset["shape_name"]
        and np.allclose(
            ev.scene.assets[b["asset_id"]]["size"], asset["size"], atol=1e-6
        )
    ]
    alternatives = []
    for body in anchors:
        initial = next(b for b in ev.scene.bodies if b["id"] == body)
        moved = np.linalg.norm(
            np.asarray(state["bodies"][body]["position"]) - initial["position"]
        )
        # Ignore an untouched reference/distractor alone. Once other pieces form
        # a construction around it, building at its original position is valid.
        anchor_asset = ev.scene.assets[initial["asset_id"]]
        for symmetry in anchor_asset.get("orientation_symmetries", [[0, 0, 0, 1]]):
            matches = _assignment(ev, state, body, symmetry)
            fitted = [
                m
                for m in matches.values()
                if m
                and m["position"] <= ev.tolerance["position_m"]
                and m["angle"] <= ev.tolerance["rotation_rad"]
            ]
            if moved < 0.02 and len(fitted) < 2:
                continue
            frame = Rotation.from_quat(
                state["bodies"][body]["quaternion"]
            ) * Rotation.from_quat(symmetry)
            reference = Rotation.from_quat(expected["quaternion"])
            # A symmetric build (e.g. two identical walls) also fits its
            # mirror frame; prefer the frame whose bottom bricks stand on
            # their printed footprints. Off the mat, all frames tie here.
            off_mat = sum(
                1
                for i, m in matches.items()
                if m and not on_base_mat(ev, state, i, m["body"])
            )
            rank = (
                off_mat,
                -sum(1 + int(m["color"]) for m in fitted),
                round(sum(m["position"] + 0.05 * m["angle"] for m in fitted), 6),
                (frame * reference.inv()).magnitude(),
                sum(
                    min(0.1, m["position"] + 0.05 * m["angle"]) if m else 0.1
                    for m in matches.values()
                ),
            )
            alternatives.append((rank, matches))
    result = (
        min(alternatives, key=lambda item: item[0])[1]
        if alternatives
        else dict.fromkeys(range(len(ev.goal["targets"])))
    )
    ev._construction_match_cache = (key, result)
    return result


def on_base_mat(ev, state, target, body):
    """Bottom-layer bricks must sit on their printed footprint (world XY)."""
    spec = ev.goal["targets"][target]
    tolerance = ev.goal["base_mat_tolerance_m"]
    if spec["supports"]:
        return True
    actual = np.asarray(state["bodies"][body]["position"][:2])
    return bool(np.linalg.norm(actual - spec["position"][:2]) <= tolerance)


def placed(ev, state, target, color=False):
    match = assignment(ev, state).get(target)
    if not match or held_by(match["body"], state) is not None:
        return False
    return (
        on_base_mat(ev, state, target, match["body"])
        and match["position"] <= ev.tolerance["position_m"]
        and match["angle"] <= ev.tolerance["rotation_rad"]
        and (not color or match["color"])
    )


def quality(ev, state):
    if not state:
        return 0.0, {}
    matches = assignment(ev, state)
    values = [
        tolerance_kernel(m["position"] + 0.05 * m["angle"], ev.tolerance["position_m"])
        if m
        else 0.0
        for m in matches.values()
    ]
    mismatch = sum(bool(m and not m["color"]) for m in matches.values())
    parts = {}
    for i, target in enumerate(ev.goal["targets"]):
        parts.setdefault(target["semantic_part"], []).append(i)
    completed = {
        part: all(placed(ev, state, i, color=True) for i in ids)
        for part, ids in parts.items()
    }
    turned = []
    required = set(ev.goal.get("turnover_bodies", []))
    for target in ev.goal["targets"]:
        if target["body"] in required:
            asset = ev.scene.assets[target["asset_id"]]
            turned.append(
                bool(
                    turnover_error(
                        state["bodies"][target["body"]]["quaternion"],
                        target["quaternion"],
                        asset.get("orientation_symmetries", [[0, 0, 0, 1]]),
                    )
                    <= ev.tolerance["rotation_rad"]
                )
            )
    return float(np.mean(values)), {
        "color_mismatches": mismatch,
        "matches": matches,
        "semantic_parts": completed,
        "semantic_part_completion_rate": sum(completed.values()) / len(completed),
        "turnover_required_count": len(turned),
        "turnover_completed_count": sum(turned),
        "turnover_success_rate": sum(turned) / len(turned) if turned else 1.0,
    }


def stable(ev, state, duration=2.0):
    matches = assignment(ev, state)
    if not all(m and placed(ev, state, i) for i, m in matches.items()):
        return False
    return ev.stable(
        [m["body"] for m in matches.values()], duration, state, released=True
    )


def complete(ev, state):
    return all(
        placed(ev, state, i, color=True) for i in range(len(ev.goal["targets"]))
    ) and stable(ev, state)
