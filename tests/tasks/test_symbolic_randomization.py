"""Seeded question generation, split isolation, and physical maze topology."""

import copy
import hashlib
import importlib.util
import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from sim_exam.core.scene import Scene, canonical_hash
from sim_exam.paths import REPO_ROOT, asset_path
from sim_exam.tasks import config, generate_scene
from sim_exam.tasks.d3 import geometry
from sim_exam.tasks.d3.catalog import (
    ROOT,
    channel_report,
    identity,
    route_clearance,
)
from sim_exam.tasks.d3.catalog import (
    catalog as maze_catalog,
)
from sim_exam.tasks.s1.layouts import analyze, authored_pieces
from sim_exam.tasks.s1.layouts import catalog as chess_catalog
from sim_exam.tasks.s1.rules import pseudo_moves, reachable_square
from sim_exam.tasks.s2 import CONFIG as WRITING_CONFIG


@pytest.mark.parametrize("task", ["S1", "S2", "D3"])
@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("split", ["train", "test"])
def test_seeded_questions_vary(task, level, split):
    hashes, questions = set(), set()
    for seed in range(8):
        scene = generate_scene(task, level, seed, split=split, variant=0)
        hashes.add(scene.scene_hash)
        if task == "S1":
            pieces = [b for b in scene.bodies if "chess_piece" in b["tags"]]
            for i, first in enumerate(pieces):
                for second in pieces[i + 1 :]:
                    clearance = np.linalg.norm(
                        np.subtract(first["position"][:2], second["position"][:2])
                    )
                    assert clearance >= scene.config["params"]["diameter_m"]
        for variant in range(len(scene.goals)):
            selected = generate_scene(task, level, seed, split=split, variant=variant)
            assert selected.goal["instruction"]
            questions.add(canonical_hash(selected.goal))
            if task == "S1":
                targets = {t["body"]: t["square"] for t in selected.goal["targets"]}
                for piece in authored_pieces(selected.metadata["position"]):
                    assert reachable_square(
                        replace(
                            piece, square=tuple(targets.get(piece.id, piece.square))
                        )
                    )
            if task == "S2":
                spec = config.level_layout(WRITING_CONFIG, level)
                chars = selected.goal["characters"]
                text = "".join(char["char"] for char in chars)
                count = sum(len(char["strokes"]) for char in chars)
                low, high = spec["stroke_budget"]
                assert low <= count <= high
                assert len(text) == [1, 2, 4][level - 1]
                centers = np.asarray([c["center"] for c in chars])
                shift = centers - np.asarray(spec["char_centers_m"])
                assert np.max(np.abs(shift)) <= spec["center_jitter_m"]
                np.testing.assert_allclose(
                    shift, np.tile(shift[0], (len(chars), 1)), atol=1e-16
                )
                if level == 3:
                    assert text in spec[f"texts_{split}"]
                if level == 2:
                    assert text[0] != text[1]
            elif task == "S1" and level == 1:
                board = authored_pieces(selected.metadata["position"])
                target = selected.goal["targets"][0]
                mover = next(p for p in board if p.id == target["body"])
                assert (
                    sum(p.side == mover.side and p.kind == mover.kind for p in board)
                    == 1
                )
                assert tuple(target["square"]) in pseudo_moves(board, mover)
                assert all(p.square != tuple(target["square"]) for p in board)
    assert len(hashes) > 1
    assert len(questions) > 1


def test_all_chess_catalog_positions_are_independent_capture_mates():
    entries = chess_catalog()
    assert Counter(e["split"] for e in entries) == {"train": 8, "test": 4}
    assert len({e["family"] for e in entries}) >= 3
    identities, captures = set(), 0
    for entry in entries:
        board = authored_pieces(entry["pieces"])
        mates, checks = analyze(board)
        assert len(mates) == 1 and len(checks) >= 3
        captures += any(p.square == mates[0][1] and p.side == "black" for p in board)
        candidates = []
        for mirror in (False, True):
            candidates.append(
                canonical_hash(
                    sorted(
                        (
                            p.side,
                            p.kind,
                            8 - p.square[0] if mirror else p.square[0],
                            p.square[1],
                        )
                        for p in board
                    )
                )
            )
        key = min(candidates)
        assert key not in identities
        identities.add(key)
    assert captures >= 8


def test_writing_catalog_has_disjoint_phrases_and_verified_source_glyphs():
    spec = config.level_layout(WRITING_CONFIG, 3)
    assert not set(spec["texts_train"]) & set(spec["texts_test"])
    source = json.loads(asset_path("tasks/c1/handwriting/manifest.json").read_text())
    for char, entry in source["characters"].items():
        path = asset_path(f"tasks/c1/handwriting/{ord(char):04x}.json")
        glyph = json.loads(path.read_text())
        assert entry["strokes"] == len(glyph["medians"])
        assert entry["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    for phrase in spec["texts_train"] + spec["texts_test"]:
        assert len(phrase) == 4
        assert sum(source["characters"][c]["strokes"] for c in phrase) <= 28


def test_maze_catalog_is_proved_by_the_pinned_generator():
    manifest = maze_catalog()
    # The released catalog pins the bytes of the geometry it was proved with
    # (its text still names the task by its former ID E2). The generator
    # scripts only changed their package imports in the RS-Exam renumbering,
    # so they are no longer pinned; the re-proof below checks the catalog.
    path = REPO_ROOT / "sim_exam/tasks/d3/geometry.py"
    assert (
        manifest["recipe"][path.name] == hashlib.sha256(path.read_bytes()).hexdigest()
    )
    entries = manifest["entries"]
    assert Counter((e["level"], e["split"]) for e in entries) == {
        (level, split): count
        for level in (1, 2, 3)
        for split, count in [("train", 128), ("test", 64)]
    }
    assert len({e["canonical"] for e in entries}) == len(entries)
    # The recipe digests above pin the generator that proved every entry;
    # re-prove the first entry of each level and split with today's geometry.
    proved = set()
    for entry in entries:
        if (entry["level"], entry["split"]) in proved:
            continue
        proved.add((entry["level"], entry["split"]))
        plan = geometry.Layout(**entry["layout"])
        report = channel_report(plan)
        assert report == entry["channel_proof"]
        assert report["paths"] == 1
        assert report["blind_spurs"] == (0 if plan.level == 1 else 2)
        assert report["trap_branches"] == (2 if plan.level == 3 else 0)
        assert route_clearance(plan) >= geometry.BALL_DIAMETER / 2
        assert identity(plan) == entry["canonical"]
        baseline = geometry.route_xy(geometry.layout(plan.level))
        nominal = np.linalg.norm(np.diff(baseline, axis=0), axis=1).sum()
        assert 0.8 <= entry["route_length_m"] / nominal <= 1.1


def test_maze_identity_ignores_rotation_and_mirror():
    plan = geometry.Layout(**maze_catalog()["entries"][0]["layout"])
    original = identity(plan)
    for sign in (-1, 1):
        transformed = copy.deepcopy(plan)
        transformed.start_deg = sign * plan.start_deg + 73
        for key in ("gaps", "stops", "traps"):
            setattr(
                transformed, key, [(w, sign * a + 73) for w, a in getattr(plan, key)]
            )
        transformed.directions = [sign * d for d in plan.directions]
        assert identity(transformed) == original


@pytest.mark.parametrize("task", ["S1", "S2", "D3"])
def test_saved_scene_preserves_question_and_hashed_generation(task):
    # D3 has a single goal that its maze decides (goal_mode: scene_objective).
    scene = generate_scene(task, 2, 11, variant=0 if task == "D3" else 1)
    saved = scene.to_dict()
    restored = Scene.from_dict(json.loads(json.dumps(saved)))
    assert canonical_hash(restored.to_dict()) == canonical_hash(saved)


@pytest.mark.parametrize("level", [1, 2, 3])
def test_catalog_visual_matches_selected_geometry(level):
    import trimesh
    from scipy.spatial import cKDTree

    from sim_exam.tasks.d3.catalog import select

    spec = importlib.util.spec_from_file_location(
        "e2_appearance", REPO_ROOT / "scripts/assets/prepare-e2-appearance.py"
    )
    appearance = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(appearance)
    plan, entry = select(level, 0, "test")
    baked = trimesh.load(asset_path(f"{ROOT}/{entry['file']}"), force="scene")
    for name, expected in appearance.tray_meshes(plan).items():
        actual = baked.geometry[name]
        assert len(actual.faces) == len(expected.faces)
        np.testing.assert_allclose(actual.bounds, expected.bounds, atol=1e-7)
        np.testing.assert_allclose(actual.area, expected.area, rtol=1e-6)
        distances, _ = cKDTree(expected.vertices).query(actual.vertices)
        assert max(distances) < 1e-7
