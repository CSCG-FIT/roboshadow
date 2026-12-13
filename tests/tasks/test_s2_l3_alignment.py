"""S2 L3 scores each copied character after fitting a shift and scale (CPU-safe)."""

from types import SimpleNamespace

import numpy as np
import pytest

from sim_exam.tasks import generate_scene
from sim_exam.tasks.s2 import brush as brush_module
from sim_exam.tasks.s2.brush import Brush, raster, transform_strokes


def copied(scene, scale, shift):
    return [
        transform_strokes(char["strokes"], char["center"], scale, np.asarray(shift))
        for char in scene.goal["characters"]
    ]


def score(scene, chars):
    strokes = [stroke for char in chars for stroke in char]
    brush = Brush(scene)
    brush.segments = strokes
    brush.targets = [
        raster([stroke], 0.002)
        for char in scene.goal["characters"]
        for stroke in char["strokes"]
    ]
    opacity = raster(strokes, 0.004).astype(np.float32)
    brush.simulation = SimpleNamespace(opacity_numpy=lambda: opacity, device="cpu")
    brush._score()
    return brush.snapshot()


def passes(result):
    return all(c >= 0.8 for c in result["stroke_coverage"]) and all(
        e <= 0.2 for e in result["stroke_excess"]
    )


def test_l3_glyph_written_a_few_millimetres_off_and_larger_still_passes(monkeypatch):
    scene = generate_scene("S2", 3, 0, variant=0)
    chars = copied(scene, 1.08, [0.004, -0.003])
    result = score(scene, chars)
    assert passes(result)
    assert min(result["char_quality"]) > 0.95
    assert result["stroke_order_tau"] == [1.0] * len(chars)
    for fit in result["char_alignment"]:
        assert fit["scale"] == pytest.approx(1.08, abs=0.02)
        assert fit["shift_m"] == pytest.approx([0.004, -0.003], abs=0.001)
    # The same ink scored against the printed position fails stroke by stroke.
    monkeypatch.setattr(brush_module, "ALIGN_LEVELS", ())
    assert not passes(score(scene, chars))


def test_l3_exact_copy_keeps_identity_fit():
    scene = generate_scene("S2", 3, 0, variant=0)
    result = score(scene, copied(scene, 1.0, [0, 0]))
    assert passes(result)
    for fit in result["char_alignment"]:
        assert fit["scale"] == pytest.approx(1.0, abs=0.013)
        assert fit["shift_m"] == pytest.approx([0, 0], abs=0.0006)


def test_l3_alignment_is_bounded():
    scene = generate_scene("S2", 3, 0, variant=0)
    assert not passes(score(scene, copied(scene, 1.0, [0.02, 0])))
    assert not passes(score(scene, copied(scene, 0.7, [0, 0])))


def test_l3_alignment_does_not_turn_another_text_into_the_goal():
    from sim_exam.tasks.s2 import characters

    scene = generate_scene("S2", 3, 0, variant=0)
    goal = scene.goal["characters"]
    # 一二三十 (one, two, three, ten) or 大上下土 (big, up, down, earth).
    text = "一二三十" if "".join(c["char"] for c in goal) != "一二三十" else "大上下土"
    other = characters(text, goal[0]["side_m"], [c["center"] for c in goal])
    result = score(scene, [c["strokes"] for c in other])
    assert not passes(result)


@pytest.mark.parametrize("level", [1, 2])
def test_tracing_levels_are_not_aligned(level):
    scene = generate_scene("S2", level, 0, variant=0)
    # Beyond the L1 (5 mm) and L2 (3.5 mm) tolerance of the printed strokes.
    result = score(scene, copied(scene, 1.0, [0.007, 0]))
    assert result["char_alignment"] == []
    assert not passes(result)
