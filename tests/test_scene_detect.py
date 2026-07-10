"""Tests for src/scene_detect.py.

Two layers:
  - pure unit tests for the flicker-merge and force-split helpers (fast, no I/O);
  - a known-answer test against data/sample_short.mp4, which was built on purpose with
    a single hard cut at 12.0s (Loading Bay -> Dock Door) — see PLAN_DAY2.md §4.

Run with `pytest tests/` or directly with `python tests/test_scene_detect.py`.
"""
from __future__ import annotations

import pathlib
import sys

import pytest

# Make the repo root importable whether run via pytest or directly.
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.scene_detect import _force_split, _merge_short, detect_scenes, probe  # noqa: E402

SAMPLE = str(REPO_ROOT / "data" / "sample_short.mp4")
MIN_LEN = 2.0


# --------------------------- _merge_short (flicker guard) ---------------------------

@pytest.mark.parametrize(
    "name, scenes, expected",
    [
        ("interior short",     [(0, 5), (5, 5.4), (5.4, 10)], [(0, 5), (5, 10)]),
        ("leading short",      [(0, 0.5), (0.5, 5), (5, 9)],  [(0, 5), (5, 9)]),
        ("trailing short",     [(0, 5), (5, 9), (9, 9.3)],    [(0, 5), (5, 9.3)]),
        ("consecutive shorts", [(0, 0.4), (0.4, 0.8), (0.8, 6)], [(0, 6)]),
        ("all fine",           [(0, 5), (5, 10)],             [(0, 5), (5, 10)]),
        ("single short scene", [(0, 1.0)],                    [(0, 1.0)]),
    ],
)
def test_merge_short(name, scenes, expected):
    assert _merge_short(scenes, MIN_LEN) == expected


def test_merge_short_never_leaves_short_interior():
    """After merging (with >1 scene), no scene is shorter than min_len."""
    out = _merge_short([(0, 0.4), (0.4, 3), (3, 3.2), (3.2, 8)], MIN_LEN)
    assert len(out) >= 1
    assert all((e - s) >= MIN_LEN for s, e in out)


# ------------------------------ _force_split (max_len) ------------------------------

def test_force_split_no_op_when_within_limit():
    assert _force_split(0.0, 4.0, 5.0) == [(0.0, 4.0)]


def test_force_split_bounds_and_snaps_to_end():
    parts = _force_split(0.0, 24.0, 5.0)
    assert len(parts) == 5                          # ceil(24/5)
    assert all((e - s) <= 5.0 + 1e-9 for s, e in parts)
    assert parts[0][0] == 0.0
    assert parts[-1][1] == 24.0                     # last chunk snaps exactly to end
    # contiguous, no gaps/overlaps
    for (_, e0), (s1, _) in zip(parts, parts[1:]):
        assert e0 == pytest.approx(s1)


# ------------------------- known-answer test on the sample clip ---------------------

def test_known_answer_two_scenes_cut_near_12s():
    scenes = detect_scenes(SAMPLE, threshold=27.0, min_len=MIN_LEN, max_len=90.0)
    assert len(scenes) == 2, f"expected 2 scenes, got {len(scenes)}: {scenes}"
    boundary = scenes[0][1]
    assert boundary == pytest.approx(12.0, abs=1.0), f"cut at {boundary}, expected ~12s"


def test_force_split_on_real_clip_low_maxlen():
    scenes = detect_scenes(SAMPLE, threshold=27.0, min_len=MIN_LEN, max_len=5.0)
    assert len(scenes) >= 5
    assert all((e - s) <= 5.0 + 1e-6 for s, e in scenes)


def test_scenes_reconstruct_full_duration():
    """Scene coverage should reconstruct the clip's true (ffprobe) duration."""
    info = probe(SAMPLE)
    scenes = detect_scenes(SAMPLE, threshold=27.0, min_len=MIN_LEN, max_len=90.0)
    assert scenes[0][0] == pytest.approx(0.0, abs=0.05)
    assert scenes[-1][1] == pytest.approx(info.duration, abs=1.0 / info.fps)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
