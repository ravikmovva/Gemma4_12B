"""Tests for src/caption_scenes.py (Day 3, tasks 1-6).

Covers `sample_frames_in_scene` (real I/O against data/sample_short.mp4),
`pick_frame_count` (pure), `caption_scene`, `caption_video`, `build_captions_doc`, and
`load_scenes_json`. All of these are exercised with a fake Gemma client (monkeypatched
in for `caption_video`) so the suite doesn't require Ollama / the model to be running.

Run with `pytest tests/` or directly with `python tests/test_caption_scenes.py`.
"""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.caption_scenes import (  # noqa: E402
    build_captions_doc,
    caption_scene,
    caption_video,
    load_config,
    load_scenes_json,
    pick_frame_count,
    sample_frames_in_scene,
)
from src.llm_client import GemmaClient  # noqa: E402
from src.scene_detect import detect_scenes, probe  # noqa: E402

SAMPLE = str(REPO_ROOT / "data" / "sample_short.mp4")
CONFIG_PATH = str(REPO_ROOT / "config" / "default.yaml")


# ----------------------------- sample_frames_in_scene --------------------------------

def test_sample_frames_in_scene_returns_n_frames_that_exist():
    frames = sample_frames_in_scene(SAMPLE, 0.0, 12.0, 4)
    assert len(frames) == 4
    for f in frames:
        p = pathlib.Path(f)
        assert p.is_file()
        assert p.stat().st_size > 0


def test_sample_frames_in_scene_positions_are_in_order_within_span():
    start, end, n = 12.0, 24.0, 3
    frames = sample_frames_in_scene(SAMPLE, start, end, n)
    assert len(frames) == n
    # filenames encode their target timestamp as f{i:02d}_{t:.2f}s.jpg; recover and check order.
    times = [float(pathlib.Path(f).stem.split("_")[1].rstrip("s")) for f in frames]
    assert times == sorted(times)
    assert all(start <= t < end for t in times)


def test_sample_frames_in_scene_rejects_bad_args():
    with pytest.raises(ValueError):
        sample_frames_in_scene(SAMPLE, 0.0, 12.0, 0)
    with pytest.raises(ValueError):
        sample_frames_in_scene(SAMPLE, 12.0, 12.0, 2)  # empty span


# --------------------------------- pick_frame_count -----------------------------------

@pytest.mark.parametrize(
    "frames_per_scene, max_frames_per_scene, expected",
    [
        (4, 8, 4),   # default fits under the cap
        (10, 8, 8),  # over-budget request clamps to the hard cap
        (1, 8, 1),
        (8, 8, 8),   # exactly at the cap
    ],
)
def test_pick_frame_count(frames_per_scene, max_frames_per_scene, expected):
    assert pick_frame_count(frames_per_scene, max_frames_per_scene) == expected


def test_pick_frame_count_rejects_non_positive():
    with pytest.raises(ValueError):
        pick_frame_count(0, 8)
    with pytest.raises(ValueError):
        pick_frame_count(4, 0)


# ----------------------------------- caption_scene ------------------------------------

class _FakeClient:
    """Records the call instead of hitting Ollama, so this test needs no running model."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], str]] = []

    def caption(self, image_paths, prompt) -> str:
        self.calls.append((list(image_paths), prompt))
        return "a fake caption"


def test_caption_scene_delegates_to_client():
    client = _FakeClient()
    frames = ["a.jpg", "b.jpg"]
    prompt = "describe what happens across these frames"
    result = caption_scene(client, frames, prompt)
    assert result == "a fake caption"
    assert client.calls == [(frames, prompt)]


# ------------------------------------ caption_video ------------------------------------

class _FakeGemmaClient:
    """Stand-in for GemmaClient (constructor-compatible) so caption_video tests don't
    need Ollama running."""

    def __init__(self, model=None, host=None, temperature=None, num_ctx=None) -> None:
        self.model = model

    def caption(self, image_paths, prompt) -> str:
        return f"[{self.model}] caption for {len(image_paths)} frames: {prompt}"


CFG = {
    "model": {"name": "fake", "host": "http://fake", "temperature": 0.0, "num_ctx": 100},
    "caption": {"frames_per_scene": 2, "max_frames_per_scene": 4, "prompt": "describe"},
}


def test_caption_video_with_given_scenes(monkeypatch):
    monkeypatch.setattr("src.caption_scenes.GemmaClient", _FakeGemmaClient)
    scenes = [(0.0, 12.0), (12.0, 24.0)]
    records = caption_video(SAMPLE, CFG, scenes=scenes)

    assert [r["index"] for r in records] == [0, 1]
    assert (records[0]["start_sec"], records[0]["end_sec"]) == (0.0, 12.0)
    assert (records[1]["start_sec"], records[1]["end_sec"]) == (12.0, 24.0)
    assert all(r["caption"].startswith("[fake] caption for 2 frames") for r in records)
    assert records[0]["start_tc"] == "00:00:00.000"
    assert records[1]["end_tc"] == "00:00:24.000"


def test_caption_video_detects_scenes_when_none_given(monkeypatch):
    monkeypatch.setattr("src.caption_scenes.GemmaClient", _FakeGemmaClient)
    records = caption_video(SAMPLE, CFG)
    assert len(records) == 2  # known-answer clip: one hard cut near 12s


# --------------------------------- build_captions_doc ----------------------------------

def test_build_captions_doc_shape():
    info = probe(SAMPLE)
    records = [{
        "index": 0, "start_sec": 0.0, "end_sec": 12.0,
        "start_tc": "00:00:00.000", "end_tc": "00:00:12.000", "caption": "c",
    }]
    doc = build_captions_doc(SAMPLE, info, records)
    assert doc["video"] == SAMPLE
    assert doc["duration_sec"] == pytest.approx(info.duration, abs=1e-3)
    assert doc["scene_count"] == 1
    assert doc["captions"] == records


# ----------------------------------- load_scenes_json -----------------------------------

def test_load_scenes_json_roundtrip(tmp_path):
    doc = {"scenes": [
        {"index": 0, "start_sec": 0.0, "end_sec": 12.0},
        {"index": 1, "start_sec": 12.0, "end_sec": 24.0},
    ]}
    p = tmp_path / "scenes.json"
    p.write_text(json.dumps(doc))
    assert load_scenes_json(str(p)) == [(0.0, 12.0), (12.0, 24.0)]


# ------------------------- known-answer test (real model, PLAN_DAY3.md §4) -------------

def _model_available() -> bool:
    try:
        return GemmaClient().is_available()
    except Exception:
        return False


@pytest.mark.skipif(not _model_available(), reason="Ollama / gemma4:12b not reachable locally")
def test_known_answer_two_scenes_distinct_captions_real_model():
    """data/sample_short.mp4 is two scenes: Loading Bay (0-12s) and Dock Door (12-24s).

    Runs the real local pipeline end-to-end (no mocks) and checks the PLAN_DAY3.md §4
    acceptance bar: exactly 2 captions, correct scene timecodes, and captions that are
    clearly different from each other — proof frames were sampled per-scene rather than
    averaged into one global blur.

    Pins temperature to 0.0 (greedy decoding), overriding config's default 0.2: at 0.2 the
    exact wording is non-deterministic enough that this failed ~1 run in 5 on plausible
    paraphrases (e.g. "yellow rectangle" instead of "door") — a known-answer regression test
    needs to be reproducible, so we trade the config's default sampling temperature for
    determinism here rather than chasing every paraphrase with a longer keyword list.
    """
    cfg = load_config(CONFIG_PATH)
    cfg = {**cfg, "model": {**cfg["model"], "temperature": 0.0}}
    scenes = detect_scenes(SAMPLE, threshold=27.0, min_len=2.0, max_len=90.0)
    assert len(scenes) == 2, f"expected the known 2-scene cut, got {scenes}"

    records = caption_video(SAMPLE, cfg, scenes=scenes)

    assert len(records) == 2
    assert (records[0]["start_sec"], records[0]["end_sec"]) == (0.0, pytest.approx(12.0, abs=1.0))
    assert records[0]["start_tc"] == "00:00:00.000"
    assert records[1]["end_tc"] == "00:00:24.000"

    cap0, cap1 = records[0]["caption"].strip(), records[1]["caption"].strip()
    assert cap0 and cap1, "both scenes must produce a non-empty caption"
    assert cap0.lower() != cap1.lower()
    # Scene 0 has the truck; scene 1 has the dock's yellow rectangle (variously described
    # across runs as a "door", "crate", "box", or just "rectangle") — content should diverge
    # accordingly. "truck" has been consistent across every observed run; scene 1's wording
    # varies more with model sampling, so match on the shape family rather than one word.
    assert "truck" in cap0.lower(), f"scene-0 caption missing expected content: {cap0!r}"
    scene1_terms = ("door", "crate", "box", "rectangle")
    assert any(t in cap1.lower() for t in scene1_terms), \
        f"scene-1 caption missing expected content ({scene1_terms}): {cap1!r}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
