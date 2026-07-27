"""Tests for src/caption_scenes.py (Day 3/4).

Covers frame sampling, dense prompt building, event JSON parsing/validation, and the
caption_video loop (with a fake Gemma client so the suite doesn't require Ollama).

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
    build_dense_prompt,
    caption_scene_dense,
    caption_video,
    format_frame_timestamps,
    load_config,
    load_scenes_json,
    merge_events,
    parse_events,
    pick_frame_count,
    sample_frames_in_scene,
    validate_scene_record,
)
from src.llm_client import GemmaClient  # noqa: E402
from src.scene_detect import detect_scenes, probe  # noqa: E402

SAMPLE = str(REPO_ROOT / "data" / "sample_short.mp4")
CONFIG_PATH = str(REPO_ROOT / "config" / "default.yaml")

DENSE_TEMPLATE = (
    "Scene {scene_start}s-{scene_end}s. Frames: {frame_timestamps}. "
    "Return JSON events with absolute video seconds."
)


# ----------------------------- sample_frames_in_scene --------------------------------

def test_sample_frames_in_scene_returns_path_timestamp_pairs():
    frames = sample_frames_in_scene(SAMPLE, 0.0, 12.0, 4)
    assert len(frames) == 4
    for path, t in frames:
        p = pathlib.Path(path)
        assert p.is_file()
        assert p.stat().st_size > 0
        assert 0.0 <= t < 12.0


def test_sample_frames_in_scene_timestamps_are_in_order_within_span():
    start, end, n = 12.0, 24.0, 3
    frames = sample_frames_in_scene(SAMPLE, start, end, n)
    assert len(frames) == n
    times = [t for _, t in frames]
    assert times == sorted(times)
    assert all(start <= t < end for t in times)


def test_sample_frames_in_scene_rejects_bad_args():
    with pytest.raises(ValueError):
        sample_frames_in_scene(SAMPLE, 0.0, 12.0, 0)
    with pytest.raises(ValueError):
        sample_frames_in_scene(SAMPLE, 12.0, 12.0, 2)


# ------------------------ Day 4 prompt + parse_events --------------------------------

def test_format_frame_timestamps_lists_absolute_seconds():
    samples = [("a.jpg", 1.5), ("b.jpg", 4.25)]
    assert format_frame_timestamps(samples) == "Frame 0 = 1.50s, Frame 1 = 4.25s"


def test_build_dense_prompt_substitutes_timestamps_and_scene_bounds():
    samples = [("a.jpg", 3.0), ("b.jpg", 9.0)]
    prompt = build_dense_prompt(DENSE_TEMPLATE, samples, 12.0, 24.0)
    assert "Frame 0 = 3.00s, Frame 1 = 9.00s" in prompt
    assert "12.00s" in prompt and "24.00s" in prompt
    assert "absolute video seconds" in prompt


def test_parse_events_accepts_multiple_events_in_one_scene():
    raw = json.dumps({"events": [
        {"event": "figure stands", "start_time": 1.5, "end_time": 4.5},
        {"event": "truck crosses", "start_time": 5.0, "end_time": 10.5},
    ]})
    events = parse_events(raw, 0.0, 12.0)
    assert len(events) == 2
    assert events[0]["event"] == "figure stands"
    assert events[1]["event"] == "truck crosses"


def test_parse_events_accepts_object_wrapper():
    raw = json.dumps({
        "events": [
            {"event": "truck crosses", "start_time": 2.0, "end_time": 8.0},
        ],
    })
    events = parse_events(raw, 0.0, 12.0)
    assert len(events) == 1
    assert events[0]["event"] == "truck crosses"
    assert events[0]["start_time"] == 2.0
    assert events[0]["end_time"] == 8.0


def test_parse_events_accepts_bare_list():
    raw = json.dumps([
        {"event": "a", "start_time": 0.0, "end_time": 5.0},
        {"event": "b", "start_time": 6.0, "end_time": 10.0},
    ])
    events = parse_events(raw, 0.0, 12.0)
    assert len(events) == 2


def test_parse_events_rejects_out_of_scene_times():
    raw = json.dumps({"events": [
        {"event": "late", "start_time": 10.0, "end_time": 15.0},
    ]})
    with pytest.raises(ValueError, match="outside scene"):
        parse_events(raw, 0.0, 12.0)


def test_parse_events_clamps_rounded_times_near_scene_bounds():
    """Models round to 2 decimals; ffprobe bounds are finer (bench g12 failure mode)."""
    raw = json.dumps({"events": [
        {"event": "action continues", "start_time": 40.57, "end_time": 50.68},
    ]})
    events = parse_events(raw, 40.573867, 50.683967)
    assert len(events) == 1
    assert events[0]["start_time"] == 40.574
    assert events[0]["end_time"] == 50.68


def test_parse_events_rejects_non_monotonic_starts():
    raw = json.dumps({"events": [
        {"event": "second", "start_time": 8.0, "end_time": 10.0},
        {"event": "first", "start_time": 2.0, "end_time": 4.0},
    ]})
    with pytest.raises(ValueError, match="precedes previous"):
        parse_events(raw, 0.0, 12.0)


def test_parse_events_rejects_malformed_json():
    with pytest.raises(ValueError, match="invalid JSON"):
        parse_events("not json", 0.0, 12.0)


def test_merge_events_collapses_adjacent_similar_scenes():
    events = [
        {"event": "a dog runs across the yard", "start_time": 0.0, "end_time": 14.9},
        {"event": "dog runs across yard performing tricks", "start_time": 14.5, "end_time": 48.0},
        {"event": "person opens a door", "start_time": 50.0, "end_time": 60.0},
    ]
    merged = merge_events(events)
    assert len(merged) == 2
    assert merged[0]["start_time"] == 0.0
    assert merged[0]["end_time"] == 48.0
    assert merged[1]["event"] == "person opens a door"


def test_merge_events_merges_touching_scene_boundaries_with_overlap():
    """One event per scene with varied but overlapping captions (q32 pattern)."""
    events = [
        {"event": "a woman throws a frisbee in the park", "start_time": 0.0, "end_time": 9.0},
        {"event": "the woman throws frisbee for her dog", "start_time": 9.0, "end_time": 18.0},
        {"event": "a dog catches the frisbee mid air", "start_time": 18.0, "end_time": 27.0},
    ]
    merged = merge_events(events, boundary_gap_sec=0.15, min_boundary_sim=0.2)
    assert len(merged) == 1
    assert merged[0]["end_time"] == 27.0


def test_merge_events_keeps_distinct_adjacent_events():
    events = [
        {"event": "truck arrives at dock", "start_time": 0.0, "end_time": 8.0},
        {"event": "worker opens bay door", "start_time": 8.5, "end_time": 16.0},
    ]
    assert len(merge_events(events)) == 2


# --------------------------------- pick_frame_count -----------------------------------

@pytest.mark.parametrize(
    "frames_per_scene, max_frames_per_scene, expected",
    [
        (4, 8, 4),
        (8, 12, 8),
        (10, 8, 8),
        (1, 8, 1),
        (8, 8, 8),
    ],
)
def test_pick_frame_count(frames_per_scene, max_frames_per_scene, expected):
    assert pick_frame_count(frames_per_scene, max_frames_per_scene) == expected


# ------------------------------ caption_scene_dense ----------------------------------

class _FakeJsonClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[list[str], str]] = []

    def caption_json(self, image_paths, prompt, *, json_schema=None) -> str:
        self.calls.append((list(image_paths), prompt))
        return self._responses.pop(0)


def test_caption_scene_dense_embeds_timestamps_in_prompt():
    client = _FakeJsonClient([json.dumps({"events": [
        {"event": "truck moves", "start_time": 1.5, "end_time": 10.5},
    ]})])
    samples = [("a.jpg", 1.5), ("b.jpg", 7.5)]
    result = caption_scene_dense(client, samples, DENSE_TEMPLATE, 0.0, 12.0)
    assert len(result["events"]) == 1
    assert "Frame 0 = 1.50s" in client.calls[0][1]
    assert "Frame 1 = 7.50s" in client.calls[0][1]
    assert "0.00s" in client.calls[0][1] and "12.00s" in client.calls[0][1]


def test_caption_scene_dense_retries_then_surfaces_raw_on_failure():
    bad = "not json"
    good = json.dumps({"events": [
        {"event": "ok", "start_time": 0.0, "end_time": 6.0},
    ]})
    client = _FakeJsonClient([bad, good])
    result = caption_scene_dense(
        client, [("a.jpg", 3.0)], DENSE_TEMPLATE, 0.0, 12.0, max_retries=1,
    )
    assert len(client.calls) == 2
    assert result["events"][0]["event"] == "ok"

    client2 = _FakeJsonClient([bad, bad])
    result2 = caption_scene_dense(
        client2, [("a.jpg", 3.0)], DENSE_TEMPLATE, 0.0, 12.0, max_retries=1,
    )
    assert result2["events"] == []
    assert result2["parse_error"]
    assert result2["raw_response"] == bad


# ------------------------------------ caption_video ------------------------------------

class _FakeGemmaClient:
    """Returns valid JSON events so caption_video tests don't need Ollama."""

    def __init__(self, model=None, host=None, temperature=None, num_ctx=None) -> None:
        self.model = model

    def caption_json(self, image_paths, prompt, *, json_schema=None) -> str:
        import re
        times = [float(m) for m in re.findall(r"Frame \d+ = ([\d.]+)s", prompt)]
        start_t = min(times) if times else 0.0
        end_t = max(times) if times else 12.0
        return json.dumps({"events": [
            {
                "event": f"scene event for {len(image_paths)} frames",
                "start_time": start_t,
                "end_time": end_t,
            },
        ]})


CFG = {
    "model": {"name": "fake", "host": "http://fake", "temperature": 0.0, "num_ctx": 100},
    "caption": {
        "frames_per_scene": 2,
        "max_frames_per_scene": 4,
        "dense_prompt": DENSE_TEMPLATE,
    },
}


def test_caption_video_with_given_scenes(monkeypatch):
    monkeypatch.setattr("src.caption_scenes.GemmaClient", _FakeGemmaClient)
    scenes = [(0.0, 12.0), (12.0, 24.0)]
    records = caption_video(SAMPLE, CFG, scenes=scenes)

    assert [r["index"] for r in records] == [0, 1]
    assert (records[0]["start_sec"], records[0]["end_sec"]) == (0.0, 12.0)
    assert (records[1]["start_sec"], records[1]["end_sec"]) == (12.0, 24.0)
    assert all("events" in r and isinstance(r["events"], list) for r in records)
    assert records[0]["start_tc"] == "00:00:00.000"
    assert records[1]["end_tc"] == "00:00:24.000"


def test_caption_video_detects_scenes_when_none_given(monkeypatch):
    monkeypatch.setattr("src.caption_scenes.GemmaClient", _FakeGemmaClient)
    records = caption_video(SAMPLE, CFG)
    assert len(records) == 2


# --------------------------------- build_captions_doc ----------------------------------

def test_build_captions_doc_day4_schema():
    info = probe(SAMPLE)
    records = [{
        "index": 0, "start_sec": 0.0, "end_sec": 12.0,
        "start_tc": "00:00:00.000", "end_tc": "00:00:12.000",
        "events": [
            {"event": "truck arrives", "start_time": 2.0, "end_time": 8.0},
            {"event": "truck leaves", "start_time": 8.0, "end_time": 11.0},
        ],
    }]
    doc = build_captions_doc(SAMPLE, info, records)
    assert doc["schema"] == "day4_dense_events"
    assert doc["video"] == SAMPLE
    assert doc["scene_count"] == 1
    assert len(doc["captions"][0]["events"]) == 2
    assert "caption" not in doc["captions"][0]


def test_validate_scene_record_rejects_day3_caption_field():
    with pytest.raises(ValueError, match="superseded"):
        validate_scene_record({"index": 0, "caption": "old day 3 prose"})


# ----------------------------------- load_scenes_json -----------------------------------

def test_load_scenes_json_roundtrip(tmp_path):
    doc = {"scenes": [
        {"index": 0, "start_sec": 0.0, "end_sec": 12.0},
        {"index": 1, "start_sec": 12.0, "end_sec": 24.0},
    ]}
    p = tmp_path / "scenes.json"
    p.write_text(json.dumps(doc))
    assert load_scenes_json(str(p)) == [(0.0, 12.0), (12.0, 24.0)]


# ------------------------- known-answer test (real model, PLAN_DAY4.md §4) -------------

def _model_available() -> bool:
    try:
        return GemmaClient().is_available()
    except Exception:
        return False


@pytest.mark.skipif(not _model_available(), reason="Ollama / gemma4:12b not reachable locally")
def test_known_answer_dense_events_real_model():
    """sample_short.mp4: 2 scenes with bounded absolute-time JSON events (PLAN_DAY4.md §4)."""
    cfg = load_config(CONFIG_PATH)
    cfg = {**cfg, "model": {**cfg["model"], "temperature": 0.0}}
    scenes = detect_scenes(SAMPLE, threshold=24.0, min_len=2.0, max_len=90.0)
    assert len(scenes) == 2

    records = caption_video(SAMPLE, cfg, scenes=scenes)
    doc = build_captions_doc(SAMPLE, probe(SAMPLE), records)
    assert doc["schema"] == "day4_dense_events"

    assert len(records) == 2
    for rec, (start, end) in zip(records, scenes):
        assert "events" in rec
        assert "caption" not in rec
        assert rec["events"], f"scene {rec['index']} returned no events"
        for ev in rec["events"]:
            assert start <= ev["start_time"] <= ev["end_time"] <= end
        times = [ev["start_time"] for ev in rec["events"]]
        assert times == sorted(times)

    scene0_text = " ".join(ev["event"] for ev in records[0]["events"]).lower()
    scene1_text = " ".join(ev["event"] for ev in records[1]["events"]).lower()
    assert scene0_text != scene1_text
    scene0_terms = ("truck", "stick figure", "figure", "loading")
    assert any(t in scene0_text for t in scene0_terms), \
        f"scene-0 missing expected content ({scene0_terms}): {scene0_text!r}"
    scene1_terms = ("door", "crate", "box", "rectangle")
    assert any(t in scene1_text for t in scene1_terms), \
        f"scene-1 missing expected content ({scene1_terms}): {scene1_text!r}"
    # Scene 1 events must use absolute seconds (>= 12), not scene-relative offsets.
    assert all(ev["start_time"] >= 12.0 for ev in records[1]["events"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
