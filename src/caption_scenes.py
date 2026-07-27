"""Day 3/4 — caption each scene (sample frames *inside* a scene, ask Gemma per scene).

Day 3: sample evenly inside each scene, one free-text caption per scene.
Day 4: embed each frame's **absolute** timestamp in the prompt and ask for structured
JSON events ``{event, start_time, end_time}`` instead of a paragraph — the model is
*shown* when each frame was taken and must anchor events to those seconds.

Builds on Day 2's `detect_scenes` and Day 1's `GemmaClient`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
import tempfile
from typing import Sequence

import cv2
import re
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_metrics import temporal_iou  # noqa: E402
from llm_client import GemmaClient  # noqa: E402
from scene_detect import VideoInfo, detect_scenes, probe  # noqa: E402
from scene_detect import write_scenes_json as write_json_doc  # noqa: E402

# Models often round timestamps to 2 decimals; ffprobe scene bounds are finer.
TIME_BOUND_EPS = 0.05

# (frame_path, absolute_seconds) — timestamp is the sampling target from Day 2/3 positions.
FrameSample = tuple[str, float]

# Ollama JSON-schema for Day 4 structured output (PLAN_DAY4.md task 3).
EVENTS_RESPONSE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "event": {"type": "string"},
                    "start_time": {"type": "number"},
                    "end_time": {"type": "number"},
                },
                "required": ["event", "start_time", "end_time"],
            },
        },
    },
    "required": ["events"],
}


def sample_frames_in_scene(video: str, start: float, end: float, n: int) -> list[FrameSample]:
    """Grab ``n`` evenly-spaced frames from the ``[start, end)`` span of a video.

    Positions are the midpoints of ``n`` equal sub-intervals of the scene. ``start``/``end``
    are ffprobe-true scene boundaries from Day 2; each returned timestamp is the **absolute**
    second offset into the source video (not scene-relative).

    Returns:
        List of ``(frame_path, timestamp_sec)`` in chronological order.
    """
    if n <= 0:
        raise ValueError("n must be >= 1")
    if end <= start:
        raise ValueError(f"empty or invalid scene span: [{start}, {end})")

    step = (end - start) / n
    positions = [start + step * (i + 0.5) for i in range(n)]

    out_dir = pathlib.Path(tempfile.mkdtemp(prefix="scene_frames_"))

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video}")

    frames: list[FrameSample] = []
    try:
        for i, t in enumerate(positions):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok:
                continue
            fn = out_dir / f"f{i:02d}_{t:.2f}s.jpg"
            cv2.imwrite(str(fn), frame)
            frames.append((str(fn), t))
    finally:
        cap.release()

    if not frames:
        raise SystemExit(f"No frames sampled from scene [{start:.2f}, {end:.2f}) in {video!r}.")
    return frames


def format_frame_timestamps(frame_samples: Sequence[FrameSample]) -> str:
    """Build the per-frame timestamp line for the Day 4 dense prompt."""
    return ", ".join(f"Frame {i} = {t:.2f}s" for i, (_, t) in enumerate(frame_samples))


def build_dense_prompt(
    template: str,
    frame_samples: Sequence[FrameSample],
    scene_start: float,
    scene_end: float,
) -> str:
    """Fill per-scene placeholders in the config's ``dense_prompt`` template.

    Substitutes frame timestamps and scene bounds. Uses ``replace`` rather than
    ``str.format`` so literal ``{event}`` braces in the JSON example are safe.
    """
    return (
        template
        .replace("{frame_timestamps}", format_frame_timestamps(frame_samples))
        .replace("{scene_start}", f"{scene_start:.2f}")
        .replace("{scene_end}", f"{scene_end:.2f}")
    )


def parse_events(raw: str, scene_start: float, scene_end: float) -> list[dict]:
    """Parse and validate the model's JSON events for one scene.

    Accepts either ``{"events": [...]}`` or a bare JSON list. Rejects malformed JSON,
    missing fields, out-of-scene times, or non-monotonic ``start_time`` ordering.
    """
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON: {e}") from e

    if isinstance(data, dict):
        if "events" not in data:
            raise ValueError("JSON object missing 'events' key")
        events = data["events"]
    elif isinstance(data, list):
        events = data
    else:
        raise ValueError(f"expected list or {{events: [...]}}, got {type(data).__name__}")

    if not isinstance(events, list):
        raise ValueError("'events' must be a list")
    if not events:
        raise ValueError("events list is empty")

    parsed: list[dict] = []
    prev_start = -1.0
    for i, ev in enumerate(events):
        if not isinstance(ev, dict):
            raise ValueError(f"event {i} is not an object")
        for key in ("event", "start_time", "end_time"):
            if key not in ev:
                raise ValueError(f"event {i} missing '{key}'")
        text = str(ev["event"]).strip()
        if not text:
            raise ValueError(f"event {i} has empty 'event' text")
        try:
            start_t = float(ev["start_time"])
            end_t = float(ev["end_time"])
        except (TypeError, ValueError) as e:
            raise ValueError(f"event {i} has non-numeric times: {e}") from e
        if start_t > end_t:
            raise ValueError(f"event {i}: start_time ({start_t}) > end_time ({end_t})")
        if start_t < scene_start - TIME_BOUND_EPS or end_t > scene_end + TIME_BOUND_EPS:
            raise ValueError(
                f"event {i} times [{start_t}, {end_t}] outside scene [{scene_start}, {scene_end}]"
            )
        start_t = max(scene_start, min(start_t, scene_end))
        end_t = max(scene_start, min(end_t, scene_end))
        if start_t > end_t:
            raise ValueError(
                f"event {i} times [{start_t}, {end_t}] collapse after clamping to scene bounds"
            )
        if start_t < prev_start:
            raise ValueError(
                f"event {i} start_time ({start_t}) precedes previous ({prev_start})"
            )
        prev_start = start_t
        parsed.append({
            "event": text,
            "start_time": round(start_t, 3),
            "end_time": round(end_t, 3),
        })
    return parsed


def _tokenize_caption(text: str) -> set[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return {t for t in text.split() if t}


def _caption_similarity(a: str, b: str) -> float:
    """Token-overlap F1 for merge decisions."""
    a_t, b_t = _tokenize_caption(a), _tokenize_caption(b)
    if not a_t or not b_t:
        return 0.0
    overlap = len(a_t & b_t)
    if overlap == 0:
        return 0.0
    prec = overlap / len(b_t)
    rec = overlap / len(a_t)
    return 2 * prec * rec / (prec + rec)


def _caption_token_overlap(a: str, b: str) -> bool:
    """True when the shorter caption shares ≥50% of its tokens with the longer."""
    a_t, b_t = _tokenize_caption(a), _tokenize_caption(b)
    if not a_t or not b_t:
        return False
    smaller, larger = (a_t, b_t) if len(a_t) <= len(b_t) else (b_t, a_t)
    return len(smaller & larger) / len(smaller) >= 0.5


def merge_events(
    events: list[dict],
    *,
    gap_sec: float = 1.0,
    boundary_gap_sec: float = 0.15,
    min_boundary_sim: float = 0.2,
    text_sim_threshold: float = 0.5,
    iou_threshold: float = 0.25,
) -> list[dict]:
    """Merge adjacent or overlapping events that describe the same activity.

    Per-scene captioning often yields one event per scene boundary; this collapses
    duplicates that continue across consecutive scenes (common on long takes).
    """
    if len(events) <= 1:
        return [dict(e) for e in events]

    ordered = sorted(events, key=lambda e: (float(e["start_time"]), float(e["end_time"])))
    merged: list[dict] = [dict(ordered[0])]

    for ev in ordered[1:]:
        prev = merged[-1]
        p_start, p_end = float(prev["start_time"]), float(prev["end_time"])
        c_start, c_end = float(ev["start_time"]), float(ev["end_time"])
        gap = c_start - p_end
        iou = temporal_iou(p_start, p_end, c_start, c_end)
        sim = _caption_similarity(str(prev["event"]), str(ev["event"]))
        overlap = _caption_token_overlap(str(prev["event"]), str(ev["event"]))

        at_boundary = gap <= boundary_gap_sec
        similar = sim >= text_sim_threshold or overlap
        boundary_match = at_boundary and (sim >= min_boundary_sim or overlap or iou >= 0.1)
        temporal_match = gap <= gap_sec and (iou >= iou_threshold or similar)

        if boundary_match or temporal_match:
            prev["end_time"] = round(max(p_end, c_end), 3)
            if len(str(ev["event"])) > len(str(prev["event"])):
                prev["event"] = str(ev["event"]).strip()
        else:
            merged.append({
                "event": str(ev["event"]).strip(),
                "start_time": round(c_start, 3),
                "end_time": round(c_end, 3),
            })

    return merged


def merge_config(cap_cfg: dict) -> dict:
    """Extract merge_events kwargs from config caption block."""
    raw = cap_cfg.get("merge_events") or {}
    keys = (
        "gap_sec", "boundary_gap_sec", "min_boundary_sim",
        "text_sim_threshold", "iou_threshold",
    )
    return {k: raw[k] for k in keys if k in raw}


def flatten_scene_events(
    records: list[dict], *, merge: bool = True, cap_cfg: dict | None = None, **merge_kw,
) -> list[dict]:
    """Collect events from per-scene caption records into one video-level list."""
    events: list[dict] = []
    for rec in records:
        events.extend(rec.get("events") or [])
    if not merge:
        return events
    if cap_cfg:
        merge_kw = {**merge_config(cap_cfg), **merge_kw}
    return merge_events(events, **merge_kw)


def pick_frame_count(frames_per_scene: int, max_frames_per_scene: int) -> int:
    """Bound the per-scene frame budget by the hard context-overflow cap from config."""
    if frames_per_scene <= 0:
        raise ValueError("frames_per_scene must be >= 1")
    if max_frames_per_scene <= 0:
        raise ValueError("max_frames_per_scene must be >= 1")
    return min(frames_per_scene, max_frames_per_scene)


def caption_scene_dense(
    client: GemmaClient,
    frame_samples: Sequence[FrameSample],
    prompt_template: str,
    scene_start: float,
    scene_end: float,
    *,
    max_retries: int = 1,
) -> dict:
    """Caption one scene with timestamped prompt + structured JSON events.

    On malformed output, retries up to ``max_retries`` times, then returns an empty
    ``events`` list with ``parse_error`` and ``raw_response`` surfaced (PLAN_DAY4.md
    task 4) rather than silently swallowing the failure.
    """
    paths = [p for p, _ in frame_samples]
    prompt = build_dense_prompt(prompt_template, frame_samples, scene_start, scene_end)
    last_raw = ""
    last_err = ""
    for _ in range(max_retries + 1):
        last_raw = client.caption_json(paths, prompt, json_schema=EVENTS_RESPONSE_SCHEMA)
        try:
            events = parse_events(last_raw, scene_start, scene_end)
            return {"events": events}
        except ValueError as e:
            last_err = str(e)
    return {"events": [], "raw_response": last_raw, "parse_error": last_err}


def caption_video(
    video: str,
    cfg: dict,
    *,
    scenes: list[tuple[float, float]] | None = None,
    info: VideoInfo | None = None,
) -> list[dict]:
    """Detect scenes -> sample frames per scene -> dense JSON events per scene."""
    info = info or probe(video)
    if scenes is None:
        scenes = detect_scenes(video)

    cap_cfg = cfg["caption"]
    n = pick_frame_count(cap_cfg["frames_per_scene"], cap_cfg["max_frames_per_scene"])
    prompt_template = cap_cfg["dense_prompt"]

    client = GemmaClient(
        model=cfg["model"]["name"], host=cfg["model"]["host"],
        temperature=cfg["model"]["temperature"], num_ctx=cfg["model"]["num_ctx"],
    )

    records = []
    for i, (start, end) in enumerate(scenes):
        frame_samples = sample_frames_in_scene(video, start, end, n)
        try:
            result = caption_scene_dense(
                client, frame_samples, prompt_template, start, end,
            )
        finally:
            shutil.rmtree(pathlib.Path(frame_samples[0][0]).parent, ignore_errors=True)

        events = result["events"]
        summary = (
            f"{len(events)} event(s): " +
            "; ".join(e["event"] for e in events[:3]) +
            ("..." if len(events) > 3 else "")
        )
        if result.get("parse_error"):
            print(f"[scene {i:02d}] {info.timecode(start)} -> {info.timecode(end)}  "
                  f"PARSE FAILED: {result['parse_error']}")
        else:
            print(f"[scene {i:02d}] {info.timecode(start)} -> {info.timecode(end)}  "
                  f"({len(frame_samples)} frames): {summary}")

        record = {
            "index": i,
            "start_sec": round(start, 3),
            "end_sec": round(end, 3),
            "start_tc": info.timecode(start),
            "end_tc": info.timecode(end),
            "events": events,
        }
        if result.get("parse_error"):
            record["parse_error"] = result["parse_error"]
            record["raw_response"] = result.get("raw_response", "")
        records.append(record)
    return records


def validate_scene_record(record: dict) -> None:
    """Day 4 schema check: ``events`` list, no legacy ``caption`` string."""
    if "caption" in record:
        raise ValueError("Day 4 schema superseded Day 3 'caption'; use 'events' instead")
    if "events" not in record:
        raise ValueError("scene record missing 'events'")
    if not isinstance(record["events"], list):
        raise ValueError("'events' must be a list")


def build_captions_doc(video: str, info: VideoInfo, records: list[dict]) -> dict:
    """Assemble the Day 4 JSON-serializable captions document.

    Breaking change from Day 3: each scene record carries ``events: [{event,
    start_time, end_time}, ...]`` instead of a single ``caption`` string.
    """
    for rec in records:
        validate_scene_record(rec)
    return {
        "schema": "day4_dense_events",
        "video": info.path,
        "duration_sec": round(info.duration, 3),
        "scene_count": len(records),
        "captions": records,
    }


def load_scenes_json(path: str) -> list[tuple[float, float]]:
    """Load ``(start_sec, end_sec)`` tuples from an existing Day 2 ``scenes.json``."""
    with open(path) as f:
        doc = json.load(f)
    return [(s["start_sec"], s["end_sec"]) for s in doc["scenes"]]


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    ap = argparse.ArgumentParser(description="Day 4 dense per-scene captioning (timestamped JSON events)")
    ap.add_argument("--video", required=True, help="path to the input video")
    ap.add_argument("--scenes", default=None,
                    help="path to an existing scenes.json (skips re-running detection)")
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--out", default="outputs/captions.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    client = GemmaClient(
        model=cfg["model"]["name"], host=cfg["model"]["host"],
        temperature=cfg["model"]["temperature"], num_ctx=cfg["model"]["num_ctx"],
    )
    if not client.is_available():
        raise SystemExit(f"Model '{client.model}' not reachable at {client.host}. "
                         "Is Ollama running and the model pulled? Try scripts/check_env.py")

    scenes = load_scenes_json(args.scenes) if args.scenes else None
    if scenes is not None:
        print(f"[scenes] {len(scenes)} loaded from {args.scenes}")

    info = probe(args.video)
    records = caption_video(args.video, cfg, scenes=scenes, info=info)

    doc = build_captions_doc(args.video, info, records)
    write_json_doc(doc, args.out)

    print(f"\n[write] {args.out}")
    print(f"[done] {len(records)} scene records written.")


if __name__ == "__main__":
    main()
