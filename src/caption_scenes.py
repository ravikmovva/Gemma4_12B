"""Day 3 — caption each scene (sample frames *inside* a scene, ask Gemma once per scene).

Builds on Day 2's `detect_scenes` (already-cut scenes, ffprobe-true timestamps) and Day 1's
`GemmaClient` (thin Ollama wrapper). Today's gap: Day 1 sampled frames blind to content and
handed the whole video to the model in one shot. Here we sample evenly *inside* each scene
and caption each scene independently, so the model finally sees change within a segment
instead of one blind still.

This module covers tasks 1-6 of PLAN_DAY3.md: frame sampling within a scene, the bounded
frames-per-scene budget, a thin per-scene caption call, the detect -> sample -> caption
loop (`caption_video`), the scene prompt (config's `caption.prompt`), and the
`outputs/captions.json` writer + CLI.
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
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from llm_client import GemmaClient  # noqa: E402
from scene_detect import VideoInfo, detect_scenes, probe  # noqa: E402
from scene_detect import write_scenes_json as write_json_doc  # noqa: E402


def sample_frames_in_scene(video: str, start: float, end: float, n: int) -> list[str]:
    """Grab ``n`` evenly-spaced frames from the ``[start, end)`` span of a video.

    Positions are the midpoints of ``n`` equal sub-intervals of the scene (so a single
    frame lands on the scene's midpoint, not its boundary). ``start``/``end`` are expected
    to already be ffprobe-true timestamps (Day 2's `detect_scenes`), so no re-probing is
    needed here. Frames are written as JPEGs into a fresh temp directory, named by their
    target timestamp so filenames double as a sanity check; the caller is responsible for
    cleaning up the directory once done with the frames (e.g. after captioning).

    Args:
        video: path to the source video.
        start: scene start, in seconds.
        end: scene end, in seconds.
        n: number of frames to sample (must be >= 1).

    Returns:
        List of frame file paths, in chronological order.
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

    frames: list[str] = []
    try:
        for i, t in enumerate(positions):
            # Millisecond seek is robust across containers; Day 3 only needs scene-level
            # accuracy (frame-exact seeking is Day 4's temporal-grounding concern).
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok:
                continue
            fn = out_dir / f"f{i:02d}_{t:.2f}s.jpg"
            cv2.imwrite(str(fn), frame)
            frames.append(str(fn))
    finally:
        cap.release()

    if not frames:
        raise SystemExit(f"No frames sampled from scene [{start:.2f}, {end:.2f}) in {video!r}.")
    return frames


def pick_frame_count(frames_per_scene: int, max_frames_per_scene: int) -> int:
    """Bound the per-scene frame budget by the hard context-overflow cap from config.

    ``frames_per_scene`` is the configured default sampling count; ``max_frames_per_scene``
    guards against that default (or a per-call override) exceeding the ceiling a long or
    force-split scene can afford before the model's context overflows (Day 1's Gap 1).
    """
    if frames_per_scene <= 0:
        raise ValueError("frames_per_scene must be >= 1")
    if max_frames_per_scene <= 0:
        raise ValueError("max_frames_per_scene must be >= 1")
    return min(frames_per_scene, max_frames_per_scene)


def caption_scene(client: GemmaClient, frames: Sequence[str], prompt: str) -> str:
    """Caption one scene: hand its sampled frames + the shared prompt to Gemma."""
    return client.caption(frames, prompt)


def caption_video(
    video: str,
    cfg: dict,
    *,
    scenes: list[tuple[float, float]] | None = None,
    info: VideoInfo | None = None,
) -> list[dict]:
    """Detect scenes (or reuse given ones) -> sample frames per scene -> caption each.

    Reuses Day 2's `detect_scenes` for cutting and `GemmaClient` for captioning — this
    function only wires them together with the per-scene frame sampling above. Each
    scene's temp frame directory (from `sample_frames_in_scene`) is deleted once its
    caption is in hand, so a long video doesn't pile up JPEGs on disk.

    Args:
        video: path to the source video.
        cfg: parsed config dict (needs ``model`` and ``caption`` sections; see
            config/default.yaml).
        scenes: optional pre-computed ``(start_sec, end_sec)`` list — e.g. loaded from
            an existing Day 2 ``scenes.json`` — to skip re-running detection.
        info: optional pre-computed `probe()` result, so a caller that already probed
            the video (e.g. to build the output doc) doesn't pay for it twice.

    Returns:
        List of per-scene records: index, start/end sec, start/end timecode, caption.
    """
    info = info or probe(video)
    if scenes is None:
        scenes = detect_scenes(video)

    cap_cfg = cfg["caption"]
    n = pick_frame_count(cap_cfg["frames_per_scene"], cap_cfg["max_frames_per_scene"])
    prompt = cap_cfg["prompt"]

    client = GemmaClient(
        model=cfg["model"]["name"], host=cfg["model"]["host"],
        temperature=cfg["model"]["temperature"], num_ctx=cfg["model"]["num_ctx"],
    )

    records = []
    for i, (start, end) in enumerate(scenes):
        frames = sample_frames_in_scene(video, start, end, n)
        try:
            caption = caption_scene(client, frames, prompt)
        finally:
            shutil.rmtree(pathlib.Path(frames[0]).parent, ignore_errors=True)
        print(f"[scene {i:02d}] {info.timecode(start)} -> {info.timecode(end)}  "
              f"({len(frames)} frames): {caption}")
        records.append({
            "index": i,
            "start_sec": round(start, 3),
            "end_sec": round(end, 3),
            "start_tc": info.timecode(start),
            "end_tc": info.timecode(end),
            "caption": caption,
        })
    return records


def build_captions_doc(video: str, info: VideoInfo, records: list[dict]) -> dict:
    """Assemble the JSON-serializable captions document (mirrors scene_detect's scenes doc)."""
    return {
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
    ap = argparse.ArgumentParser(description="Day 3 per-scene captioning")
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
    print(f"[done] {len(records)} scene captions written.")


if __name__ == "__main__":
    main()
