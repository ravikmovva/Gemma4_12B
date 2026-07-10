"""Day 2 — scene detection (cut the hour into short, coherent scenes).

Today only builds the *measurement* foundation: `probe()`, which reads real video
metadata from ``ffprobe``. The Day 1 traps we are deliberately avoiding here:

  - ``5mins.mp4`` was actually ~52s — never trust the filename.
  - fps is often fractional (29.97 = 30000/1001) — never assume an integer.
  - frame counts / durations reported by the decoder can disagree with the container.

So we go to ``ffprobe`` (the container's own metadata) rather than an assumed fps.
`detect_scenes()` (ContentDetector + max-length force-split) lands in the next task.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction

from scenedetect import ContentDetector, detect


@dataclass(frozen=True)
class VideoInfo:
    """Trustworthy, ffprobe-sourced facts about a video's primary video stream."""
    path: str
    fps: float            # frames per second (fractional rates resolved, e.g. 29.97)
    duration: float       # seconds
    frame_count: int      # number of frames
    width: int
    height: int

    def timecode(self, seconds: float) -> str:
        """Format a second offset as HH:MM:SS.mmm for human-readable boundaries."""
        seconds = max(0.0, float(seconds))
        h, rem = divmod(seconds, 3600)
        m, s = divmod(rem, 60)
        return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def _run_ffprobe(path: str) -> dict:
    """Return ffprobe's JSON for the first video stream + container format."""
    if shutil.which("ffprobe") is None:
        raise SystemExit(
            "ffprobe not found on PATH. Install ffmpeg (e.g. `brew install ffmpeg`)."
        )
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries",
        "stream=r_frame_rate,avg_frame_rate,nb_frames,duration,width,height"
        ":format=duration",
        "-of", "json",
        path,
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"ffprobe failed for {path!r}: {e.stderr.strip()}") from None
    data = json.loads(out)
    if not data.get("streams"):
        raise SystemExit(f"No video stream found in {path!r}.")
    return data


def _parse_fps(stream: dict) -> float:
    """Resolve a frame-rate fraction to a float, preferring average over base rate.

    ``avg_frame_rate`` reflects the real average (best for variable-frame-rate clips);
    ``r_frame_rate`` is the base/ideal rate. Either can be "0/0" when unknown.
    """
    for key in ("avg_frame_rate", "r_frame_rate"):
        raw = stream.get(key, "0/0")
        try:
            val = float(Fraction(raw))
        except (ValueError, ZeroDivisionError):
            val = 0.0
        if val > 0:
            return val
    raise SystemExit("Could not determine fps from ffprobe output.")


def probe(path: str) -> VideoInfo:
    """Read real fps / duration / frame count for a video via ffprobe.

    Prefers container-level metadata and derives any missing field from the others
    rather than assuming a value. Raises SystemExit with a clear message on failure.
    """
    data = _run_ffprobe(path)
    stream = data["streams"][0]
    fmt = data.get("format", {})

    fps = _parse_fps(stream)

    # Duration: prefer the container's, fall back to the stream's.
    duration = 0.0
    for src in (fmt.get("duration"), stream.get("duration")):
        try:
            duration = float(src)
        except (TypeError, ValueError):
            continue
        if duration > 0:
            break

    # Frame count: use ffprobe's if it's a real number, else derive from duration * fps.
    try:
        frame_count = int(stream["nb_frames"])
    except (KeyError, ValueError, TypeError):
        frame_count = int(round(duration * fps)) if duration and fps else 0

    # If duration was missing but we have frames + fps, reconstruct it.
    if duration <= 0 and frame_count and fps:
        duration = frame_count / fps

    if duration <= 0 or fps <= 0:
        raise SystemExit(f"Unusable metadata for {path!r} (fps={fps}, duration={duration}).")

    return VideoInfo(
        path=path,
        fps=fps,
        duration=duration,
        frame_count=frame_count,
        width=int(stream.get("width", 0)),
        height=int(stream.get("height", 0)),
    )


def _force_split(start: float, end: float, max_len: float) -> list[tuple[float, float]]:
    """Split a [start, end) span into equal chunks no longer than ``max_len``.

    Used when the content detector finds no cut inside a long span (e.g. a forklift
    gradually entering never trips a hard cut). Equal chunks keep boundaries tidy and
    avoid a tiny remainder segment; the final chunk snaps to ``end`` to avoid rounding
    drift.
    """
    span = end - start
    if max_len <= 0 or span <= max_len:
        return [(start, end)]
    n = math.ceil(span / max_len)
    step = span / n
    parts = [(start + i * step, start + (i + 1) * step) for i in range(n)]
    parts[-1] = (parts[-1][0], end)
    return parts


def _merge_short(scenes: list[tuple[float, float]], min_len: float) -> list[tuple[float, float]]:
    """Merge scenes shorter than ``min_len`` into a neighbor (flicker guard).

    Brief brightness spikes (headlights, auto-exposure) can trip false cuts, producing
    sub-second scenes. We fold each too-short scene *forward* into the following one; a
    trailing too-short scene folds *back* into the previous. Merging only grows scenes,
    so one pass is enough. A single whole-video scene shorter than ``min_len`` is left
    as-is (nothing to merge into).
    """
    if min_len <= 0 or len(scenes) <= 1:
        return scenes
    merged: list[list[float]] = [list(scenes[0])]
    for start, end in scenes[1:]:
        prev = merged[-1]
        if (prev[1] - prev[0]) < min_len:
            prev[1] = end            # previous still too short → absorb this scene
        else:
            merged.append([start, end])
    # A trailing too-short scene has no "next" to absorb it → fold back into its neighbor.
    if len(merged) >= 2 and (merged[-1][1] - merged[-1][0]) < min_len:
        merged[-2][1] = merged[-1][1]
        merged.pop()
    return [(s, e) for s, e in merged]


def detect_scenes(
    path: str,
    threshold: float = 24.0,   # tuned Day 2 (task 8); see outputs/day2_findings.md
    min_len: float = 2.0,
    max_len: float = 90.0,
) -> list[tuple[float, float]]:
    """Return a list of ``(start_sec, end_sec)`` scenes for a video.

    Strategy (Day 2), in order:
      1. content-aware cuts via ContentDetector (or one scene if none found);
      2. merge scenes shorter than ``min_len`` into a neighbor (kill flicker cuts);
      3. force-split anything longer than ``max_len`` so no segment is unbounded.

    Merge runs before the force-split so we de-noise the *detected* cuts rather than the
    uniform force-split chunks.
    """
    info = probe(path)

    # ContentDetector keys on frame-to-frame content difference; lower threshold = more
    # cuts. detect() returns [] when it finds no cut — treat that as a single scene.
    raw = detect(path, ContentDetector(threshold=threshold))
    if raw:
        scenes = [(s.seconds, e.seconds) for s, e in raw]
    else:
        scenes = [(0.0, info.duration)]

    scenes = _merge_short(scenes, min_len)

    forced: list[tuple[float, float]] = []
    for start, end in scenes:
        forced.extend(_force_split(start, end, max_len))
    return forced


def build_scenes_doc(
    info: VideoInfo,
    scenes: list[tuple[float, float]],
    *,
    threshold: float,
    min_len: float,
    max_len: float,
) -> dict:
    """Assemble the JSON-serializable scenes document.

    Records the detection parameters alongside the results so a run is reproducible
    (the plan's guardrail: a threshold is a knob, not a truth — note what it was).
    """
    return {
        "video": info.path,
        "duration_sec": round(info.duration, 3),
        "fps": round(info.fps, 3),
        "params": {
            "detector": "content",
            "threshold": threshold,
            "min_len": min_len,
            "max_len": max_len,
        },
        "scene_count": len(scenes),
        "scenes": [
            {
                "index": i,
                "start_sec": round(start, 3),
                "end_sec": round(end, 3),
                "duration_sec": round(end - start, 3),
                "start_tc": info.timecode(start),
                "end_tc": info.timecode(end),
            }
            for i, (start, end) in enumerate(scenes)
        ],
    }


def write_scenes_json(doc: dict, out_path: str) -> None:
    """Write the scenes document to ``out_path`` (creating parent dirs)."""
    path = pathlib.Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Day 2 scene detection")
    ap.add_argument("--video", required=True, help="path to the input video")
    ap.add_argument("--threshold", type=float, default=24.0,
                    help="ContentDetector sensitivity (lower = more cuts); tuned default 24")
    ap.add_argument("--min-len", type=float, default=2.0,
                    help="seconds; shorter detections merge into a neighbor")
    ap.add_argument("--max-len", type=float, default=90.0,
                    help="seconds; force-split any segment longer than this")
    ap.add_argument("--out", default="outputs/scenes.json",
                    help="where to write the scenes JSON")
    args = ap.parse_args()

    info = probe(args.video)
    print(f"[probe] {info.path}")
    print(f"  resolution : {info.width}x{info.height}")
    print(f"  fps        : {info.fps:.3f}")
    print(f"  frames     : {info.frame_count}")
    print(f"  duration   : {info.duration:.3f}s  ({info.timecode(info.duration)})")

    scenes = detect_scenes(args.video, args.threshold, args.min_len, args.max_len)
    print(f"\n[scenes] {len(scenes)} detected "
          f"(threshold={args.threshold}, max_len={args.max_len}s)")
    for i, (start, end) in enumerate(scenes):
        print(f"  {i:02d}  {info.timecode(start)} → {info.timecode(end)}  "
              f"({end - start:.2f}s)")

    doc = build_scenes_doc(
        info, scenes,
        threshold=args.threshold, min_len=args.min_len, max_len=args.max_len,
    )
    write_scenes_json(doc, args.out)
    print(f"\n[write] {args.out}")


if __name__ == "__main__":
    main()
