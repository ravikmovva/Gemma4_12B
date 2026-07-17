"""Day 2 — scene detection (cut the hour into short, coherent scenes).

Reads real video metadata from ``ffprobe`` (never the filename or an assumed fps), then
segments the video with a choice of detector, merges flicker cuts, and force-splits any
still-too-long span so nothing is unbounded. Boundaries double as timestamps for later days.

Day 1 traps deliberately avoided here:
  - ``5mins.mp4`` was actually ~52s — never trust the filename.
  - fps is often fractional (29.97 = 30000/1001) — never assume an integer.
  - decoder frame counts can disagree with the container — prefer ffprobe, derive if missing.
  - "every scene identical" — an optional frame-integrity guard flags black/duplicate frames.

Config: all knobs default from ``config/default.yaml`` (`scene:` block); CLI flags override.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction

import yaml
from scenedetect import AdaptiveDetector, ContentDetector, SceneManager, open_video

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_CONFIG = _ROOT / "config" / "default.yaml"


# --------------------------------------------------------------------------- config
def load_scene_config(path: pathlib.Path = _CONFIG) -> dict:
    """Return the `scene:` block from config, with safe fallbacks if absent."""
    defaults = {
        "detector": "content", "threshold": 24.0, "adaptive_threshold": 3.0,
        "min_len": 2.0, "max_len": 90.0, "downscale": 0, "frame_skip": 0,
        "verify_frames": True,
    }
    try:
        cfg = yaml.safe_load(path.read_text()) or {}
        defaults.update(cfg.get("scene", {}) or {})
    except FileNotFoundError:
        pass
    return defaults


# --------------------------------------------------------------------------- probe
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
    """Resolve a frame-rate fraction to a float, preferring average over base rate."""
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
    """Read real fps / duration / frame count for a video via ffprobe."""
    data = _run_ffprobe(path)
    stream = data["streams"][0]
    fmt = data.get("format", {})

    fps = _parse_fps(stream)

    duration = 0.0
    for src in (fmt.get("duration"), stream.get("duration")):
        try:
            duration = float(src)
        except (TypeError, ValueError):
            continue
        if duration > 0:
            break

    try:
        frame_count = int(stream["nb_frames"])
    except (KeyError, ValueError, TypeError):
        frame_count = int(round(duration * fps)) if duration and fps else 0

    if duration <= 0 and frame_count and fps:
        duration = frame_count / fps

    if duration <= 0 or fps <= 0:
        raise SystemExit(f"Unusable metadata for {path!r} (fps={fps}, duration={duration}).")

    return VideoInfo(
        path=path, fps=fps, duration=duration, frame_count=frame_count,
        width=int(stream.get("width", 0)), height=int(stream.get("height", 0)),
    )


def partial_sha(path: str, chunk: int = 1 << 20) -> str:
    """Cheap content fingerprint: sha256 of (size + first 1MB + last 1MB).

    A full hash of an hour of footage is slow; this catches a changed/replaced file for
    reproducibility without reading the whole thing.
    """
    size = os.path.getsize(path)
    h = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        if size > chunk:
            f.seek(-chunk, os.SEEK_END)
            h.update(f.read(chunk))
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- segmenting
def _force_split(start: float, end: float, max_len: float) -> list[tuple[float, float]]:
    """Split [start, end) into equal chunks no longer than ``max_len``."""
    span = end - start
    if max_len <= 0 or span <= max_len:
        return [(start, end)]
    n = math.ceil(span / max_len)
    step = span / n
    parts = [(start + i * step, start + (i + 1) * step) for i in range(n)]
    parts[-1] = (parts[-1][0], end)
    return parts


def _merge_short(scenes: list[tuple[float, float]], min_len: float) -> list[tuple[float, float]]:
    """Merge scenes shorter than ``min_len`` into their *nearer/shorter* neighbor.

    Brief brightness spikes (headlights, auto-exposure) trip false cuts, producing sub-second
    scenes. Repeatedly fold the single shortest under-length scene into whichever adjacent
    neighbor is shorter (keeps segment sizes balanced) until none remain or one scene is left.
    """
    if min_len <= 0 or len(scenes) <= 1:
        return scenes
    work = [list(s) for s in scenes]
    while len(work) > 1:
        idx, dur = min(((i, e - s) for i, (s, e) in enumerate(work)), key=lambda t: t[1])
        if dur >= min_len:
            break
        if idx == 0:
            j = 1
        elif idx == len(work) - 1:
            j = idx - 1
        else:
            left = work[idx - 1][1] - work[idx - 1][0]
            right = work[idx + 1][1] - work[idx + 1][0]
            j = idx - 1 if left <= right else idx + 1
        lo, hi = min(idx, j), max(idx, j)
        work[lo] = [work[lo][0], work[hi][1]]
        del work[hi]
    return [(s, e) for s, e in work]


def _build_detector(detector: str, threshold: float, adaptive_threshold: float,
                    min_len_frames: int):
    """ContentDetector (frame-to-frame difference) or AdaptiveDetector (rolling average).

    Adaptive is more robust to gradual transitions and camera motion — e.g. a forklift
    slowly entering that never trips a hard content cut.
    """
    if detector == "adaptive":
        return AdaptiveDetector(adaptive_threshold=adaptive_threshold,
                                min_scene_len=min_len_frames)
    if detector == "content":
        return ContentDetector(threshold=threshold, min_scene_len=min_len_frames)
    raise SystemExit(f"Unknown detector {detector!r} (use 'content' or 'adaptive').")


def detect_scenes(
    path: str,
    threshold: float = 24.0,
    min_len: float = 2.0,
    max_len: float = 90.0,
    *,
    detector: str = "content",
    adaptive_threshold: float = 3.0,
    downscale: int = 0,
    frame_skip: int = 0,
    info: VideoInfo | None = None,
) -> list[tuple[float, float]]:
    """Return a list of ``(start_sec, end_sec)`` scenes.

    Order: detect cuts → merge flicker (<min_len) → force-split (>max_len). ``downscale`` and
    ``frame_skip`` speed up detection on hour-scale video (frame_skip is ignored for the
    adaptive detector, which needs consecutive frames).
    """
    info = info or probe(path)
    min_len_frames = max(1, int(round(min_len * info.fps)))

    video = open_video(path)
    sm = SceneManager()
    if downscale and int(downscale) > 0:
        sm.auto_downscale = False
        sm.downscale = int(downscale)
    sm.add_detector(_build_detector(detector, threshold, adaptive_threshold, min_len_frames))

    fs = int(frame_skip or 0)
    if fs > 0 and detector == "adaptive":
        print("[warn] frame_skip ignored for the adaptive detector (needs consecutive frames).")
        fs = 0
    sm.detect_scenes(video, frame_skip=fs, show_progress=False)

    raw = sm.get_scene_list()
    scenes = [(s.seconds, e.seconds) for s, e in raw] if raw else [(0.0, info.duration)]

    scenes = _merge_short(scenes, min_len)
    forced: list[tuple[float, float]] = []
    for start, end in scenes:
        forced.extend(_force_split(start, end, max_len))
    return forced


# --------------------------------------------------------------------------- verify frames
def _ahash(gray) -> int:
    import cv2
    small = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
    bits = (small >= small.mean()).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def verify_frames(path: str, scenes: list[tuple[float, float]],
                  black_thresh: float = 8.0) -> list[str]:
    """Sanity-check the frames behind the boundaries (the 'every scene identical' trap).

    Grabs each scene's mid-frame and warns if it is near-black or byte-identical (perceptual
    hash) to the previous scene's — a signature of a bad seek/decode rather than real content.
    """
    try:
        import cv2
    except ImportError:
        return ["opencv not installed — skipped frame-integrity check"]
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return [f"could not open {path!r} to verify frames"]
    warnings: list[str] = []
    prev = None
    for i, (s, e) in enumerate(scenes):
        mid = (s + e) / 2.0
        cap.set(cv2.CAP_PROP_POS_MSEC, mid * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            warnings.append(f"scene {i}: could not read mid-frame at {mid:.1f}s")
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if float(gray.mean()) < black_thresh:
            warnings.append(f"scene {i}: mid-frame near-black (mean={gray.mean():.1f})")
        h = _ahash(gray)
        if prev is not None and h == prev:
            warnings.append(
                f"scene {i}: mid-frame identical to scene {i-1} (possible bad seek/decode)")
        prev = h
    cap.release()
    return warnings


# --------------------------------------------------------------------------- output
def build_scenes_doc(info: VideoInfo, scenes: list[tuple[float, float]], *,
                     params: dict, warnings: list[str] | None = None) -> dict:
    """Assemble the JSON-serializable scenes document (params recorded for reproducibility)."""
    import scenedetect
    return {
        "video": info.path,
        "video_sha": partial_sha(info.path),
        "duration_sec": round(info.duration, 3),
        "fps": round(info.fps, 3),
        "frame_count": info.frame_count,
        "resolution": [info.width, info.height],
        "scenedetect_version": scenedetect.__version__,
        "params": params,
        "warnings": warnings or [],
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
    path = pathlib.Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n")


# --------------------------------------------------------------------------- CLI
def main() -> None:
    cfg = load_scene_config()
    ap = argparse.ArgumentParser(description="Day 2 scene detection")
    ap.add_argument("--video", required=True, help="path to the input video")
    ap.add_argument("--detector", choices=["content", "adaptive"], default=cfg["detector"],
                    help="content = frame-to-frame diff; adaptive = rolling avg (gradual cuts)")
    ap.add_argument("--threshold", type=float, default=cfg["threshold"],
                    help="ContentDetector sensitivity (lower = more cuts)")
    ap.add_argument("--adaptive-threshold", type=float, default=cfg["adaptive_threshold"],
                    help="AdaptiveDetector sensitivity (used when --detector adaptive)")
    ap.add_argument("--min-len", type=float, default=cfg["min_len"],
                    help="seconds; shorter detections merge into the nearer/shorter neighbor")
    ap.add_argument("--max-len", type=float, default=cfg["max_len"],
                    help="seconds; force-split any segment longer than this")
    ap.add_argument("--downscale", type=int, default=cfg["downscale"],
                    help="0 = auto; else integer factor (e.g. 2, 3) to speed up detection")
    ap.add_argument("--frame-skip", type=int, default=cfg["frame_skip"],
                    help="0 = every frame; >0 speeds up but reduces accuracy (content only)")
    ap.add_argument("--no-verify", action="store_true",
                    help="skip the frame-integrity check")
    ap.add_argument("--out", default="outputs/scenes.json", help="where to write scenes JSON")
    args = ap.parse_args()

    info = probe(args.video)
    print(f"[probe] {info.path}")
    print(f"  resolution : {info.width}x{info.height}")
    print(f"  fps        : {info.fps:.3f}")
    print(f"  frames     : {info.frame_count}")
    print(f"  duration   : {info.duration:.3f}s  ({info.timecode(info.duration)})")

    scenes = detect_scenes(
        args.video, args.threshold, args.min_len, args.max_len,
        detector=args.detector, adaptive_threshold=args.adaptive_threshold,
        downscale=args.downscale, frame_skip=args.frame_skip, info=info,
    )
    print(f"\n[scenes] {len(scenes)} detected  "
          f"(detector={args.detector}, threshold={args.threshold}, "
          f"downscale={args.downscale or 'auto'}, max_len={args.max_len}s)")
    for i, (start, end) in enumerate(scenes):
        print(f"  {i:02d}  {info.timecode(start)} → {info.timecode(end)}  ({end - start:.2f}s)")

    warnings: list[str] = []
    if not args.no_verify and cfg.get("verify_frames", True):
        warnings = verify_frames(args.video, scenes)
        if warnings:
            print("\n[verify] frame-integrity warnings:")
            for w in warnings:
                print(f"  ! {w}")
        else:
            print("\n[verify] frames look distinct and non-black.")

    params = {
        "detector": args.detector, "threshold": args.threshold,
        "adaptive_threshold": args.adaptive_threshold, "min_len": args.min_len,
        "max_len": args.max_len, "downscale": args.downscale, "frame_skip": args.frame_skip,
    }
    doc = build_scenes_doc(info, scenes, params=params, warnings=warnings)
    write_scenes_json(doc, args.out)
    print(f"\n[write] {args.out}")


if __name__ == "__main__":
    main()
