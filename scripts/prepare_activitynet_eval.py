#!/usr/bin/env python3
"""Prepare a frozen ActivityNet Captions eval set for quality scoring.

Downloads the public val_1.json annotations (no registration), selects a reproducible
subset of validation videos, writes gold event JSON in this repo's schema, and optionally
fetches the matching YouTube MP4s with yt-dlp.

ActivityNet Captions: https://cs.stanford.edu/people/ranjaykrishna/densevid/
  Krishna et al., "Dense-Captioning Events in Videos", ICCV 2017.

Usage:
  python scripts/prepare_activitynet_eval.py
  python scripts/prepare_activitynet_eval.py --count 30 --download-videos
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import subprocess
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
CAPTIONS_URL = "https://cs.stanford.edu/people/ranjaykrishna/densevid/captions.zip"
STAGING = ROOT / "data" / "activitynet" / "_staging"
EVAL_DIR = ROOT / "data" / "eval_scenes"
GOLD_DIR = EVAL_DIR / "gold"
VIDEO_DIR = ROOT / "data" / "activitynet" / "videos"


def _download(url: str, dest: pathlib.Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    print(f"[fetch] {url}")
    urllib.request.urlretrieve(url, dest)


def _ensure_annotations() -> pathlib.Path:
    zip_path = STAGING / "captions.zip"
    val_path = STAGING / "val_1.json"
    if not val_path.exists():
        STAGING.mkdir(parents=True, exist_ok=True)
        _download(CAPTIONS_URL, zip_path)
        subprocess.run(["unzip", "-o", str(zip_path), "val_1.json", "-d", str(STAGING)],
                       check=True, capture_output=True)
    return val_path


def _youtube_id(activitynet_id: str) -> str:
    # HuggingFace ActivityNet loader: watch?v=<id without v_ prefix>
    if not activitynet_id.startswith("v_"):
        raise ValueError(f"unexpected ActivityNet id: {activitynet_id!r}")
    return activitynet_id[2:]


def _to_events(sentences: list[str], timestamps: list[list[float]]) -> list[dict]:
    events = []
    for text, (start, end) in zip(sentences, timestamps):
        events.append({
            "event": str(text).strip(),
            "start_time": round(float(start), 3),
            "end_time": round(float(end), 3),
        })
    events.sort(key=lambda e: (e["start_time"], e["end_time"]))
    return events


def _select_videos(
    val: dict,
    *,
    count: int,
    max_duration: float,
    min_duration: float,
    min_events: int,
    seed: int,
) -> list[str]:
    candidates = []
    for vid, rec in val.items():
        dur = float(rec["duration"])
        n_ev = len(rec.get("sentences") or [])
        if dur < min_duration or dur > max_duration or n_ev < min_events:
            continue
        candidates.append(vid)
    rng = random.Random(seed)
    rng.shuffle(candidates)
    if len(candidates) < count:
        raise SystemExit(
            f"Only {len(candidates)} videos match filters; need {count}. "
            f"Relax --max-duration or --min-events."
        )
    return candidates[:count]


def _write_manifest(selected: list[str], val: dict, *, seed: int, split: str) -> pathlib.Path:
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, vid in enumerate(selected):
        rec = val[vid]
        events = _to_events(rec["sentences"], rec["timestamps"])
        gold_path = GOLD_DIR / f"{vid}.json"
        gold_doc = {
            "schema": "activitynet_gold_events",
            "video_id": vid,
            "youtube_id": _youtube_id(vid),
            "duration_sec": round(float(rec["duration"]), 3),
            "events": events,
        }
        gold_path.write_text(json.dumps(gold_doc, indent=2) + "\n")
        entries.append({
            "index": i,
            "video_id": vid,
            "youtube_id": _youtube_id(vid),
            "video_path": f"data/activitynet/videos/{vid}.mp4",
            "duration_sec": gold_doc["duration_sec"],
            "event_count": len(events),
            "gold_path": f"data/eval_scenes/gold/{vid}.json",
        })

    manifest = {
        "schema": "eval_manifest_v1",
        "source": "activitynet_captions",
        "split": split,
        "seed": seed,
        "video_count": len(entries),
        "citation": (
            "Krishna et al., Dense-Captioning Events in Videos, ICCV 2017. "
            "Annotations: val_1.json from densevid/captions.zip"
        ),
        "videos": entries,
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = EVAL_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def _download_videos(manifest_path: pathlib.Path) -> None:
    manifest = json.loads(manifest_path.read_text())
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    for entry in manifest["videos"]:
        vid = entry["video_id"]
        dest = VIDEO_DIR / f"{vid}.mp4"
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[skip] {vid} already present")
            continue
        url = f"https://www.youtube.com/watch?v={entry['youtube_id']}"
        print(f"[yt-dlp] {vid} <- {url}")
        cmd = [
            "yt-dlp",
            "-f", "best[ext=mp4]/best",
            "--merge-output-format", "mp4",
            "-o", str(dest),
            url,
        ]
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as exc:
            print(f"[warn] failed {vid}: {exc}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build ActivityNet Captions eval manifest + gold")
    ap.add_argument("--count", type=int, default=30, help="validation videos to freeze")
    ap.add_argument("--max-duration", type=float, default=120.0,
                    help="skip videos longer than this (matches run.max_clip_seconds)")
    ap.add_argument("--min-duration", type=float, default=5.0)
    ap.add_argument("--min-events", type=int, default=2,
                    help="prefer videos with at least this many annotated events")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--split", default="val_1", choices=["val_1", "val_2"])
    ap.add_argument("--download-videos", action="store_true",
                    help="fetch MP4s with yt-dlp (many YouTube ids may be dead)")
    args = ap.parse_args()

    val_path = _ensure_annotations()
    if args.split != "val_1":
        alt = STAGING / f"{args.split}.json"
        if not alt.exists():
            subprocess.run(["unzip", "-o", str(STAGING / "captions.zip"),
                            f"{args.split}.json", "-d", str(STAGING)], check=True)
        val_path = alt

    val = json.loads(val_path.read_text())
    selected = _select_videos(
        val,
        count=args.count,
        max_duration=args.max_duration,
        min_duration=args.min_duration,
        min_events=args.min_events,
        seed=args.seed,
    )
    manifest_path = _write_manifest(selected, val, seed=args.seed, split=args.split)
    print(f"[write] {manifest_path}  ({len(selected)} videos)")
    print(f"[write] {GOLD_DIR}/  (gold JSON per video)")

    if args.download_videos:
        _download_videos(manifest_path)
        print(f"[done] videos under {VIDEO_DIR}")


if __name__ == "__main__":
    main()
