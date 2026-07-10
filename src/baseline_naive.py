"""Day 1 baseline — the deliberately naive take.

Sample frames at a fixed rate, hand the whole pile to Gemma, ask for a description.
This is the version everyone imagines. Running it exposes the three gaps we build the
rest of the week to fix:

  1. Context blow-up  — long clips exceed the model's context.
  2. No "when"        — the caption has no timestamps.
  3. Blind sampling   — fixed-rate frames waste tokens on still scenes, miss fast events.

Do NOT fix these here. Just run it and record what breaks (see PLAN_DAY1.md).
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import cv2
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from llm_client import GemmaClient  # noqa: E402

PROMPT = "Describe everything that happens in this video."


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def sample_uniform(video: str, fps: float, max_frames: int, out_dir: pathlib.Path) -> list[str]:
    """Extract frames at a fixed rate. Naive on purpose."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / src_fps if src_fps else 0
    step = max(int(round(src_fps / fps)), 1)

    frames, idx, saved = [], 0, 0
    while saved < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            fn = out_dir / f"frame_{saved:05d}.jpg"
            cv2.imwrite(str(fn), frame)
            frames.append(str(fn))
            saved += 1
        idx += 1
    cap.release()

    print(f"[info] source ~{duration:.0f}s @ {src_fps:.0f}fps; "
          f"sampled {len(frames)} frames (cap={max_frames}).")
    if duration > 0 and len(frames) >= max_frames:
        print("[warn] hit the frame cap — on a long clip this is exactly the "
              "context/coverage gap Day 1 is meant to expose.")
    return frames


def main() -> None:
    ap = argparse.ArgumentParser(description="Day 1 naive dense-captioning baseline")
    ap.add_argument("--video", required=True, help="path to a SHORT clip (see config max_clip_seconds)")
    ap.add_argument("--config", default="config/default.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    client = GemmaClient(
        model=cfg["model"]["name"], host=cfg["model"]["host"],
        temperature=cfg["model"]["temperature"], num_ctx=cfg["model"]["num_ctx"],
    )
    if not client.is_available():
        raise SystemExit(f"Model '{client.model}' not reachable at {client.host}. "
                         "Is Ollama running and the model pulled? Try scripts/check_env.py")

    frame_dir = pathlib.Path(cfg["paths"]["output_dir"]) / "day1_frames"
    frames = sample_uniform(
        args.video, cfg["sampling"]["fps"], cfg["sampling"]["max_frames"], frame_dir,
    )
    if not frames:
        raise SystemExit("No frames sampled — check the video path.")

    print(f"[info] captioning {len(frames)} frames with {client.model} ...")
    caption = client.caption(frames, PROMPT)

    print("\n===== NAIVE CAPTION =====")
    print(caption)
    print("=========================")
    print("\nNow open PLAN_DAY1.md and record: (1) is it fluent? (2) any timestamps? "
          "(3) what happened on the full-hour clip? Write it to outputs/day1_findings.md.")


if __name__ == "__main__":
    main()
