"""Day 4 task 9 — measure tokens/latency for dense (timestamped JSON) captioning.

Usage: python scripts/measure_dense_budget.py
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
from caption_scenes import EVENTS_RESPONSE_SCHEMA, build_dense_prompt, load_config, sample_frames_in_scene  # noqa: E402
from llm_client import GemmaClient  # noqa: E402

VIDEO = "data/sample_short.mp4"
SCENE = (0.0, 12.0)
FRAME_COUNTS = [1, 4, 6, 8]
CONFIG = "config/default.yaml"


def main() -> None:
    cfg = load_config(CONFIG)
    template = cfg["caption"]["dense_prompt"]
    client = GemmaClient(
        model=cfg["model"]["name"], host=cfg["model"]["host"],
        temperature=0.0, num_ctx=cfg["model"]["num_ctx"],
    )
    if not client.is_available():
        raise SystemExit(f"Model '{client.model}' not reachable at {client.host}.")

    results = []
    for n in FRAME_COUNTS:
        samples = sample_frames_in_scene(VIDEO, *SCENE, n)
        paths = [p for p, _ in samples]
        prompt = build_dense_prompt(template, samples, *SCENE)
        stats = client.caption_json_with_stats(
            paths, prompt, json_schema=EVENTS_RESPONSE_SCHEMA,
        )
        row = {
            "frames": n,
            "wall_seconds": round(stats["wall_seconds"], 2),
            "prompt_tokens": stats["prompt_tokens"],
            "eval_tokens": stats["eval_tokens"],
            "frame_timestamps": [round(t, 2) for _, t in samples],
            "raw_preview": stats["text"][:240],
        }
        results.append(row)
        print(f"n={n:>2}  {row['wall_seconds']:6.2f}s  "
              f"prompt_tokens={row['prompt_tokens']}  eval_tokens={row['eval_tokens']}")

    out = pathlib.Path("outputs/day4_budget.json")
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n[write] {out}")


if __name__ == "__main__":
    main()
