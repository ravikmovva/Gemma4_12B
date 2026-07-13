"""Day 3 task 9 — measure tokens/latency per scene across frames_per_scene.

Ad-hoc measurement script (not part of the main CLI pipeline): captions one real scene
with an increasing number of sampled frames and records wall-clock latency plus
Ollama's own token counts, so `frames_per_scene` / `max_frames_per_scene` in
config/default.yaml can be picked from data instead of guessed. Findings get written
up in outputs/day3_findings.md.

Usage: python scripts/measure_frame_budget.py
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
from caption_scenes import sample_frames_in_scene  # noqa: E402
from llm_client import GemmaClient  # noqa: E402

VIDEO = "data/sample_short.mp4"
SCENE = (0.0, 12.0)  # the "Loading Bay" scene; one representative scene for the probe
PROMPT = "These frames are from one continuous shot, in order. Describe what happens."
FRAME_COUNTS = [1, 2, 4, 6, 8]  # spans today's default (4) and hard cap (8)


def main() -> None:
    client = GemmaClient()
    if not client.is_available():
        raise SystemExit(f"Model '{client.model}' not reachable at {client.host}. "
                         "Is Ollama running and the model pulled?")

    results = []
    for n in FRAME_COUNTS:
        samples = sample_frames_in_scene(VIDEO, *SCENE, n)
        paths = [p for p, _ in samples]
        stats = client.caption_with_stats(paths, PROMPT)
        row = {
            "frames": n,
            "wall_seconds": round(stats["wall_seconds"], 2),
            "prompt_tokens": stats["prompt_tokens"],
            "eval_tokens": stats["eval_tokens"],
            "caption": stats["text"],
        }
        results.append(row)
        print(f"n={n:>2}  {row['wall_seconds']:6.2f}s  "
              f"prompt_tokens={row['prompt_tokens']}  eval_tokens={row['eval_tokens']}")

    out = pathlib.Path("outputs/day3_budget.json")
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n[write] {out}")


if __name__ == "__main__":
    main()
