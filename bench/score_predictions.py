#!/usr/bin/env python3
"""Score saved bench predictions against ActivityNet gold labels."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval_metrics import aggregate_scores, score_video  # noqa: E402


def load_gold(path: pathlib.Path) -> list[dict]:
    doc = json.loads(path.read_text())
    return doc["events"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Score predictions JSONL against eval gold")
    ap.add_argument("predictions", type=pathlib.Path, help="predictions_*.jsonl from compare_models.py")
    ap.add_argument("--manifest", default=str(ROOT / "data/eval_scenes/manifest.json"))
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    manifest = json.loads(pathlib.Path(args.manifest).read_text())
    gold_by_vid = {
        v["video_id"]: load_gold(ROOT / v["gold_path"])
        for v in manifest["videos"]
    }

    by_model: dict[str, list[dict]] = {}
    json_valid: dict[str, list[bool]] = {}

    for line in args.predictions.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if not rec.get("measured", True):
            continue
        mid = rec["model_id"]
        vid = rec["video_id"]
        if vid not in gold_by_vid:
            continue
        scores = score_video(gold_by_vid[vid], rec.get("events") or [])
        by_model.setdefault(mid, []).append(scores)
        json_valid.setdefault(mid, []).append(bool(rec.get("json_valid")))

    summary = {}
    for mid, rows in sorted(by_model.items()):
        agg = aggregate_scores(rows)
        agg["json_valid_pct"] = 100.0 * sum(json_valid[mid]) / len(json_valid[mid])
        agg["n_videos"] = len(rows)
        summary[mid] = agg

    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"[write] {args.out}")


if __name__ == "__main__":
    main()
