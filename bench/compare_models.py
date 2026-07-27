#!/usr/bin/env python3
"""bench/compare_models.py — compare local VLMs on efficiency and quality.

Fairness by construction: scenes are detected once and the *same* sampled frames + the
*same* dense prompt are sent to every model, at the same num_ctx / temperature / seed.
Models are run one at a time and unloaded between runs.

Modes:
  Single video (default):  --video data/sample_short.mp4
  ActivityNet eval set:    --eval-manifest data/eval_scenes/manifest.json

Efficiency: latency, tokens/sec, peak memory (Ollama ps).
Quality (eval mode): tIoU, SODA_c vs frozen gold in data/eval_scenes/gold/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import statistics
import sys
import time

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from caption_scenes import (  # noqa: E402
    EVENTS_RESPONSE_SCHEMA, build_dense_prompt, pick_frame_count,
    sample_frames_in_scene, load_scenes_json, parse_events, merge_events, merge_config,
)
from eval_metrics import aggregate_scores, score_video  # noqa: E402
from scene_detect import detect_scenes, probe  # noqa: E402

CONFIG = ROOT / "config/default.yaml"
GIB = 1024 ** 3


# --------------------------------------------------------------------------- helpers
def _as_dict(obj) -> dict:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return {k: getattr(obj, k) for k in dir(obj) if not k.startswith("_")}


def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _ns(v):
    return (v / 1e9) if isinstance(v, (int, float)) else None


def _pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


# --------------------------------------------------------------------------- Ollama I/O
class OllamaBackend:
    def __init__(self, host: str):
        import ollama
        self._c = ollama.Client(host=host)

    def available(self, tag: str) -> bool:
        try:
            listing = _as_dict(self._c.list())
            names = {(_get(m, "model") or _get(m, "name") or "") for m in listing.get("models", [])}
            return tag in names or any(tag.split(":")[0] in n for n in names)
        except Exception:
            return False

    def chat(self, tag, images, prompt, num_ctx, temperature, seed, schema):
        return self._c.chat(
            model=tag,
            messages=[{"role": "user", "content": prompt, "images": list(images)}],
            format=schema,
            options={"temperature": temperature, "num_ctx": num_ctx, "seed": seed},
        )

    def mem(self, tag: str) -> dict:
        try:
            ps = _as_dict(self._c.ps())
            for m in ps.get("models", []):
                name = _get(m, "model") or _get(m, "name") or ""
                if name == tag or tag.split(":")[0] in name:
                    size = _get(m, "size") or 0
                    vram = _get(m, "size_vram")
                    vram = vram if vram is not None else size
                    return {"size_gb": size / GIB, "vram_gb": vram / GIB,
                            "cpu_spillover": vram < size * 0.98}
        except Exception:
            pass
        return {"size_gb": None, "vram_gb": None, "cpu_spillover": None}

    def unload(self, tag: str) -> None:
        try:
            self._c.generate(model=tag, prompt="", keep_alive=0)
        except Exception:
            pass


def _response_events(resp: dict, scene_start: float, scene_end: float) -> tuple[list[dict], bool, str | None]:
    """Parse structured events from an Ollama chat response."""
    msg = resp.get("message") or {}
    raw = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
    if not raw:
        return [], False, "empty response"
    try:
        return parse_events(raw, scene_start, scene_end), True, None
    except ValueError as e:
        return [], False, str(e)


# --------------------------------------------------------------------------- inputs
def build_scene_inputs(video, cfg, scenes, *, cap_scenes=0):
    cap_cfg = cfg["caption"]
    n = pick_frame_count(cap_cfg["frames_per_scene"], cap_cfg["max_frames_per_scene"])
    template = cap_cfg["dense_prompt"]
    if cap_scenes and cap_scenes > 0:
        scenes = scenes[:cap_scenes]
    out = []
    for idx, (start, end) in enumerate(scenes):
        frames = sample_frames_in_scene(video, start, end, n)
        prompt = build_dense_prompt(template, frames, start, end)
        out.append({
            "scene_index": idx,
            "start": start,
            "end": end,
            "images": [p for p, _ in frames],
            "prompt": prompt,
        })
    return out


def load_eval_manifest(path: pathlib.Path) -> list[dict]:
    doc = json.loads(path.read_text())
    entries = []
    for v in doc["videos"]:
        video_path = ROOT / v["video_path"]
        if not video_path.exists():
            continue
        gold_path = ROOT / v["gold_path"]
        if not gold_path.exists():
            continue
        entries.append({**v, "video_path": str(video_path), "gold_path": str(gold_path)})
    return entries


def load_gold_events(path: str) -> list[dict]:
    return json.loads(pathlib.Path(path).read_text())["events"]


# --------------------------------------------------------------------------- bench (single video)
def bench_one(backend, model, scene_inputs, *, num_ctx, temperature, seed,
              trials, warmup, schema) -> dict:
    tag, mid = model["tag"], model["id"]
    row = {"id": mid, "tag": tag, "note": model.get("note", ""), "fit": "yes"}

    if not backend.available(tag):
        row["fit"] = "not pulled"
        return row

    calls: list[dict] = []
    mem = {"size_gb": None, "vram_gb": None, "cpu_spillover": None}
    load_s = None
    truncations = 0
    first = True
    try:
        for t in range(warmup + trials):
            measured = t >= warmup
            for sc in scene_inputs:
                w0 = time.perf_counter()
                resp = _as_dict(backend.chat(
                    tag, sc["images"], sc["prompt"], num_ctx, temperature, seed, schema))
                wall = time.perf_counter() - w0
                if first:
                    load_s = _ns(resp.get("load_duration"))
                    mem = backend.mem(tag)
                    first = False
                if measured:
                    et = resp.get("eval_count")
                    ed = _ns(resp.get("eval_duration"))
                    pt = resp.get("prompt_eval_count")
                    if isinstance(pt, (int, float)) and pt >= num_ctx * 0.98:
                        truncations += 1
                    calls.append({
                        "wall_s": wall,
                        "eval_tokens": et,
                        "tok_per_s": (et / ed) if (et and ed) else None,
                        "prompt_tokens": pt,
                    })
    except Exception as e:
        row["fit"] = f"error: {type(e).__name__}"
        row["error"] = str(e)[:200]
    finally:
        backend.unload(tag)

    lat = [c["wall_s"] for c in calls]
    toks = [c["tok_per_s"] for c in calls if c["tok_per_s"]]
    ptoks = [c["prompt_tokens"] for c in calls if isinstance(c["prompt_tokens"], (int, float))]
    row.update({
        "n_calls": len(calls),
        "load_s": round(load_s, 2) if load_s else None,
        "peak_gb": round(mem["size_gb"], 2) if mem["size_gb"] else None,
        "vram_gb": round(mem["vram_gb"], 2) if mem["vram_gb"] else None,
        "cpu_spillover": mem["cpu_spillover"],
        "lat_p50_s": round(_pct(lat, 0.50), 2) if lat else None,
        "lat_p95_s": round(_pct(lat, 0.95), 2) if lat else None,
        "lat_mean_s": round(statistics.mean(lat), 2) if lat else None,
        "gen_tok_per_s": round(statistics.mean(toks), 1) if toks else None,
        "ctx_tokens_mean": round(statistics.mean(ptoks)) if ptoks else None,
        "ctx_tokens_max": max(ptoks) if ptoks else None,
        "truncation_events": truncations,
    })
    return row


# --------------------------------------------------------------------------- bench (eval manifest)
def bench_one_eval(
    backend, model, eval_entries, cfg, *, num_ctx, temperature, seed,
    trials, warmup, schema, cap_scenes=0,
) -> tuple[dict, list[dict]]:
    """Run model on eval manifest; return summary row + prediction records."""
    tag, mid = model["tag"], model["id"]
    row = {"id": mid, "tag": tag, "note": model.get("note", ""), "fit": "yes"}
    predictions: list[dict] = []

    if not backend.available(tag):
        row["fit"] = "not pulled"
        return row, predictions

    calls: list[dict] = []
    quality_rows: list[dict] = []
    mem = {"size_gb": None, "vram_gb": None, "cpu_spillover": None}
    load_s = None
    truncations = 0
    first = True

    try:
        for t in range(warmup + trials):
            measured = t >= warmup
            for entry in eval_entries:
                video = entry["video_path"]
                vid = entry["video_id"]
                info = probe(video)
                scenes = detect_scenes(video, info=info)
                scene_inputs = build_scene_inputs(video, cfg, scenes, cap_scenes=cap_scenes)

                video_events: list[dict] = []
                scene_ok = 0
                parse_errors: list[str] = []
                wall_total = 0.0

                for sc in scene_inputs:
                    w0 = time.perf_counter()
                    resp = _as_dict(backend.chat(
                        tag, sc["images"], sc["prompt"], num_ctx, temperature, seed, schema))
                    wall = time.perf_counter() - w0
                    wall_total += wall

                    if first:
                        load_s = _ns(resp.get("load_duration"))
                        mem = backend.mem(tag)
                        first = False

                    events, ok, err = _response_events(resp, sc["start"], sc["end"])
                    if ok:
                        scene_ok += 1
                        video_events.extend(events)
                    elif err:
                        parse_errors.append(f"scene {sc['scene_index']}: {err}")

                    if measured:
                        et = resp.get("eval_count")
                        ed = _ns(resp.get("eval_duration"))
                        pt = resp.get("prompt_eval_count")
                        if isinstance(pt, (int, float)) and pt >= num_ctx * 0.98:
                            truncations += 1
                        calls.append({
                            "wall_s": wall,
                            "eval_tokens": et,
                            "tok_per_s": (et / ed) if (et and ed) else None,
                            "prompt_tokens": pt,
                        })

                video_events = merge_events(video_events, **merge_config(cfg["caption"]))
                json_valid = scene_ok == len(scene_inputs) and len(scene_inputs) > 0
                pred_rec = {
                    "model_id": mid,
                    "model_tag": tag,
                    "video_id": vid,
                    "trial": t,
                    "measured": measured,
                    "events": video_events,
                    "json_valid": json_valid,
                    "scene_count": len(scene_inputs),
                    "scenes_parsed": scene_ok,
                    "parse_errors": parse_errors,
                    "wall_s": round(wall_total, 3),
                }
                predictions.append(pred_rec)

                if measured:
                    gold = load_gold_events(entry["gold_path"])
                    q = score_video(gold, video_events)
                    quality_rows.append(q)
                    print(f"      {vid}  scenes={len(scene_inputs)}  events={len(video_events)}  "
                          f"soda_c={q['soda_c']:.3f}  tiou={q['tiou_mean']:.3f}")

    except Exception as e:
        row["fit"] = f"error: {type(e).__name__}"
        row["error"] = str(e)[:200]
    finally:
        backend.unload(tag)

    lat = [c["wall_s"] for c in calls]
    toks = [c["tok_per_s"] for c in calls if c["tok_per_s"]]
    ptoks = [c["prompt_tokens"] for c in calls if isinstance(c["prompt_tokens"], (int, float))]
    row.update({
        "n_calls": len(calls),
        "n_videos": len(eval_entries),
        "load_s": round(load_s, 2) if load_s else None,
        "peak_gb": round(mem["size_gb"], 2) if mem["size_gb"] else None,
        "vram_gb": round(mem["vram_gb"], 2) if mem["vram_gb"] else None,
        "cpu_spillover": mem["cpu_spillover"],
        "lat_p50_s": round(_pct(lat, 0.50), 2) if lat else None,
        "lat_p95_s": round(_pct(lat, 0.95), 2) if lat else None,
        "lat_mean_s": round(statistics.mean(lat), 2) if lat else None,
        "gen_tok_per_s": round(statistics.mean(toks), 1) if toks else None,
        "ctx_tokens_mean": round(statistics.mean(ptoks)) if ptoks else None,
        "ctx_tokens_max": max(ptoks) if ptoks else None,
        "truncation_events": truncations,
    })

    if quality_rows:
        qagg = aggregate_scores(quality_rows)
        measured_preds = [p for p in predictions if p["measured"]]
        row.update({
            "tiou_mean": round(qagg["tiou_mean"], 4),
            "tiou_f1": round(qagg["tiou_f1"], 4),
            "soda_c": round(qagg["soda_c"], 4),
            "json_valid_pct": round(
                100.0 * sum(p["json_valid"] for p in measured_preds) / len(measured_preds), 1),
        })

    return row, predictions


# --------------------------------------------------------------------------- tables
def print_table(rows: list[dict], num_ctx: int, *, quality: bool = False) -> None:
    cols = [
        ("model", lambda r: r["id"]),
        ("fit", lambda r: r["fit"]),
    ]
    if quality:
        cols += [
            ("soda_c", lambda r: r.get("soda_c")),
            ("tiou", lambda r: r.get("tiou_mean")),
            ("json%", lambda r: r.get("json_valid_pct")),
        ]
    cols += [
        ("peak GB", lambda r: r.get("peak_gb")),
        ("vram GB", lambda r: r.get("vram_gb")),
        ("spill", lambda r: {True: "YES", False: "no", None: "?"}.get(r.get("cpu_spillover"))),
        ("load s", lambda r: r.get("load_s")),
        ("lat p50", lambda r: r.get("lat_p50_s")),
        ("lat p95", lambda r: r.get("lat_p95_s")),
        ("tok/s", lambda r: r.get("gen_tok_per_s")),
        ("ctx tok", lambda r: r.get("ctx_tokens_mean")),
        ("trunc", lambda r: r.get("truncation_events")),
    ]
    widths = [max(len(h), 7) for h, _ in cols]
    header = "  ".join(h.ljust(w) for (h, _), w in zip(cols, widths))
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        line = "  ".join(str(f(r) if f(r) is not None else "-").ljust(w)
                         for (_, f), w in zip(cols, widths))
        print(line)
    print(f"\n(context budget num_ctx={num_ctx}; trunc = calls whose prompt neared that limit)")


# --------------------------------------------------------------------------- dry run
class StubBackend:
    PROFILE = {
        "g12": (55.0, 7.8, 7.8),
        "g31": (14.0, 31.0, 27.5),
        "q32": (28.0, 18.0, 18.0),
    }

    def available(self, tag): return True

    def chat(self, tag, images, prompt, num_ctx, temperature, seed, schema):
        mid = _guess_id(tag)
        spd, _, _ = self.PROFILE.get(mid, (30.0, 10.0, 10.0))
        ptoks = 300 * len(images) + len(prompt) // 4
        etoks = 60
        eval_s = etoks / spd
        time.sleep(0.002)
        return {
            "message": {"content": json.dumps({"events": [
                {"event": "stub event in scene", "start_time": 1.0, "end_time": 5.0}]})},
            "load_duration": int(2.0e9),
            "total_duration": int((eval_s + 0.3) * 1e9),
            "prompt_eval_count": ptoks,
            "eval_count": etoks,
            "eval_duration": int(eval_s * 1e9),
        }

    def mem(self, tag):
        _, size, vram = self.PROFILE.get(_guess_id(tag), (0, 10.0, 10.0))
        return {"size_gb": size, "vram_gb": vram, "cpu_spillover": vram < size * 0.98}

    def unload(self, tag): pass


def _guess_id(tag: str) -> str:
    t = tag.lower()
    if "31" in t:
        return "g31"
    if "qwen" in t or "32" in t:
        return "q32"
    return "g12"


# --------------------------------------------------------------------------- main
def load_config(path=CONFIG) -> dict:
    return yaml.safe_load(pathlib.Path(path).read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare local VLMs on efficiency and quality")
    ap.add_argument("--video", default="data/sample_short.mp4")
    ap.add_argument("--eval-manifest", default=None,
                    help="ActivityNet eval manifest (enables quality scoring)")
    ap.add_argument("--scenes", default=None, help="existing scenes.json (skip detection)")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--trials", type=int, default=None, help="override bench.trials")
    ap.add_argument("--cap-scenes", type=int, default=0, help="use only the first N scenes per video")
    ap.add_argument("--cap-videos", type=int, default=0, help="use only the first N eval videos")
    ap.add_argument("--models", default=None, help="comma-separated model ids to include")
    ap.add_argument("--out-dir", default="bench/results")
    ap.add_argument("--dry-run", action="store_true", help="use a stub backend (no Ollama)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    bench_cfg = cfg.get("bench", {})
    models = bench_cfg.get("models", [])
    if args.models:
        want = {m.strip() for m in args.models.split(",")}
        models = [m for m in models if m["id"] in want]
    if not models:
        raise SystemExit("No models configured. Add a `bench:` block to config/default.yaml.")

    trials = args.trials if args.trials is not None else bench_cfg.get("trials", 3)
    warmup = bench_cfg.get("warmup", 1)
    seed = bench_cfg.get("seed", 1234)
    num_ctx = cfg["model"]["num_ctx"]
    temperature = cfg["model"]["temperature"]

    eval_manifest = args.eval_manifest or bench_cfg.get("eval_set")
    eval_mode = bool(eval_manifest)
    backend = StubBackend() if args.dry_run else OllamaBackend(cfg["model"]["host"])

    all_predictions: list[dict] = []
    rows: list[dict] = []

    if eval_mode:
        manifest_path = pathlib.Path(eval_manifest)
        if not manifest_path.is_absolute():
            manifest_path = ROOT / manifest_path
        eval_entries = load_eval_manifest(manifest_path)
        if args.cap_videos and args.cap_videos > 0:
            eval_entries = eval_entries[:args.cap_videos]
        if not eval_entries:
            raise SystemExit(f"No eval videos with MP4 + gold found via {manifest_path}")

        print(f"[eval] {manifest_path.name}  ->  {len(eval_entries)} videos with local MP4")
        print(f"[protocol] warmup={warmup} discarded, {trials} measured trials, "
              f"num_ctx={num_ctx}, temp={temperature}, seed={seed}, one model at a time\n")

        for m in models:
            print(f"[run] {m['id']}  ({m['tag']})  {m.get('note','')}")
            row, preds = bench_one_eval(
                backend, m, eval_entries, cfg,
                num_ctx=num_ctx, temperature=temperature, seed=seed,
                trials=trials, warmup=warmup, schema=EVENTS_RESPONSE_SCHEMA,
                cap_scenes=args.cap_scenes,
            )
            rows.append(row)
            all_predictions.extend(preds)
            if row["fit"] != "yes":
                print(f"      -> {row['fit']}")

        input_label = str(manifest_path)
        scene_count = sum(p["scene_count"] for p in all_predictions if p["measured"]) // max(1, trials)
        frames_per_scene = cfg["caption"]["frames_per_scene"]
    else:
        info = probe(args.video)
        scenes = load_scenes_json(args.scenes) if args.scenes else detect_scenes(args.video, info=info)
        scene_inputs = build_scene_inputs(args.video, cfg, scenes, cap_scenes=args.cap_scenes)
        print(f"[input] {args.video}  ({info.duration:.1f}s)  ->  {len(scenes)} scenes")
        print(f"[input] {len(scene_inputs)} scenes x {len(scene_inputs[0]['images'])} frames")
        print(f"[protocol] warmup={warmup} discarded, {trials} measured trials, "
              f"num_ctx={num_ctx}, temp={temperature}, seed={seed}, one model at a time\n")

        for m in models:
            print(f"[run] {m['id']}  ({m['tag']})  {m.get('note','')}")
            row = bench_one(
                backend, m, scene_inputs, num_ctx=num_ctx, temperature=temperature,
                seed=seed, trials=trials, warmup=warmup, schema=EVENTS_RESPONSE_SCHEMA,
            )
            rows.append(row)
            if row["fit"] != "yes":
                print(f"      -> {row['fit']}")

        input_label = args.video
        scene_count = len(scene_inputs)
        frames_per_scene = len(scene_inputs[0]["images"]) if scene_inputs else 0

    print_table(rows, num_ctx, quality=eval_mode)

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "generated": stamp,
        "mode": "eval" if eval_mode else "single_video",
        "input": input_label,
        "scene_count": scene_count,
        "frames_per_scene": frames_per_scene,
        "protocol": {
            "trials": trials, "warmup": warmup, "seed": seed,
            "num_ctx": num_ctx, "temperature": temperature,
            "dry_run": args.dry_run,
        },
        "results": rows,
    }
    (out_dir / f"summary_{stamp}.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out_dir / f"raw_{stamp}.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    if all_predictions:
        pred_path = out_dir / f"predictions_{stamp}.jsonl"
        with pred_path.open("w") as f:
            for p in all_predictions:
                f.write(json.dumps(p) + "\n")
        print(f"\n[write] {pred_path}")

    print(f"[write] {out_dir}/summary_{stamp}.json")


if __name__ == "__main__":
    main()
