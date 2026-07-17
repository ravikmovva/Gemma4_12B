#!/usr/bin/env python3
"""bench/compare_models.py — inference-metrics comparison across local VLMs.

Day 6 (see PLAN_DAY6_MODEL_BENCH.md), efficiency half only: latency, tokens/sec, peak
memory, and does-it-fit. Quality (tIoU / SODA_c) is added later once a ground-truth eval
set is frozen.

Fairness by construction: scenes are detected once and the *same* sampled frames + the
*same* dense prompt are sent to every model, at the same num_ctx / temperature / seed.
Models are run one at a time and unloaded between runs, so peak memory is per-model, never
summed. Each model gets a discarded warm-up pass (pays load + compile) before measured trials.

Metrics come from Ollama's own response fields (eval_count, eval_duration, load_duration,
prompt_eval_count) and `ps()` (size vs size_vram → fit + CPU-spillover). Run on the machine
you intend to publish about; use --dry-run anywhere to exercise the plumbing without models.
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
    sample_frames_in_scene, load_scenes_json,
)
from scene_detect import detect_scenes, probe  # noqa: E402

CONFIG = ROOT / "config" / "default.yaml"
GIB = 1024 ** 3


# --------------------------------------------------------------------------- helpers
def _as_dict(obj) -> dict:
    """Normalize an Ollama response (pydantic object in new libs, dict in old)."""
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
    """Nanoseconds -> seconds, tolerating None."""
    return (v / 1e9) if isinstance(v, (int, float)) else None


def _pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


# --------------------------------------------------------------------------- Ollama I/O
class OllamaBackend:
    """Thin real backend. Kept behind a tiny interface so --dry-run can stub it."""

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
        """Peak footprint of the loaded model via `ollama ps` (size vs size_vram)."""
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
        """Free the model from memory so the next model's peak is measured cleanly."""
        try:
            self._c.generate(model=tag, prompt="", keep_alive=0)
        except Exception:
            pass


# --------------------------------------------------------------------------- one model
def bench_one(backend, model, scenes_inputs, *, num_ctx, temperature, seed,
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
            for images, prompt in scenes_inputs:
                w0 = time.perf_counter()
                resp = _as_dict(backend.chat(tag, images, prompt, num_ctx, temperature, seed, schema))
                wall = time.perf_counter() - w0
                if first:
                    load_s = _ns(resp.get("load_duration"))
                    mem = backend.mem(tag)     # snapshot while loaded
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
    except Exception as e:  # a model that OOMs / errors is a valid, publishable finding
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


# --------------------------------------------------------------------------- inputs
def build_inputs(video, cfg, scenes, *, cap_scenes=0):
    """Sample frames once per scene and build the dense prompt — shared by all models."""
    cap_cfg = cfg["caption"]
    n = pick_frame_count(cap_cfg["frames_per_scene"], cap_cfg["max_frames_per_scene"])
    template = cap_cfg["dense_prompt"]
    if cap_scenes and cap_scenes > 0:
        scenes = scenes[:cap_scenes]
    inputs = []
    for (start, end) in scenes:
        frames = sample_frames_in_scene(video, start, end, n)   # persisted JPEGs, reused for all
        prompt = build_dense_prompt(template, frames, start, end)
        inputs.append(([p for p, _ in frames], prompt))
    return inputs


# --------------------------------------------------------------------------- table
def print_table(rows: list[dict], num_ctx: int) -> None:
    cols = [
        ("model", lambda r: r["id"]),
        ("fit", lambda r: r["fit"]),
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
    """Fake backend for --dry-run: Ollama-shaped responses, no server needed."""
    PROFILE = {  # per-model: (rel speed tok/s, size_gb, vram_gb) — g31 shows spillover
        "g12": (55.0, 7.8, 7.8),
        "g31": (14.0, 31.0, 27.5),
        "q32": (28.0, 18.0, 18.0),
    }

    def available(self, tag): return True

    def chat(self, tag, images, prompt, num_ctx, temperature, seed, schema):
        mid = _guess_id(tag)
        spd, _, _ = self.PROFILE.get(mid, (30.0, 10.0, 10.0))
        ptoks = 300 * len(images) + len(prompt) // 4          # ~image + text tokens
        etoks = 60
        eval_s = etoks / spd
        time.sleep(0.002)                                     # keep the smoke test fast
        return {
            "message": {"content": json.dumps({"events": [
                {"event": "stub event", "start_time": 0.0, "end_time": 1.0}]})},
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
    if "31" in t: return "g31"
    if "qwen" in t or "32" in t: return "q32"
    return "g12"


# --------------------------------------------------------------------------- main
def load_config(path=CONFIG) -> dict:
    return yaml.safe_load(pathlib.Path(path).read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare local VLMs on inference metrics")
    ap.add_argument("--video", default="data/sample_short.mp4")
    ap.add_argument("--scenes", default=None, help="existing scenes.json (skip detection)")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--trials", type=int, default=None, help="override bench.trials")
    ap.add_argument("--cap-scenes", type=int, default=0, help="use only the first N scenes")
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

    info = probe(args.video)
    scenes = load_scenes_json(args.scenes) if args.scenes else detect_scenes(args.video, info=info)
    print(f"[input] {args.video}  ({info.duration:.1f}s)  ->  {len(scenes)} scenes")

    inputs = build_inputs(args.video, cfg, scenes, cap_scenes=args.cap_scenes)
    print(f"[input] {len(inputs)} scenes x {len(inputs[0][0])} frames, identical for every model")
    print(f"[protocol] warmup={warmup} discarded, {trials} measured trials, "
          f"num_ctx={num_ctx}, temp={temperature}, seed={seed}, one model at a time\n")

    backend = StubBackend() if args.dry_run else OllamaBackend(cfg["model"]["host"])

    rows = []
    for m in models:
        print(f"[run] {m['id']}  ({m['tag']})  {m.get('note','')}")
        row = bench_one(backend, m, inputs, num_ctx=num_ctx, temperature=temperature,
                        seed=seed, trials=trials, warmup=warmup, schema=EVENTS_RESPONSE_SCHEMA)
        rows.append(row)
        if row["fit"] != "yes":
            print(f"      -> {row['fit']}")

    print_table(rows, num_ctx)

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "generated": stamp,
        "video": args.video,
        "scene_count": len(inputs),
        "frames_per_scene": len(inputs[0][0]),
        "protocol": {"trials": trials, "warmup": warmup, "seed": seed,
                     "num_ctx": num_ctx, "temperature": temperature,
                     "dry_run": args.dry_run},
        "results": rows,
    }
    (out_dir / f"summary_{stamp}.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out_dir / f"raw_{stamp}.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"\n[write] {out_dir}/summary_{stamp}.json")


if __name__ == "__main__":
    main()
