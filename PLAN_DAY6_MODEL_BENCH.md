# Day 6 Plan — The Model Bake-Off (publishable comparison)

**Theme:** With the pipeline built (Days 1–5), run a *controlled, reproducible* comparison of
three locally-runnable VLMs on the same dense-video-captioning task, and report where each
one bottlenecks — in quality, latency, and memory. Written to be **publication-grade**:
fixed inputs, pinned versions, repeated trials, released harness.

**Prerequisite:** Days 2–5 done — scene detection, per-scene captioning, temporal grounding,
and the eval harness (tIoU / SODA_c) must exist. This day compares *models*, not stages.

---

## 1. Research question

> On a single 48 GB Apple-Silicon machine, how do a small baseline and two larger models
> trade off caption **quality**, **latency**, and **memory** for local dense video captioning —
> and what is each one's binding bottleneck?

**Design honesty (state this in the paper):** the three configs differ in size *and*
quantization, so this is an **"as-you'd-actually-deploy-on-48 GB" comparison, not a clean
architecture ablation.** Every config is the best that fits the hardware. We do not claim to
isolate parameter count from quantization; we claim to characterize realistic local choices.

---

## 2. The models under test

| ID | Model | Quant | Approx weights | 48 GB fit | Role |
|----|-------|-------|----------------|-----------|------|
| `g12` | Gemma 4 12B | Q4 (MLX) | ~7–8 GB | comfortable | baseline (current pipeline) |
| `g31` | Gemma 4 31B (dense) | **Q8** | ~31 GB | **tight** — run solo, watch spillover | "does bigger help?" |
| `q32` | Qwen3-VL 32B | Q4 | ~18 GB | comfortable | cross-family check |

All three: native video/image input, 256K-class context, run locally via Ollama (Metal).
Pin exact tags **and digests** at run time — a silent model swap invalidates the whole table.

---

## 3. Objectives (Definition of Done)

- [x] `bench/compare_models.py` runs the identical scene set + prompt through all three, one
      model at a time, and writes `bench/results/predictions_*.jsonl` + `summary_*.json`.
- [x] Per-model **efficiency** captured: load time, latency p50/p95 per scene, tokens/sec,
      peak unified memory, context-truncation count, CPU-spillover flag.
- [x] Per-scene **quality** scored against a frozen ground-truth set: tIoU, SODA_c,
      JSON-format validity (`bench/score_predictions.py` for re-scoring). Domain-term accuracy
      deferred — ActivityNet gold has no incident taxonomy.
- [ ] Every run is reproducible: fixed seed, pinned tags+digests, recorded versions, N≥3 trials.
- [ ] Publication artifacts generated: results table, quality-vs-latency Pareto plot,
      peak-memory bar chart, and a reproducibility appendix.

---

## 4. Controlled protocol (what makes it publishable)

**Held constant across models:**
- Same scene set (from `scene_detect.py`), same frames per scene, same sampling seed.
- Same prompt and output schema; same decoding params (`temperature=0.2`, fixed seed).
- Same machine, same OS, nothing else running (measure a cold baseline of free memory first).

**Varied (the independent variable):** the model + its as-deployed quant only.

**Trial discipline:**
- One model loaded at a time; unload fully between models (peak memory is per-model, not summed).
- 1 warm-up pass (discarded — first call pays load + compile cost), then **N ≥ 3** measured passes.
- Report **mean ± std**; never a single number. Flag any run where memory forced CPU offload.

**Ground truth:**
- Freeze an eval set of **≥ 30 videos** from **ActivityNet Captions** (`val_1.json`): dense,
  timestamped sentence descriptions per video (Krishna et al., ICCV 2017). Build with
  `python scripts/prepare_activitynet_eval.py` — annotations are public; MP4s via yt-dlp.
- Lock `data/eval_scenes/manifest.json` + `gold/`; never tune prompts or models on it.
- Optional: score against `val_2.json` as a second annotator stream for agreement bounds.

---

## 5. Metrics & what each reveals

| Metric | Answers | Bottleneck it exposes |
|--------|---------|-----------------------|
| SODA_c, tIoU | is the caption right, and right *in time*? | quality ceiling |
| JSON-valid %, domain-term acc. | is it usable downstream? | instruction-following |
| latency p50/p95, tokens/sec | is it fast enough per scene? | compute / bandwidth |
| peak unified memory | does it fit, and with how much headroom? | memory wall |
| truncation count | did context silently drop frames? | context limit |
| CPU-spillover flag | did it fall off the GPU mid-run? | the 48 GB ceiling |

---

## 6. Tasks (time-boxed)

| # | Task | Est. | Output |
|---|------|------|--------|
| 1 | Pull `g31` (31B Q8) and `q32` (Qwen3-VL 32B Q4); record tags + digests | 30m | models available |
| 2 | Freeze ActivityNet Captions eval subset (≥30 val videos, ≤120s) | 30m | `data/eval_scenes/` |
| 3 | `bench/compare_models.py`: model-agnostic loop, per-run metrics logging | 2h | harness |
| 4 | Memory/latency instrumentation (peak RSS + Metal, tokens/sec, timers) | 1h | efficiency capture |
| 5 | Wire existing tIoU/SODA_c scorers onto the harness output | 1h | quality capture |
| 6 | Run N≥3 trials per model, one model at a time; watch `g31` for spillover | 1–2h | `results/*.jsonl` |
| 7 | Aggregate → results table + Pareto plot + memory bars | 1h | figures |
| 8 | Write reproducibility appendix (hw, versions, seeds, tags, digests) | 45m | appendix |
| 9 | Review: are conclusions supported by the variance? | 30m | sign-off |

---

## 7. Acceptance criteria

- Table is filled with **mean ± std over N≥3**, not single points.
- `g31` either fits and reports a memory headroom number, or is honestly recorded as
  spilling to CPU / truncating — both are valid, publishable findings.
- Conclusions survive the variance: if two models overlap within error bars, we say
  "no significant difference," not a false winner.
- The harness + eval set + configs are released so a reader can reproduce a row.

---

## 8. What we expect to find (hypotheses to test, not assume)

- `g31` Q8 gives the best quality **but** hits the memory wall first and is slowest —
  the likely bottleneck is memory/latency, not quality.
- `q32` Q4 lands between on quality at much better memory headroom — possibly the best
  quality-per-GB on this machine.
- `g12` is fastest and lightest; its bottleneck is quality on hard/cluttered scenes.
- Net: on 48 GB the binding constraint is **memory + latency, not intelligence** — which,
  if true, is the paper's headline.

---

## 9. Threats to validity (put these in the paper)

- **Quant confound:** size and quantization vary together; no clean parameter ablation.
- **Single machine / single run environment:** results are hardware-specific.
- **Small eval set:** ≥30 scenes bounds statistical power; report CIs, avoid overclaiming.
- **Prompt sensitivity:** one prompt; a different prompt could reorder models.
- **Metric limits:** SODA_c/tIoU are proxies; include qualitative examples too.

---

## 10. Config addition (`config/default.yaml`)

```yaml
bench:
  models:
    - {id: g12, tag: "gemma4:12b-mlx",        quant: q4, note: "baseline"}
    - {id: g31, tag: "gemma4:31b-q8",         quant: q8, note: "tight on 48GB — run solo"}
    - {id: q32, tag: "qwen3-vl:32b-q4",       quant: q4, note: "cross-family"}
  trials: 3            # measured passes after 1 discarded warm-up
  seed: 1234
  eval_set: "data/eval_scenes/"   # frozen ground truth, never tuned on
```

---

## 11. Next

Feed the winner (or the Pareto-optimal choice) back as the pipeline default via config —
no code change, just the model tag. If quality is the bottleneck rather than memory, that's
the trigger to consider the Day-5 fine-tuning path on the chosen base.
