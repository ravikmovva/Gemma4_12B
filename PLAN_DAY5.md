# Day 5 Plan — Friday: Fit the Model in the Box

**Theme:** Days 3–4 proved the captioning pipeline works at `frames_per_scene=4`, but Day 4 also
showed that four sparse anchors are not enough to recover multiple events on busy, long single
scenes (`5mins.mp4` stayed one event; `outputs/day4_findings.md` §2). The lever is **more frames
per scene** — and that pushes **VRAM**, not `num_ctx` (Day 4 had ~600 prompt tokens vs.
16,384 context). Day 5 quantizes the model so a 24GB single-GPU box keeps enough headroom for
vision tokens + KV cache at higher frame counts, then re-measures quality and the safe
`frames_per_scene` ceiling.

**Owner:** Ravi (engineer) · **Reviewer:** Jeff (architect) · **Stakeholder:** Sergei (PM)

**Carries forward:** Day 4's dense JSON events and timestamped prompts are reused unchanged —
today only swaps the **model build** and raises the **frame budget** under measurement. Gap 2 on
`5mins.mp4` is the acceptance bar for "did quantization buy us enough room to matter?"

---

## 1. The idea in one line

Full-precision weights (~20–24 GB FP16) leave almost no room for multi-image vision encoding on a
24 GB card. A 4-bit build (~7–8 GB) frees ~15 GB for frames and cache — enough to try `n=8`,
`n=12`, maybe `n=16` and see whether dense events actually multiply on the clips Day 4 couldn't
split.

```
config/default.yaml ──▶ pick model variant (fp16 / Q8 / Q4)
                              │
                              ▼
               measure VRAM + latency at frames_per_scene = 4, 8, 12, 16
                              │
                              ▼
          known-answer + 5mins.mp4 A/B: did quality hold? did event count rise?
                              │
                              ▼
        outputs/day5_findings.md: recommended model tag + safe frames_per_scene ceiling
```

---

## 2. Objectives (Definition of Done for Day 5)

- [ ] Baseline VRAM footprint recorded for the current `gemma4:12b` build at `n=4` and `n=8`
      (one scene, `sample_short.mp4` 0–12s) — know where we start before switching builds.
- [ ] At least one **quantized Ollama build** identified, pulled, and confirmed to **process
      images** (not text-only hallucination — Day 1's `gemma4:12b-mlx` trap).
- [ ] VRAM re-measured on the quantized build at `n=4`, `n=8`, `n=12` (and `n=16` if it fits);
      safe `frames_per_scene` ceiling updated in config with evidence.
- [ ] Known-answer dense-events test (`PLAN_DAY4.md` §4) still passes on the chosen quant build
      (bounded absolute times + truck/door content divergence).
- [ ] `5mins.mp4` re-run at the new frame ceiling; findings doc records whether event count /
      coverage improved vs Day 4's single crosswalk event.
- [ ] `outputs/day5_findings.md` documents the precision trade-off with side-by-side examples —
      "don't use a microscope to find a forklift."
- [ ] `config/default.yaml` carries a documented `model.name` recommendation for a 24 GB GPU
      (and a note for 48 GB Mac unified memory where FP16 may already be fine).

---

## 3. Tasks (time-boxed)

| # | Task | Est. | Output |
|---|------|------|--------|
| 1 | Extend `scripts/check_env.py` (or add `scripts/measure_vram.py`) to sample GPU memory during a live `caption_json` call — `nvidia-smi` on Linux, Metal/unified-memory note on Mac | 40m | VRAM probe |
| 2 | Baseline sweep: current `gemma4:12b` at `n=4` and `n=8` on scene 0 of `sample_short.mp4`; record peak VRAM, wall time, tokens | 30m | `outputs/day5_vram_fp16.json` (or `baseline.json`) |
| 3 | Inventory available Ollama tags for Gemma 4 12B multimodal (Q4/Q8/MLX); pull candidates; **vision smoke test** — one frame of `sample_short` must mention truck/figure, not hallucinate blind | 45m | working quant tag list |
| 4 | VRAM sweep on chosen quant build at `n=4, 8, 12, 16`; note first `n` where VRAM exceeds budget or latency becomes unacceptable | 45m | `outputs/day5_vram_quant.json` |
| 5 | Quality A/B: run known-answer dense test at FP16 (or current) vs quant; diff event text and timing bounds | 30m | pass/fail + notes |
| 6 | Re-run `5mins.mp4` dense captioning at the new safe `frames_per_scene`; compare event count and coverage to `outputs/captions_5mins_dense.json` | 30m | sanity artifact |
| 7 | Re-run Sintel at higher `n` only if VRAM headroom confirmed — optional, time-boxed | 20m | optional compare |
| 8 | Update `config/default.yaml`: `model.name`, `frames_per_scene`, `max_frames_per_scene` with measured defaults; add `model.notes` for GPU tier | 20m | config |
| 9 | Write `outputs/day5_findings.md`: VRAM table, quality delta, recommended build, updated frame ceiling | 30m | findings |
| 10 | 15-min demo to Jeff & Sergei; agree Day 6 target (throughput / warehouse footage / batch) | 15m | sign-off |

---

## 4. Acceptance criteria (a known-answer test we can run)

Same clip as Days 3–4: `data/sample_short.mp4`, two scenes, dense JSON events.

**Quant build must pass:**

- `test_known_answer_dense_events_real_model` green on the **chosen quantized tag** (not just
  FP16).
- Peak VRAM during that test stays **≤ 22 GB** on a 24 GB card (2 GB slack for OS/driver) — or
  document the exact machine tested if using 48 GB unified memory instead.
- At the new `frames_per_scene` ceiling, `5mins.mp4` produces **≥ 2 events** *or* findings
  explicitly record that quantization freed VRAM but quality/event density still did not improve
  (so the bottleneck is model reasoning, not memory — also a useful result).

**Regression guard:**

- Swapping to a quant build must not reintroduce Day 1's blind-caption failure (model ignoring
  images). A one-line vision smoke test is mandatory before any sweep.

---

## 5. What we expect to break (and what it teaches)

| Expected failure | Why | What we do |
|------------------|-----|------------|
| Quant build **hallucinates without vision** | some MLX/GGUF builds ship text-only or broken encoders (`gemma4:12b-mlx` lesson) | reject the tag; vision smoke test on `sample_short` before any benchmark |
| Q4 **loses fine detail** (colors, small objects) | 4-bit weights compress visual reasoning | A/B on `5mins.mp4` and Sintel; accept Q8 if Q4 drops pedestrian/vehicle IDs |
| Higher `n` **still one event** on `5mins.mp4` | anchor density helps but doesn't fix reasoning limits | record honestly — Day 6 may need shorter `max_len` or content-aware sampling, not more bits |
| VRAM measurement **noisy** on Mac unified memory | no `nvidia-smi`; Metal shares RAM with CPU | measure relative deltas (n=4 vs n=8) and wall time; note platform in findings |
| `n=2` degenerate loop returns (Day 3) | model-specific generation trap | skip `n=2` in all Day 5 sweeps; carry the Day 3 finding forward |
| JSON parse / bounds failures rise at quant | lower precision → sloppier numbers | compare parse-error rate vs FP16 on Sintel scene 6-style edge cases |

---

## 6. Guardrails for today

- **Do not change the captioning logic.** Same `caption_scenes.py` flow, same dense prompt, same
  `parse_events` validation — only `model.name` and frame-count knobs move.
- **Vision before benchmarks.** No VRAM table is valid if the model ignored the images.
- **Reject `gemma4:12b-mlx` unless re-verified.** Day 1 proved it hallucinates with no vision
  encoder; do not adopt any build that repeats that failure mode.
- **Measure, then config.** Do not raise `max_frames_per_scene` in config without a VRAM row
  backing the new ceiling.
- **Stay local on the Mac** for everyday dev. RunPod is allowed **only** for the Day 5 VRAM
  benchmark matrix (§10) — same repo, same Ollama tags, `nvidia-smi` on Linux.
- **Precision is task-dependent.** Warehouse/dock footage needs "forklift enters", not thread
  count — document where quant is good enough vs where Jeff wants Q8 or FP16.

---

## 7. Risks / unknowns to raise in the demo

- Which Ollama tag is the **canonical** Q4 multimodal build for Gemma 4 12B on our runtime —
  is it a separate pull, a `Modelfile`, or the default `gemma4:12b` already quantized?
- On **48 GB Mac** (docs/mac_setup.md), is Day 5 even necessary locally, or only for the 24 GB
  deployment target Sergei cares about?
- If Q4 passes known-answer but **collapses `5mins.mp4`**, do we ship Q8 as the default and
  reserve Q4 for long batch runs?
- Does higher `n` interact badly with JSON-schema mode latency (Day 4's 165s single-scene outlier)?
- Day 6: batch throughput (serial scene calls take minutes on Sintel) vs warehouse night footage
  from Sergei — which is the next bottleneck?

---

## 8. Config additions (`config/default.yaml`)

```yaml
model:
  # Day 5: pick the build that fits your GPU tier.
  # 24 GB discrete GPU → prefer a Q4/Q8 multimodal tag with verified vision.
  # 48 GB Apple unified memory → gemma4:12b (FP16) may already be fine.
  name: "gemma4:12b"          # replace with measured quant tag after Day 5
  host: "http://localhost:11434"
  temperature: 0.2
  num_ctx: 16384
  notes: >
    Day 5: confirm this tag actually processes images before trusting benchmarks.
    FP16 ~20-24 GB weights; Q4_K_M ~7-8 GB. Do NOT use gemma4:12b-mlx without re-verifying vision.

caption:
  frames_per_scene: 8         # Day 5 target after VRAM sweep (was 4)
  max_frames_per_scene: 16    # raise only if VRAM table supports it
  dense_prompt: >             # unchanged from Day 4
    ...
```

---

## 9. Tomorrow (Day 6 preview)

Quantization frees frames; it does not fix **throughput** (Sintel's 7 scenes × ~2–3 min each
serially) or **content-aware sampling** (static wide shots still waste frames). Day 6 is a good
day to run Sergei's warehouse/dock clips end-to-end, tune `max_len` / threshold for long static
feeds, and decide whether the next investment is **parallel scene captioning**, **shorter forced
splits**, or a **fine-tune** pass (MLX LoRA per `docs/mac_setup.md`) — not more prompt tweaking.

---

## 10. RunPod playbook — same model, different builds

### What you're learning (one sentence)

**How much GPU memory each frame count costs for the same Gemma 4 12B captioning pipeline, and
which Ollama quant tag is the best deploy default for a 24 GB box.**

You are **not** switching to a different model family (no Llama, no Nemotron). You keep this repo,
`src/caption_scenes.py`, and **Gemma 4 12B via Ollama** — only the **quant build tag** and
`frames_per_scene` change.

### Surprise from Day 1–4: you're already quantized

`ollama show gemma4:12b` on the dev Mac reports **Q4_K_M, ~7.6 GB**, with **vision** enabled.
Day 5 is therefore **not** "pull a quant model for the first time." It is:

| Build (Ollama tag) | Quant | Size | When to test |
|---|---|---|---|
| `gemma4:12b` | Q4_K_M (default) | ~7.6 GB | **Baseline** — what you run today |
| `gemma4:12b-it-q8_0` | Q8 | ~13 GB | Higher fidelity if 24 GB pod has headroom |
| `gemma4:12b-it-bf16` | BF16 | ~24 GB | Full-precision ceiling on 24 GB+ only |

**Do not pull** `gemma4:12b-mlx` on RunPod (Linux/CUDA pod) — that's the Apple MLX build and
Day 1 showed its vision encoder is broken anyway.

**Do not pull** Hugging Face weights or a new architecture unless every Ollama tag above fails to
resolve — the learning is **VRAM vs frames vs quality on the production stack**, not model
shopping.

### Which machine for which job

| Machine | Role in Day 5 |
|---|---|
| **M4 48 GB Mac** | Dev + quality experiments (raise `frames_per_scene` to 8/12/16 with current `gemma4:12b`). Day 5 quant work is **optional** here. |
| **RunPod 24 GB** (RTX 4090, A5000, L40, etc.) | **Primary Day 5 lab** — `nvidia-smi` peak VRAM, FP16/Q8/Q4 matrix, deploy recommendation for Sergei. |
| **RTX 4070 12 GB** (local) | Too tight for BF16; Q4 *might* run at `n=4` only. **Don't rent a 12 GB pod for Day 5** — rent **24 GB** so the experiment matches the deploy target. |

### RunPod setup (~15 min once)

1. **Template:** RunPod "Ollama" pod or Ubuntu 22.04 + CUDA, **≥ 24 GB VRAM**, 50 GB disk.
2. **Clone repo** (or `scp`/`git clone` this project); upload `data/sample_short.mp4` and
   `data/5mins.mp4` (or full `data/`).
3. **Install deps:**
   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ollama serve &
   pip install -r requirements.txt
   ```
4. **Pull builds** (same model, three precision tiers):
   ```bash
   ollama pull gemma4:12b              # Q4_K_M ~7.6 GB — baseline
   ollama pull gemma4:12b-it-q8_0      # Q8 ~13 GB — skip if tag missing
   ollama pull gemma4:12b-it-bf16      # BF16 ~24 GB — expect tight fit on 24 GB card
   ollama list
   ollama show gemma4:12b | head -20    # confirm vision capability
   ```
5. **Vision smoke test** (mandatory before any benchmark — rejects blind hallucination):
   ```bash
   python scripts/check_env.py
   # One real caption on scene 0 of sample_short; output must mention truck/figure/loading
   python -m src.caption_scenes --video data/sample_short.mp4 --out /tmp/smoke.json
   head -30 /tmp/smoke.json
   ```

### The benchmark matrix (fill this table → `outputs/day5_findings.md`)

For **each** model tag that passes the smoke test, run scene 0 of `sample_short.mp4` (0–12s) at
`frames_per_scene = 4, 8, 12, 16` (skip `n=2` — Day 3 degenerate trap). In another terminal,
sample peak VRAM during the call:

```bash
# Terminal A — caption call (override n via config or one-off env/script)
watch -n 0.5 nvidia-smi --query-gpu=memory.used --format=csv,noheader

# Terminal B — one scene, known frame count
python scripts/measure_dense_budget.py   # extend to accept --model and --frames flags
```

| model tag | n frames | peak VRAM (GB) | wall (s) | prompt tok | known-answer | notes |
|---|---|---|---|---|---|---|
| `gemma4:12b` | 4 | | | | | baseline |
| `gemma4:12b` | 8 | | | | | |
| `gemma4:12b` | 12 | | | | | |
| `gemma4:12b-it-q8_0` | 8 | | | | | quality A/B |
| `gemma4:12b-it-bf16` | 4 | | | | | may OOM on 24 GB |

Then the **one question that matters** for Gap 2 — on the build with the highest safe `n`:

```bash
python -m src.caption_scenes --video data/5mins.mp4 \
  --scenes outputs/scenes_5mins.json \
  --out outputs/captions_5mins_dense_n8.json
```

Compare event count to Day 4's single crosswalk event (`outputs/captions_5mins_dense.json`).

### How to switch builds (no code change)

Only `config/default.yaml` → `model.name`:

```yaml
model:
  name: "gemma4:12b"           # or gemma4:12b-it-q8_0 / gemma4:12b-it-bf16
```

Or override for one run without editing the file:

```bash
# if we add a --model CLI flag; until then, edit config or use env wrapper
OLLAMA_MODEL=gemma4:12b-it-q8_0 python -m src.caption_scenes --video data/5mins.mp4 ...
```

(Task 8 can add `--model` to `caption_scenes.py` CLI — nice-to-have for RunPod sweeps.)

### Expected outcomes (so you know if the afternoon worked)

| Result | What it means |
|---|---|
| Q4 at `n=12` fits in < 20 GB, `5mins` gets ≥ 2 events | **Win** — deploy on 24 GB with `gemma4:12b`, `frames_per_scene: 12` |
| Q4 fits but `5mins` still 1 event | VRAM wasn't the bottleneck — Day 6 needs shorter `max_len` or smarter sampling |
| Q8 fits, better `5mins` detail, Q4 loses colors/IDs | Ship **Q8** as default on 24 GB; Q4 for batch/backfill only |
| BF16 OOMs at `n=4` on 24 GB | Document: **24 GB deploy must stay Q4 or Q8**, not full precision |
| Any build fails smoke test | **Reject that tag** — do not benchmark a blind model |

### Cost / time estimate

- **Pod:** 24 GB GPU ≈ $0.40–0.70/hr on RunPod → **2–3 hours** for full matrix ≈ **$1–2**.
- **Wall time:** ~10 min per caption call × ~12 matrix cells ≈ **2 h** GPU time (run overnight
  on Mac if you prefer; RunPod is for `nvidia-smi` numbers Jeff can trust).

### M4 Mac fast path (skip RunPod for this part)

On 48 GB unified memory, do this **before or after** the RunPod session — answers the quality
question without cloud spend:

```bash
# Edit config: frames_per_scene: 8 (then 12)
python -m src.caption_scenes --video data/5mins.mp4 \
  --scenes outputs/scenes_5mins.json \
  --out outputs/captions_5mins_dense_n8.json
```

If Mac `n=12` still yields one event, RunPod quant tuning won't fix reasoning — only frame
anchors and scene length will.
