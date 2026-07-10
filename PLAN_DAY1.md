# Day 1 Plan — Monday: The Naïve Take

**Theme:** Stand up the local environment and build a deliberately naive baseline, so the
real gaps reveal themselves instead of being argued about in the abstract.

**Owner:** Ravi (engineer) · **Reviewer:** Jeff (architect) · **Stakeholder:** Sergei (PM)

---

## 1. Why start with something we know is wrong

The fastest way to agree on what the system must do is to build the obvious version first
and watch it fail on purpose. Today's baseline — sample frames at a fixed rate, hand the
whole pile to Gemma, ask for a description — is the version everyone imagines. Running it
turns three abstract risks into three concrete, demonstrable gaps we can point at:

1. **Context blow-up** — an hour of footage is thousands of frames; the model can't hold them.
2. **No "when"** — the output describes *what* happened but never *when*.
3. **Blind sampling** — a fixed frame rate wastes tokens on still scenes and misses fast events.

We do **not** try to fix these today. Today we prove they exist.

---

## 2. Objectives (Definition of Done for Day 1)

- [ ] Local runtime up: Gemma 4 12B answers a text+image prompt with the network cable out.
- [ ] `check_env.py` passes (GPU visible, runtime reachable, model present).
- [ ] `baseline_naive.py` runs end to end on a **short** clip and prints a caption.
- [ ] The three gaps above are reproduced and captured in `outputs/day1_findings.md`.
- [ ] Repo committed; short clip in `data/` (git-ignored).

---

## 3. Tasks (time-boxed)

| # | Task | Est. | Output |
|---|------|------|--------|
| 1 | Create venv, install `requirements.txt` | 20m | working env |
| 2 | Install/confirm Ollama; pull the Gemma 4 12B multimodal tag | 30m | model available locally |
| 3 | Run `scripts/check_env.py`; fix whatever it flags | 20m | green check |
| 4 | Drop a 60–120s sample clip into `data/sample_short.mp4` | 10m | test input |
| 5 | Run `src/baseline_naive.py`; confirm a fluent caption comes back | 30m | one caption |
| 6 | Try the **full hour** clip; capture how/where it fails (context limit) | 30m | failure evidence |
| 7 | Write `outputs/day1_findings.md`: the fluent caption + the 3 gaps, with examples | 30m | findings doc |
| 8 | 15-min demo to Jeff & Sergei; agree the gaps and Day 2 target | 15m | sign-off |

---

## 4. Acceptance criteria

- The baseline produces a **fluent** caption on a short clip (proves the model + plumbing work).
- The same code **fails or degrades** on the hour-long clip (proves the context gap is real).
- `day1_findings.md` names all three gaps with a copy-pasted example of each.
- Everyone in the demo agrees the **next** move is scene detection (Day 2), not model tuning.

---

## 5. What we expect to break (and that's the point)

| Expected failure | What it tells us | Becomes |
|------------------|------------------|---------|
| Long clip exceeds context / OOM | We must segment before the model | Day 2: scene detection |
| Output has no timestamps | "Dense" needs grounded time | Day 4: temporal grounding |
| Still scenes = duplicate frames; fast events missed | Fixed-rate sampling is wrong | Day 3+: smarter sampling |

---

## 6. Guardrails for today

- **Short clips only** for the baseline (`run.max_clip_seconds: 120` in config). The full
  clip is run once, on purpose, just to record the failure.
- **Verify locality:** pull the network cable (or block egress) during a run and confirm it
  still works. This is a hard product requirement, not a nice-to-have.
- **Confirm the model tag.** `gemma4:12b` in the config is a placeholder — replace with the
  real multimodal tag your runtime exposes.
- **Don't optimize.** No scene detection, no timestamps, no prompt engineering today. Resist it.

---

## 7. Risks / unknowns to raise in the demo

- Is the true Gemma 4 12B multimodal tag available in our runtime, or do we need a specific build?
- Does the one GPU hold the full-precision model at all, or do we need quantization sooner
  (currently planned for Day 5)?
- Do we have representative footage (day **and** night, indoor **and** dock)? Sergei to source.

---

## 8. Tomorrow (Day 2 preview)

Cut the video into scenes with content-aware detection plus a max-length guard, so every
downstream step works on short, coherent segments — and so scene boundaries hand us the
time axis for free.
