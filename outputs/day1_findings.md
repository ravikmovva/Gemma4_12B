# Day 1 Findings — The Naïve Baseline

**Date:** 2026-07-09 · **Owner:** Ravi · **Input:** `data/sample_short.mp4` (synthetic multi-cam
surveillance clip, ~24s @ 24fps) · **Baseline:** `src/baseline_naive.py`
(uniform sampling @ 1 fps, cap 32 frames) → `GemmaClient.caption()`.

The goal of Day 1 was **not** to build something good — it was to run the obvious version and
watch the three predicted gaps show up on real output. They did. This page records them with
copy-pasted evidence.

---

## 0. Environment note: the model tag matters (and one tag is broken)

We first ran with `gemma4:12b-mlx` (the Apple-Silicon build). The captions were fluent but
**completely detached from the video** — the model was ignoring the images and hallucinating.
Proof: sending a single frame (the "Dock Door — Cam 7" view) and asking it to describe exactly
what it saw returned:

> The image features black text on a plain white background. The text reads:
> "The quick brown fox jumps over the lazy dog"...

That content is nowhere in the frame. The full-clip caption from the same model invented an
unrelated scene:

> In this video, a woman is performing a series of dynamic stretching exercises in an indoor
> setting. She is dressed in athletic wear, including black leggings and a dark top...

**Conclusion:** the `gemma4:12b-mlx` tag has no working vision encoder — it silently drops the
images and free-associates from the text prompt. The real multimodal build `gemma4:12b`
describes the same frame correctly ("Dock Door - Cam 7", grey crate, yellow sign, orange-red
figure). Config now pins `gemma4:12b`; do **not** use the mlx tag for captioning.

Everything below uses `gemma4:12b`.

---

## 1. The fluent baseline caption (proves the model + plumbing work)

Running on the short clip produced a coherent, readable description:

> The video shows two different scenes from what appears to be a security camera feed or a game.
>
> In the first scene, titled "Loading Bay - Cam 3," a small red stick figure stands on the right
> side of the screen while a yellow truck drives across the center from left to right. The figure
> remains stationary as the vehicle passes by.
>
> The video then cuts to a second scene labeled "Dock Door - Cam 7." In this view, the same red
> stick figure is seen walking toward the right side of the frame, approaching a large gray area
> that contains a yellow box.

This is genuinely grounded in the frames — good enough to prove the pipeline works, which is all
Day 1 needs. Now the gaps.

---

## 2. The three gaps (each with an example)

### Gap 1 — Context blow-up

Fixed-rate sampling means frame count scales with clip length, and the whole pile is stuffed into
one prompt. The only reason the run fits in `num_ctx: 8192` today is a **hard 32-frame cap**
(`sampling.max_frames`) — a band-aid that trades away coverage. On the longer clip the cap fired
immediately:

```
[info] source ~52s @ 30fps; sampled 32 frames (cap=32).
[warn] hit the frame cap — on a long clip this is exactly the context/coverage gap Day 1 is meant to expose.
```

So at 1 fps a ~52s clip already wants 52 frames but only 32 are ever sent — the model literally
never sees ~40% of the sampled timeline. To caption the whole clip you must raise `max_frames`,
which directly pushes the token count (and required `num_ctx`) up. That is the blow-up: the cap
either drops frames (lose coverage) or, if lifted, overruns context. An hour of footage is
thousands of frames and exceeds any window we can set either way.

- **Example:** see the `cap=32` warning above on the ~52s clip; the trade-off (drop frames vs.
  grow context) is unavoidable with a single-prompt, fixed-rate design.
- **Becomes:** Day 2 — scene detection / segmentation so the model only ever sees short segments.

### Gap 2 — No "when"

The output is a **single free-text paragraph with zero timestamps**. It says the truck crosses
and the figure walks, but never *when* (no "at 0:03", no frame/second references). "Dense
captioning" is meaningless without grounded time.

- **Example:** see the caption in §1 — "drives across the center from left to right" has no time
  anchor; you cannot seek to the event.
- **Becomes:** Day 4 — temporal grounding so every described event carries a timestamp.

### Gap 3 — Blind (fixed-rate) sampling

We sample at **1 frame/second**. Anything faster than ~1s is invisible to the model, and long
static stretches waste tokens on near-duplicate frames. Sub-second events (a fast-moving object,
a brief door open) fall entirely between samples and are simply never seen.

- **Example:** at 1 fps, a truck crossing quickly or a momentary action between sampled frames is
  dropped; meanwhile a static loading bay contributes many redundant frames. Combined with the
  32-frame cap (Gap 1), the ~52s clip is represented by just 32 blindly-spaced stills.
- **Becomes:** Day 3+ — content-aware / adaptive sampling instead of a fixed rate.

---

## 3. Other observations

- **It's slow.** The short synthetic clip (24 frames) took ~35s end to end; the real-footage clip
  (32 frames of a busy intersection) took **~140s** on the M4 Pro via Ollama/Metal. Latency grows
  with both frame count and visual complexity — a naive full-length run would be painfully slow on
  top of not fitting in context, reinforcing that we must segment (Gap 1) rather than throw more
  frames at the model.
- **Output is one blob.** Both runs returned a single free-text paragraph (the real-footage run
  returned two prose paragraphs) — no structure, no per-event breakdown, no time axis (see Gap 2).
- **Filename vs. reality.** `data/5mins.mp4` is a 294 MB file but only **~52s** long
  (ffprobe: `duration=51.99`, 1558 frames @ 29.97 fps). Worth relabeling before the demo so the
  "long clip" evidence isn't questioned. We still need a genuinely long (hour-scale) clip to force
  a hard context failure rather than just the frame-cap warning.

### Real-footage caption (grounded, but time-blind and unstructured)

> In this video, a busy urban scene unfolds at a large city intersection with a prominent striped
> crosswalk. Numerous pedestrians are seen walking across the street in various directions; some
> carry backpacks or bags, and others are pushing strollers. A person on an electric scooter moves
> through the center of the frame as part of the pedestrian flow.
>
> In the background to the right, several vehicles are visible, including multiple taxis (some with
> "TAXI" signs) and a white SUV parked or moving along the curb. On the left side of the street,
> there is a large multi-story building with many windows...

---

## 4. Takeaway for the demo

The baseline works exactly well enough to make the gaps concrete: fluent but context-bound (Gap
1), time-blind (Gap 2), and sampling-blind (Gap 3). The agreed next move is **scene detection
(Day 2)**, not model tuning.
