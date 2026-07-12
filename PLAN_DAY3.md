# Day 3 Plan — Wednesday: Caption Each Scene

**Theme:** Now that Day 2 turns a video into a list of short scenes, sample **several frames per
scene** and ask the local Gemma 4 12B for **one caption per scene**. The model finally sees
*change within a segment* instead of one blind still (kills Day 1's Gap 3), and every caption
inherits its scene's start/end timecode — coarse "when" for free, which sets up Day 4.

**Owner:** Ravi (engineer) · **Reviewer:** Jeff (architect) · **Stakeholder:** Sergei (PM)

**Carries forward:** Gap 3 (blind fixed-rate sampling) is today's target. We now sample *inside*
each scene. Fine-grained timestamps (Gap 2) stay coarse today (scene-level) — proper temporal
grounding is Day 4. Do **not** build per-event timing here.

---

## 1. The idea in one line

For each `(start, end)` scene from Day 2, pick a handful of representative frames spread across
the scene, hand them to Gemma in a single request, and store one caption tagged with the scene's
timecode. Scenes are already short (Day 2's `max_len`), so the frames-per-scene budget stays
safely inside the model's context — the exact thing the Day 1 naive baseline could not guarantee.

```
scenes.json ──▶ for each scene (start,end):
                    sample N frames evenly in [start,end]  (ffprobe-true timestamps)
                            │
                            ▼
                    GemmaClient.caption(frames, prompt)  ──▶ one caption
                            │
                            ▼
                 captions.json: [{index, start, end, tc, caption}]
```

---

## 2. Objectives (Definition of Done for Day 3)

- [x] `src/caption_scenes.py` takes a video (or an existing `scenes.json`) and returns a list of
      per-scene captions.
- [x] Frames are sampled **evenly within each scene** (not globally), N bounded by scene length.
- [x] Frame timestamps come from `probe()` / real fps — never an assumed fps (Day 1 + 2 lesson).
- [x] Reuses `scene_detect.detect_scenes` and `llm_client.GemmaClient` — no duplicated logic.
- [x] Writes `outputs/captions.json`: scene index, start/end sec, timecodes, and caption text.
- [x] Runs fully local (Ollama), one CLI: `python src/caption_scenes.py --video <path>`.
- [x] **Passes the known-answer test** on `data/sample_short.mp4` (see §4). See
      `outputs/day3_findings.md` §1 and §3 for the full write-up (§9's budget measurement).

---

## 3. Tasks (time-boxed)

| # | Task | Est. | Output |
|---|------|------|--------|
| 1 | `sample_frames_in_scene(video, start, end, n)` — evenly spaced grabs via ffmpeg/cv2 to temp JPEGs | 30m | frames per scene |
| 2 | Pick N: `frames_per_scene` from config, capped so long scenes don't overflow context | 20m | bounded budget |
| 3 | `caption_scene(frames, prompt)` — thin call into `GemmaClient.caption` | 15m | one caption |
| 4 | `caption_video(video, cfg)` — detect scenes → sample → caption loop | 40m | list of captions |
| 5 | Prompt: "describe what happens across these frames of one continuous shot" | 20m | scene prompt |
| 6 | Emit `outputs/captions.json` (index, start, end, tc, caption) + pretty print | 20m | artifact |
| 7 | Known-answer test on `sample_short.mp4` (2 scenes → loading-bay vs dock-door) | 25m | green test |
| 8 | Run on Sintel (7 scenes) + `5mins.mp4` (1 scene); eyeball caption vs frames | 30m | sanity check |
| 9 | Measure tokens/latency per scene; note the safe `frames_per_scene` ceiling | 20m | budget note |
| 10 | 15-min demo to Jeff & Sergei; agree Day 4 target (temporal grounding) | 15m | sign-off |

---

## 4. Acceptance criteria (a known-answer test we can run)

`data/sample_short.mp4` is two scenes: **Loading Bay — Cam 3** (0–12s) and **Dock Door — Cam 7**
(12–24s), each with a red stick-figure and a moving vehicle.

- Produces **exactly 2 captions**, one per scene, in order.
- Scene-0 caption mentions the **loading bay / first camera** content; scene-1 mentions the
  **dock door / crate**, and they are clearly **different** from each other (proves frames are
  sampled per-scene, not globally averaged into one blur).
- Each caption carries the correct scene timecode from `scenes.json`.
- `captions.json` has one entry per detected scene; total covers the clip start→end.
- Runs with the network cable out (locality requirement carried from Day 1).

---

## 5. What we expect to break (and what it teaches)

| Expected failure | Why | What we do |
|------------------|-----|------------|
| A long (force-split) scene still overflows context with N frames | frames × image tokens add up | lower `frames_per_scene` or `max_len`; record the measured ceiling (task 9) |
| Caption says *what* but still no per-event *when* | one caption per scene = scene-level time only | that's Gap 2 — Day 4 temporal grounding, not today |
| Near-duplicate frames in a static scene waste the budget | even sampling ignores content | acceptable today; content-aware in-scene sampling is a later refinement |
| Model narrates frames as separate images, not one shot | prompt/framing | tune the prompt to say "frames from one continuous shot, in order" |

---

## 6. Guardrails for today

- **Scenes first, then caption.** Reuse Day 2 output; do not re-implement detection.
- **Bound the frame budget.** Keep `frames_per_scene` small (start 3–5) and measure before raising.
- **Trust `ffprobe` timestamps** for sampling positions (the 29.97 / `5mins`-is-52s traps).
- **Stay local.** Verify a run works with egress blocked.
- **No temporal grounding.** Resist adding per-event timestamps inside a scene — that's Day 4.
- **Keep output dumb and inspectable** — plain JSON: index, start, end, timecode, caption.

---

## 7. Risks / unknowns to raise in the demo

- What `frames_per_scene` best balances coverage vs. tokens/latency on the one GPU?
- How do we order/label frames so the model treats them as a time sequence, not a gallery?
- Do very short scenes (near `min_len`) need fewer frames, and very long ones an in-scene cap?
- Should adjacent scenes share a boundary frame so an event on the cut isn't lost? (Defer.)
- Night/dock footage: does per-scene captioning degrade when scenes are dark or low-contrast?

---

## 8. Config additions (`config/default.yaml`)

```yaml
caption:
  frames_per_scene: 4      # evenly-spaced frames sampled within each scene
  max_frames_per_scene: 8  # hard cap so a long/force-split scene can't overflow context
  prompt: "These frames are from one continuous shot, in order. Describe what happens."
```

---

## 9. Tomorrow (Day 4 preview)

We have *what* happens in each scene and a coarse scene-level *when*. Day 4 confronts Gap 2
head-on: push timestamps **inside** the scene — align described events to frame-accurate times
(e.g. per-frame or per-window prompting) so a caption reads "at 00:13 the truck enters," not just
"a truck enters somewhere in this 12-second scene."
