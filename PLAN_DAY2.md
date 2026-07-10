# Day 2 Plan — Tuesday: Cut the Hour Into Rooms

**Theme:** Before the model sees a single pixel, split the video into short, coherent
**scenes**. This kills the Day 1 context blow-up (the model only ever sees a short segment)
and hands us the time axis for free (a scene boundary *is* a timestamp).

**Owner:** Ravi (engineer) · **Reviewer:** Jeff (architect) · **Stakeholder:** Sergei (PM)

**Carries forward from Day 1:** context blow-up (Gap 1) is the target today. Timestamps
(Gap 2) and smart sampling (Gap 3) come later — do **not** solve them here.

---

## 1. The idea in one line

Content-aware detection cuts where consecutive frames diverge (a hard cut, a camera
switch). But a warehouse feed often *doesn't* cut — the scene changes gradually as a forklift
drives in. So: **detected cuts where they exist, a forced time-based split where they don't.**
Every segment is then guaranteed short enough to fit the model's context.

```
video ──▶ ContentDetector (threshold) ──▶ cuts
                                   │
                                   └─▶ any segment > max_len ? ──▶ force-split
                                                                     │
                                                                     ▼
                                                        list of (start, end) scenes
```

---

## 2. Objectives (Definition of Done for Day 2)

- [ ] `src/scene_detect.py` returns a list of `(start_sec, end_sec)` from a video path.
- [ ] Content-aware detection **plus** a max-length force-split so no segment is unbounded.
- [ ] Durations/timecodes come from `ffprobe`, never from an assumed fps (Day 1 lesson).
- [ ] Writes `outputs/scenes.json` with index, start, end, and human timecodes.
- [ ] **Passes the known-answer test** on `data/sample_short.mp4` (see §4).
- [ ] A one-line CLI: `python src/scene_detect.py --video data/sample_short.mp4`.

---

## 3. Tasks (time-boxed)

| # | Task | Est. | Output |
|---|------|------|--------|
| 1 | Add `scenedetect` to `requirements.txt`; install | 10m | dep ready |
| 2 | `probe(path)` — real fps/duration/frame count via `ffprobe` | 20m | trustworthy metadata |
| 3 | `detect_scenes(path, threshold, min_len, max_len)` — ContentDetector + force-split | 45m | scene list |
| 4 | Drop scenes shorter than `min_len` (merge into neighbor) to kill flicker cuts | 20m | de-noised list |
| 5 | Emit `outputs/scenes.json` + pretty timecode print | 20m | artifact |
| 6 | Known-answer test on `sample_short.mp4` (expect 2 scenes, cut ≈ 12s) | 20m | green test |
| 7 | Run on the ~52s real clip; eyeball the boundaries against the footage | 25m | sanity check |
| 8 | Tune `threshold`; note where it over-/under-segments | 30m | tuned default |
| 9 | 15-min demo to Jeff & Sergei; agree Day 3 target | 15m | sign-off |

---

## 4. Acceptance criteria (a known-answer test we can actually run)

We built `data/sample_short.mp4` on purpose with **one hard cut at 12.0s** (Loading Bay →
Dock Door). That gives Day 2 a ground truth:

- On `sample_short.mp4`: detector returns **exactly 2 scenes**, boundary within **±1.0s of 12s**.
- No returned scene exceeds `max_len` (force-split verified — test with a low `max_len`, e.g. 5s,
  and confirm the 24s clip splits into ≥ 5 segments).
- No returned scene is shorter than `min_len` (flicker guard).
- `scenes.json` timecodes reconstruct to the same total duration `ffprobe` reports (±1 frame).
- Boundaries are timecodes we can seek to — spot-check two of them in a player.

---

## 5. What we expect to break (and what it teaches)

| Expected failure | Why | What we do |
|------------------|-----|------------|
| Gradual forklift entrance = **no detected cut** | ContentDetector keys on frame-to-frame *difference* | the `max_len` force-split catches it; note it for a learned/gradual detector later (e.g. TransNetV2) |
| Night auto-exposure / headlights = **false cuts** | brightness spikes look like content change | raise threshold or add a `min_len` merge; revisit with HSV/adaptive detector |
| One scene still holds **3 events** | a scene is a *container*, not an event | that's Day 3+'s job — captioning inside the scene, not detection |
| Static hour = **one giant scene** | nothing ever changes to trigger a cut | `max_len` bounds it regardless |

---

## 6. Guardrails for today

- **Detect only — no model.** Gemma stays untouched today. If you're tempted to caption, stop.
- **Trust `ffprobe`, not filenames or assumed fps** (the `5mins.mp4`-is-52s and the 29.97 traps).
- **Verify the frames you detect on** aren't duplicates/black before trusting boundaries
  (the "every scene identical" trap): hash a few sampled frames per scene.
- **Threshold is a knob, not a truth.** Record the value and the footage it was tuned on;
  it will not transfer to night footage unchanged.
- **Keep the output dumb and inspectable** — plain `(start, end)` seconds + timecodes in JSON.

---

## 7. Risks / unknowns to raise in the demo

- What `threshold` generalizes across day **and** night dock footage? (Sergei to source both.)
- Do we need a learned detector (TransNetV2) for gradual transitions now, or is `max_len`
  good enough to ship Day 2 and revisit later?
- What `max_len` keeps a segment safely inside the model's context once we add multi-frame
  sampling on Day 3? (Pick conservatively; we can raise it once we measure tokens.)
- Overlap: do adjacent scenes need a small overlap so an event on the boundary isn't split?
  (Defer to the windowing work, but note it.)

---

## 8. Config additions (`config/default.yaml`)

```yaml
scene:
  detector: content        # content-aware; 'adaptive'/'transnet' later
  threshold: 27.0          # ContentDetector sensitivity (lower = more cuts)
  min_scene_len: 2.0       # seconds; shorter detections merge into neighbor
  max_len: 90.0            # seconds; force-split anything longer
```

---

## 9. Tomorrow (Day 3 preview)

Now that the video is a list of short scenes, sample **several** frames per scene and send
them to the local Gemma 4 12B — one caption per scene, so the model finally sees change
within a segment instead of one blind still. Then we confront Gap 2 (timestamps) properly.
