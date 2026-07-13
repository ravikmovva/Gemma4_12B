# Day 4 Plan — Thursday: Teaching It When

**Theme:** Day 3 gave every caption a scene-level timecode for free, but the model itself never
saw *when* its frames were — it only ever saw pixels. Day 4 feeds each sampled frame's **absolute
timestamp** into the prompt and asks Gemma for **structured, multi-event JSON** (`event`,
`start_time`, `end_time`) anchored to those real seconds, instead of one free-text caption per
scene. The point isn't formatting — it's turning "when" into something the model *reasons about*
from given context instead of guesses.

**Owner:** Ravi (engineer) · **Reviewer:** Jeff (architect) · **Stakeholder:** Sergei (PM)

**Carries forward:** Gap 2 (no per-event "when") is today's target — flagged explicitly in
PLAN_DAY3.md §5/§9 and demonstrated live by `5mins.mp4`'s 52s single-caption blur
(`outputs/day3_findings.md` §2, §4). Day 3's frame sampling, scene detection, and `GemmaClient`
are reused unchanged; only the prompt and the output shape change today.

---

## 1. The idea in one line

`sample_frames_in_scene` already computes each frame's target timestamp (it's in the filename,
`f{i:02d}_{t:.2f}s.jpg`) but Day 3 never told the *model* that number. Day 4 puts it in the
prompt — "Frame 0 = 42.0s, Frame 1 = 48.3s, ..." — and asks for a JSON list of events instead of
a paragraph:

```
scenes.json ──▶ for each scene (start,end):
                    sample N frames  (unchanged from Day 3, positions ARE timestamps)
                            │
                            ▼
                    prompt = frame timestamps + "you SHOW time, don't ask it to guess"
                            │
                            ▼
                    Gemma 3 12B ──▶ [{event, start_time, end_time}, ...]  (structured JSON)
                            │
                            ▼
                 captions.json: [{index, start, end, tc, events: [...]}]
```

---

## 2. Objectives (Definition of Done for Day 4)

- [x] Frame prompt embeds each sampled frame's **absolute** timestamp (from `probe()`-true
      seconds, same source Day 2/3 already trust — no new timing logic).
- [x] Model is asked to return **structured JSON**: a list of `{event, start_time, end_time}`,
      not free text. Parse it; reject/retry on malformed output rather than silently swallowing it.
- [x] A scene can now produce **more than one event** — the Day 3 constraint of exactly one
      caption per scene is gone.
- [x] `start_time`/`end_time` are real seconds within `[scene.start, scene.end]`, not
      scene-relative offsets — so an event's timing is meaningful without cross-referencing the
      scene record.
- [x] `outputs/captions.json` schema updated: each scene record carries `events: [...]` in place
      of Day 3's single `caption` string (breaking change — Day 3's schema is superseded, not
      kept in parallel).
- [x] Known-answer test on `data/sample_short.mp4` extended to check event-level timing, not just
      scene-level (see §4).
- [x] Findings doc records the temporal-resolution caveat (§5): timestamp precision is bounded by
      frame sample spacing, not free — don't let the model imply false precision.

---

## 3. Tasks (time-boxed)

| # | Task | Est. | Output |
|---|------|------|--------|
| 1 | Thread each frame's target timestamp out of `sample_frames_in_scene` (already computed, currently discarded after naming the file) | 15m | `list[(path, timestamp)]` |
| 2 | Build the timestamped prompt: "Frame i = t s" per frame + explicit instruction not to guess times outside what's shown | 30m | prompt template |
| 3 | Define the structured-output JSON schema (`event`, `start_time`, `end_time`) and request it from the model (Ollama `format: json` / schema param) | 30m | schema + request wiring |
| 4 | Parse the model's JSON response; validate types, monotonic ordering, and that times fall inside `[start, end]`; handle malformed output (retry once, then surface the raw text) | 40m | `parse_events(raw) -> list[dict]` |
| 5 | Replace `caption_scene`'s single-string return with a list-of-events return; update `caption_video` to store `events` per scene record | 30m | dense per-scene records |
| 6 | Update `build_captions_doc` / `captions.json` schema for the new `events` field | 15m | artifact |
| 7 | Extend the known-answer test: `sample_short.mp4` should yield ≥1 event per scene, times inside scene bounds, ordered, and content still matches Day 3's truck/door split | 30m | green test |
| 8 | Re-run Sintel + `5mins.mp4`; check whether dense events actually recover the multiple pedestrian/vehicle events Day 3 flagged as dropped (`day3_findings.md` §2) | 30m | sanity check |
| 9 | Document the temporal-resolution limit: an event that only appears in the last sampled frame has an uncertain true end (could extend past the sample gap) — decide whether to clamp `end_time` to scene end or flag low confidence | 25m | findings note |
| 10 | 15-min demo to Jeff & Sergei; confirm Day 5 target (quantization to fit VRAM, per Friday's plan) | 15m | sign-off |

---

## 4. Acceptance criteria (a known-answer test we can run)

`data/sample_short.mp4` is the same two known scenes as Day 3: **Loading Bay** (0–12s, truck) and
**Dock Door** (12–24s, door/crate).

- Each scene's response parses as valid JSON: a non-empty list of `{event, start_time, end_time}`.
- For every event, `scene.start_sec <= start_time <= end_time <= scene.end_sec` (no event claims a
  time outside the frames it was actually shown).
- Events within a scene are in non-decreasing `start_time` order.
- Content still diverges the way Day 3 proved it does: scene 0's events mention the **truck**;
  scene 1's mention the **door/crate** family of terms (same tolerant match Day 3 used, since
  exact wording still varies with sampling).
- Runs with the network cable out (locality requirement carried from Day 1-3).

---

## 5. What we expect to break (and what it teaches)

| Expected failure | Why | What we do |
|------------------|-----|------------|
| Model doesn't return clean JSON every time | structured output is still generation, not a guarantee | retry once with the same prompt; if it still fails, surface the raw text rather than crashing the whole scene loop |
| `end_time` implies more precision than the sampling supports (e.g. an event only visible in the last frame) | timestamps are only as fine as `frames_per_scene` spacing — this is the manga's own caveat ("worker in last frame ≥5s") | either clamp `end_time` to the scene boundary or explicitly document the uncertainty; don't trust sub-sample-interval precision |
| Adding per-frame timestamps + JSON schema grows the prompt, eating into Day 3's measured token budget (`day3_findings.md` §3) | more prompt tokens than Day 3's plain "describe these frames" | re-check token counts at `frames_per_scene=4`; Day 3 had huge headroom (455 prompt tokens vs. 16,384 `num_ctx`) so expect this to still be fine, but verify, don't assume |
| Model hallucinates an event time between frames it never saw content change at | reasoning over sparse anchors can still overreach | acceptance test's bounds check catches out-of-scene times; in-scene hallucination is a known limit to flag, not solve today |

---

## 6. Guardrails for today

- **Reuse Day 3's sampling positions as the timestamps.** Do not re-derive timing — the values
  already exist in `sample_frames_in_scene`, just wire them into the prompt instead of only the
  filename.
- **Structured output, not prettier prose.** The deliverable is parseable JSON with real seconds,
  not a nicer-sounding caption.
- **Show time, don't ask the model to guess it** — every frame's absolute timestamp must be in
  the prompt context; never ask the model to infer scene-absolute time from scratch.
- **Validate, don't trust.** Parse and bounds-check every event before writing it to
  `captions.json`; malformed or out-of-bounds output is a bug to catch, not pass through.
- **Stay local**, same as every prior day.
- **No quantization work today.** VRAM/precision trade-offs are Day 5 (per the Friday plan) —
  today's frame counts are small enough that Day 3's budget still applies.

---

## 7. Risks / unknowns to raise in the demo

- How should we handle a scene where the model returns zero events (nothing worth flagging) —
  is an empty list valid, or should there always be at least one?
- Do overlapping events (two things happening at once) need to be supported, or is a
  single-timeline assumption fine for now?
- Does dense multi-event output change the safe `frames_per_scene` ceiling from Day 3 (§3), since
  busier scenes with more events may want more frames to ground each one?
- Should `end_time` ever be allowed to equal the *next* scene's start (an event spanning a cut),
  or are events always scene-local by construction? (Lean toward scene-local for now — revisit if
  it becomes a real limitation.)

---

## 8. Config additions (`config/default.yaml`)

```yaml
caption:
  frames_per_scene: 4        # unchanged from Day 3
  max_frames_per_scene: 8    # unchanged from Day 3
  dense_prompt: >
    These frames are timestamped seconds from one continuous shot: {frame_timestamps}.
    Identify distinct events and their real start/end times using ONLY the timestamps shown —
    do not guess times outside what you are given. Return JSON: a list of
    {"event": str, "start_time": float, "end_time": float}.
```

(`{frame_timestamps}` is filled in per-scene at call time from the real sampled positions — this
replaces Day 3's static `prompt` string, which had no per-call substitution.)

---

## 9. Tomorrow (Day 5 preview)

Adding per-frame timestamps and structured output doesn't change frame count, but scaling
`frames_per_scene` up to ground denser multi-event scenes will start pushing on VRAM: Day 5 is
about quantizing the model to fit a 24GB single-GPU budget (FP16 ~20GB leaves no room for vision
tokens/KV cache; Q4_K_M gets weights to ~7-8GB). The precision trade-off is task-dependent — don't
use a microscope to find a forklift.
