# Day 2 Findings — Scene Detection & Threshold Tuning

**Date:** 2026-07-10 · **Owner:** Ravi · **Module:** `src/scene_detect.py`
(ContentDetector + `min_len` merge + `max_len` force-split; metadata via `ffprobe`).

Day 2 goal: cut the video into short, coherent scenes so the model never sees more than a
segment (kills Day 1's Gap 1), and so a scene boundary gives us a timecode for free.

---

## 1. Known-answer test (synthetic) — passes

`data/sample_short.mp4` was built with one hard cut at 12.0s (Loading Bay → Dock Door).

- Returns **exactly 2 scenes**, boundary at **12.000s** (within ±1s).
- `max_len=5` force-splits the 24s clip into **6 segments** (≥5, none over 5s).
- Robust: gives the correct 2-scene result at **every** threshold 12–27.

Covered by `tests/test_scene_detect.py` (12 tests, all green).

---

## 2. Threshold sweep (Task 8)

Swept `threshold` on three clips. Boundaries eyeballed by extracting frames on each side.

### Sintel trailer (`sintel_trailer-1080p.mp4`, cinematic, real cuts + fades)

| threshold | scenes | notes |
|-----------|--------|-------|
| 12 | 12 | **over-segments** — false cuts at ~5.1s & ~9.1s inside the continuous snowy intro (verified: 5.0s and 5.3s are the same shot) |
| 16 | 9  | catches the real ~11.9s fade (black → shaman) |
| 20 | 10 | catches the ~11.9s fade + more montage cuts |
| 24 | 9  | misses the ~11.9s fade; catches the rest |
| 27 | 7  | **under-segments** — misses ~11.9s fade and merges the ending |
| 35 | 5  | under-segments (real cuts merged) |
| 45 | 5  | under-segments |

Eyeballed boundaries:
- **~11.9s = REAL** (fade from black into the shaman shot). Only caught at threshold ≤20 —
  fades produce a small frame-to-frame delta, so ContentDetector needs high sensitivity.
- **~42.2s = MARGINAL** (SINTEL logo over dunes → logo on pure black; the title card persists,
  only the background fades). Catching it over-splits one logical scene.
- **~5.1s / ~9.1s = FALSE** (continuous slow mountain intro; only appear at threshold 12).

### `5mins.mp4` (busy Mexico-City intersection, one continuous locked-off shot → should be 1 scene)

| threshold | scenes | notes |
|-----------|--------|-------|
| 12 | 3 | false cuts (4.8s, 43.4s) from pedestrian/vehicle motion |
| 16 | 3 | false cuts |
| 20 | 2 | one false cut (2.8s) |
| **24** | **1** | correct — no false cuts |
| 27 | 1 | correct |

### `sample_short.mp4`
Correct 2-scene result at every threshold 12–27 (a clean hard cut is easy).

---

## 3. Tuned default: **threshold = 24** (was 27)

Rationale:
- **24 is the lowest threshold that still yields zero false cuts on the busy continuous clip**
  (`5mins.mp4` → 1 scene). Below 24, camera motion / crowd movement starts triggering false cuts.
- At 24 (vs the old 27) it captures **more genuine cuts** on cinematic footage (Sintel 9 vs 7)
  with **no regression** on the surveillance-style and synthetic clips.
- So 24 maximizes sensitivity while staying safe on the target (static-camera, busy) domain.

Changed in `src/scene_detect.py` (`detect_scenes` default + CLI `--threshold` default).

---

## 4. Limits to raise in the demo (carry to later days)

- **One threshold does not generalize across domains.** Cinematic fades want ≤20; busy
  continuous surveillance wants ≥24. 24 is a compromise tuned on daytime + synthetic + cinematic
  clips — it **will need re-tuning on night / dock footage** (headlights, auto-exposure). Sergei
  to source representative night+dock clips (plan §7).
- **Fades / gradual transitions are a known blind spot** of ContentDetector (the ~11.9s Sintel
  fade needs very low threshold). A learned/adaptive detector (e.g. TransNetV2) is the real fix;
  the `max_len` force-split is today's backstop.
- **A scene is a container, not an event.** The `5mins.mp4` single scene still holds many events
  (multiple crossings, a taxi arriving). Localizing events in time is Day 3+ (Gap 2/3), not
  detection's job.
