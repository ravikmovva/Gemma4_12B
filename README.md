# Gemma4_12B — Local Dense Video Captioning

Turn long, silent incident-review footage into a scrollable, timestamped timeline of
dense captions — running entirely on one local GPU with **Gemma 4 12B**. Nothing leaves
the building.

```
Source video  →  Scene detection  →  Frame sampling  →  Gemma 4 12B (local)  →  Timestamped captions
```

## Layout

```
Gemma4_12B/
├── README.md
├── requirements.txt
├── config/default.yaml
├── src/                  # scene detect, captioning, eval metrics
├── bench/                # model comparison harness
├── scripts/              # env check, eval prep, budget measurement
├── data/eval_scenes/     # frozen ActivityNet gold + manifest
└── docs/mac_setup.md     # Apple Silicon / Ollama notes
```

## Quick start

```bash
# 0. Python env
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Local model runtime (Ollama) must be running, with the model pulled:
#    ollama pull gemma4:12b-mlx    # Apple Silicon build (see docs/mac_setup.md)
#    ollama pull gemma4:12b        # standard build (NVIDIA/Linux)

# 2. Confirm the machine is ready
python scripts/check_env.py

# 3. Run dense captioning on a short clip
python src/caption_scenes.py --video data/sample_short.mp4
```

## Eval set (ActivityNet Captions)

Quality scoring uses a frozen subset of [ActivityNet Captions](https://cs.stanford.edu/people/ranjaykrishna/densevid/) validation annotations (public JSON; videos from YouTube):

```bash
python scripts/prepare_activitynet_eval.py              # manifest + gold labels (30 videos)
python scripts/prepare_activitynet_eval.py --download-videos   # fetch MP4s (yt-dlp; some ids may be dead)
```

Artifacts: `data/eval_scenes/manifest.json`, `data/eval_scenes/gold/*.json` (committed). Videos stay under `data/activitynet/videos/` (git-ignored).

Run quality + efficiency comparison (uses manifest from config):

```bash
python bench/compare_models.py --dry-run --cap-videos 2   # smoke test, no Ollama
python bench/compare_models.py --cap-videos 5 --models g12,q32   # real run on subset
python bench/score_predictions.py bench/results/predictions_<stamp>.jsonl   # re-score only
```


| Day | Adds | Fixes the gap from |
|-----|------|--------------------|
| **1 (today)** | Env + naive baseline to expose the gaps | — |
| 2 | Scene detection (content-aware + max-length guard) | blind sampling |
| 3 | Local Gemma per scene, multi-frame sampling | one caption for everything |
| 4 | Temporal grounding (timestamps in the prompt) | no "when" |
| 5 | Quantize + window + merge + evaluate (tIoU, SODA_c) | won't fit / no number |

**Apple Silicon?** See [`docs/mac_setup.md`](docs/mac_setup.md) — Ollama pull, memory notes, and MLX (not CUDA) for fine-tuning.
