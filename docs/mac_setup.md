# Mac Setup (Apple Silicon)

Guide for running `Gemma4_12B` on Apple Silicon (M-series) Macs. Verified target:
**M4, 48 GB unified memory** — comfortably more than this project needs.

Gemma 4 12B is a unified, encoder-free multimodal model (text + image + video in),
Apache-2.0, published on both Ollama and Hugging Face.

---

## 1. Inference — use Ollama (recommended)

This project's `src/llm_client.py` already talks to Ollama, so this is the whole setup.
Ollama uses the Apple GPU via **Metal** automatically — no CUDA, no config.

```bash
# Install Ollama (once): https://ollama.com/download  (or: brew install ollama)
ollama serve &                 # start the local runtime

# Pull the Apple-Silicon-optimized build:
ollama pull gemma4:12b-mlx     # MLX build, tuned for Metal
#   ...or the standard build (also works on Mac):
#   ollama pull gemma4:12b      # ~7.6 GB

# Confirm the machine is ready, then run Day 1:
python scripts/check_env.py
python src/baseline_naive.py --video data/sample_short.mp4
```

`config/default.yaml` is already set to `gemma4:12b-mlx`. Switch to `gemma4:12b`
if you prefer the standard build or move to an NVIDIA/Linux box.

### Memory at a glance (why 48 GB is plenty)

| Build | Approx. footprint | Fits in 48 GB? |
|-------|-------------------|----------------|
| Q4 / MLX 4-bit | ~7–8 GB | Easily |
| Q8 | ~13 GB | Easily |
| fp16 (full) | ~24 GB | Yes, with room for KV cache + frames |

macOS lets the GPU wire down ~75% of unified memory (~36 GB here), so even fp16
inference is fine. Expect seconds-per-scene throughput — this is offline batch
captioning, not real-time, so that's acceptable.

---

## 2. Fine-tuning on Mac — use MLX, NOT bitsandbytes/CUDA

**Important:** the QLoRA recipe in the write-up (`bitsandbytes` + CUDA) **does not run on
Apple Silicon** — those are NVIDIA-only. On a Mac, fine-tune with Apple's **MLX** stack.

```bash
pip install mlx-lm mlx-vlm      # Apple's on-device training/inference libs

# LoRA fine-tune (schematic — check current mlx-vlm CLI flags):
python -m mlx_vlm.lora \
    --model google/gemma-4-12B-it \
    --train --data ./data/gold_set \
    --lora-layers 16 \
    --batch-size 1 --iters 1000 \
    --adapter-path ./adapters

# Fuse the adapter back into the base weights when done:
python -m mlx_vlm.fuse \
    --model google/gemma-4-12B-it \
    --adapter-path ./adapters \
    --save-path ./gemma4-12b-warehouse
```

Notes:
- The same fine-tuning *principles* hold — freeze the vision path, adapt the language
  layers with a low-rank LoRA, low LR, few epochs, mix in some general data.
- 48 GB comfortably holds a 12B LoRA fine-tune; a full fine-tune is not advised locally.
- To serve a fused MLX model through Ollama, convert it to GGUF or import it with a
  `Modelfile` (`FROM ./gemma4-12b-warehouse`).

---

## 3. When to reach for Hugging Face

Use `google/gemma-4-12B-it` from Hugging Face only when you need raw weights — i.e. for
the MLX fine-tuning above, or to build a custom serving path. For everyday inference in
this project, Ollama is simpler and faster to set up.

---

## Troubleshooting

- **`check_env.py` says model not found** — is `ollama serve` running? Did the pull finish?
- **Slow first response** — the model loads into memory on first call; subsequent calls are faster.
- **`nvidia-smi` warning** — expected on Mac; `check_env.py` detects Metal instead and reports unified memory.
