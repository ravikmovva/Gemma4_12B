"""Day 1 environment check: is this machine ready to run the baseline locally?

Checks (best-effort, non-fatal so you see the whole picture):
  - Python deps import
  - Accelerator: Apple Silicon (Metal) or NVIDIA (CUDA), with memory
  - Ollama runtime reachable + Gemma model pulled
Run:  python scripts/check_env.py
"""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

OK, BAD, WARN = "[ OK ]", "[FAIL]", "[WARN]"


def check_imports() -> bool:
    ok = True
    for mod in ("cv2", "yaml", "ollama", "numpy"):
        try:
            __import__(mod)
            print(f"{OK} import {mod}")
        except Exception as e:  # noqa: BLE001
            print(f"{BAD} import {mod}: {e}")
            ok = False
    return ok


def _mac_metal() -> None:
    """Apple Silicon: report chip + unified memory (shared by CPU and GPU)."""
    def _sysctl(key: str) -> str:
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""

    chip = _sysctl("machdep.cpu.brand_string") or "Apple Silicon"
    mem_bytes = _sysctl("hw.memsize")
    try:
        gib = int(mem_bytes) / (1024 ** 3)
        # macOS lets Metal wire down ~75% of unified memory by default.
        usable = gib * 0.75
        print(f"{OK} Apple GPU (Metal): {chip}, {gib:.0f} GB unified "
              f"(~{usable:.0f} GB usable by the GPU)")
        if gib >= 24:
            print(f"{OK} plenty of memory for a 12B model — fp16 (~24 GB) fits; "
                  f"Q4/Q8 fit easily. Ollama uses Metal automatically.")
        else:
            print(f"{WARN} {gib:.0f} GB is tight for 12B — prefer a 4-bit (Q4) build.")
    except ValueError:
        print(f"{OK} Apple GPU (Metal): {chip} (Ollama uses Metal automatically).")


def _nvidia_cuda(smi: str) -> None:
    try:
        out = subprocess.run(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        print(f"{OK} NVIDIA GPU (CUDA): {out or 'present'}")
    except Exception as e:  # noqa: BLE001
        print(f"{WARN} nvidia-smi failed: {e}")


def check_gpu() -> None:
    """Detect the local accelerator. Apple Silicon uses the GPU via Metal; there is
    no nvidia-smi on macOS, and that's expected — not a CPU-only fallback."""
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        _mac_metal()
        return
    smi = shutil.which("nvidia-smi")
    if smi:
        _nvidia_cuda(smi)
        return
    print(f"{WARN} No NVIDIA GPU and not Apple Silicon — Ollama will fall back to "
          f"CPU, which is slow for a 12B model.")


def check_model() -> bool:
    try:
        import yaml
        from llm_client import GemmaClient
        cfg = yaml.safe_load(open(pathlib.Path(__file__).resolve().parents[1]
                                   / "config" / "default.yaml"))
        client = GemmaClient(model=cfg["model"]["name"], host=cfg["model"]["host"])
        if client.is_available():
            print(f"{OK} model '{client.model}' reachable at {client.host}")
            return True
        print(f"{BAD} model '{client.model}' NOT found at {client.host}. "
              f"Start Ollama and: ollama pull {client.model}")
        return False
    except Exception as e:  # noqa: BLE001
        print(f"{BAD} model check errored: {e}")
        return False


def main() -> None:
    print("== Gemma4_12B Day 1 environment check ==")
    a = check_imports()
    check_gpu()
    b = check_model()
    print("\n" + ("All critical checks passed. Ready for src/baseline_naive.py."
                  if (a and b) else
                  "Some checks failed — fix the [FAIL] lines above, then re-run."))
    sys.exit(0 if (a and b) else 1)


if __name__ == "__main__":
    main()
