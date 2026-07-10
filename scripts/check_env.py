"""Day 1 environment check: is this machine ready to run the baseline locally?

Checks (best-effort, non-fatal so you see the whole picture):
  - Python deps import
  - GPU visibility (nvidia-smi if present)
  - Ollama runtime reachable + Gemma model pulled
Run:  python scripts/check_env.py
"""
from __future__ import annotations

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


def check_gpu() -> None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        print(f"{WARN} nvidia-smi not found — no NVIDIA GPU detected (CPU will be slow).")
        return
    try:
        out = subprocess.run(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        print(f"{OK} GPU: {out or 'present'}")
    except Exception as e:  # noqa: BLE001
        print(f"{WARN} nvidia-smi failed: {e}")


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
