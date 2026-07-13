"""Thin wrapper around the local Gemma 4 12B model served by Ollama.

Kept intentionally small on Day 1: one method to caption a list of image paths.
Later days extend this (per-scene prompts, timestamped prompts) without changing callers.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

import ollama


@dataclass
class GemmaClient:
    model: str = "gemma4:12b"          # PLACEHOLDER tag — confirm for your runtime
    host: str = "http://localhost:11434"
    temperature: float = 0.2
    num_ctx: int = 8192

    def __post_init__(self) -> None:
        # A dedicated client lets us point at a specific local host/port.
        self._client = ollama.Client(host=self.host)

    def caption(self, image_paths: Sequence[str], prompt: str) -> str:
        """Send images + a prompt to the local model and return the text reply."""
        if not image_paths:
            raise ValueError("caption() needs at least one image path")
        resp = self._client.chat(
            model=self.model,
            messages=[{
                "role": "user",
                "content": prompt,
                "images": list(image_paths),
            }],
            options={"temperature": self.temperature, "num_ctx": self.num_ctx},
        )
        return resp["message"]["content"].strip()

    def caption_json(
        self,
        image_paths: Sequence[str],
        prompt: str,
        *,
        json_schema: dict | str | None = None,
    ) -> str:
        """Like `caption()`, but request structured JSON from Ollama.

        ``json_schema`` may be a JSON-schema dict (Ollama ``format`` param) or the
        string ``"json"`` for schema-free JSON mode. Day 4 uses a schema so the model
        returns a predictable ``events`` list.
        """
        if not image_paths:
            raise ValueError("caption_json() needs at least one image path")
        fmt: dict | str = json_schema if json_schema is not None else "json"
        resp = self._client.chat(
            model=self.model,
            messages=[{
                "role": "user",
                "content": prompt,
                "images": list(image_paths),
            }],
            format=fmt,
            options={"temperature": self.temperature, "num_ctx": self.num_ctx},
        )
        return resp["message"]["content"].strip()

    def caption_json_with_stats(
        self,
        image_paths: Sequence[str],
        prompt: str,
        *,
        json_schema: dict | str | None = None,
    ) -> dict:
        """Like `caption_json()`, but also returns latency and Ollama token counts."""
        if not image_paths:
            raise ValueError("caption_json_with_stats() needs at least one image path")
        fmt: dict | str = json_schema if json_schema is not None else "json"
        t0 = time.perf_counter()
        resp = self._client.chat(
            model=self.model,
            messages=[{
                "role": "user",
                "content": prompt,
                "images": list(image_paths),
            }],
            format=fmt,
            options={"temperature": self.temperature, "num_ctx": self.num_ctx},
        )
        return {
            "text": resp["message"]["content"].strip(),
            "wall_seconds": time.perf_counter() - t0,
            "prompt_tokens": resp.get("prompt_eval_count"),
            "eval_tokens": resp.get("eval_count"),
        }

    def caption_with_stats(self, image_paths: Sequence[str], prompt: str) -> dict:
        """Like `caption()`, but also surfaces wall-clock latency and Ollama's own
        token counts (`prompt_eval_count`, `eval_count`) — used by Day 3's frames-per-
        scene budget measurement (PLAN_DAY3.md task 9) to pick a safe ceiling instead
        of guessing.
        """
        if not image_paths:
            raise ValueError("caption_with_stats() needs at least one image path")
        t0 = time.perf_counter()
        resp = self._client.chat(
            model=self.model,
            messages=[{
                "role": "user",
                "content": prompt,
                "images": list(image_paths),
            }],
            options={"temperature": self.temperature, "num_ctx": self.num_ctx},
        )
        return {
            "text": resp["message"]["content"].strip(),
            "wall_seconds": time.perf_counter() - t0,
            "prompt_tokens": resp.get("prompt_eval_count"),
            "eval_tokens": resp.get("eval_count"),
        }

    def is_available(self) -> bool:
        """True if the runtime is reachable and the model is present locally."""
        try:
            tags = self._client.list().get("models", [])
            names = {m.get("model") or m.get("name") for m in tags}
            return any(self.model.split(":")[0] in (n or "") for n in names)
        except Exception:
            return False
