"""Ollama backend - a locally served model, which costs nothing to run.

Ollama reports real token counts (`prompt_eval_count`, `eval_count`), so the
token column in the ablation table is measured rather than estimated even on a
zero-budget setup.
"""

from __future__ import annotations

import os
import time

from t2sql.providers._http import post_json
from t2sql.providers.base import LLMResponse, ProviderError

DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:7b")


class OllamaProvider:
    """Chat completions from a local Ollama server."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        host: str = DEFAULT_HOST,
        timeout: float = 180.0,
        max_attempts: int = 3,
    ) -> None:
        self._model = model
        self._host = host.rstrip("/")
        self._timeout = timeout
        self._max_attempts = max_attempts

    @property
    def name(self) -> str:
        return "ollama"

    @property
    def model(self) -> str:
        return self._model

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> LLMResponse:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        started = time.perf_counter()
        payload = post_json(
            f"{self._host}/api/chat",
            {
                "model": self._model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                    # Greedy decoding so a re-run of the same configuration
                    # reproduces the same number.
                    "top_p": 1.0,
                    "seed": 0,
                },
            },
            timeout=self._timeout,
            max_attempts=self._max_attempts,
        )
        elapsed = time.perf_counter() - started

        message = payload.get("message")
        if not isinstance(message, dict) or "content" not in message:
            raise ProviderError(
                f"unexpected Ollama response shape: keys={sorted(payload)}. "
                f"Is '{self._model}' pulled? Try: ollama pull {self._model}"
            )

        return LLMResponse(
            text=str(message["content"]),
            prompt_tokens=int(payload.get("prompt_eval_count", 0)),
            completion_tokens=int(payload.get("eval_count", 0)),
            model=self._model,
            latency_seconds=elapsed,
        )
