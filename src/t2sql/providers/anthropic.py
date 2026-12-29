"""Anthropic backend.

Present so that "the model is swappable" is demonstrated rather than asserted:
the same pipeline, prompts and harness run against a hosted model by changing
one flag. Requires ANTHROPIC_API_KEY and costs money per call, so nothing
selects it by default.
"""

from __future__ import annotations

import os
import time

from t2sql.providers._http import post_json
from t2sql.providers.base import LLMResponse, ProviderError

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
DEFAULT_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-4-5")


class AnthropicProvider:
    """Messages API client."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        timeout: float = 120.0,
        max_attempts: int = 3,
    ) -> None:
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ProviderError(
                "ANTHROPIC_API_KEY is not set. Export it, or use "
                "--provider ollama/<model> to run locally at no cost."
            )
        self._api_key = key
        self._model = model
        self._timeout = timeout
        self._max_attempts = max_attempts

    @property
    def name(self) -> str:
        return "anthropic"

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
        payload: dict[str, object] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            payload["system"] = system

        started = time.perf_counter()
        response = post_json(
            API_URL,
            payload,
            headers={"x-api-key": self._api_key, "anthropic-version": API_VERSION},
            timeout=self._timeout,
            max_attempts=self._max_attempts,
        )
        elapsed = time.perf_counter() - started

        blocks = response.get("content")
        if not isinstance(blocks, list) or not blocks:
            raise ProviderError(f"unexpected response shape: keys={sorted(response)}")
        text = "".join(
            str(b.get("text", ""))
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        )
        usage = response.get("usage") or {}

        return LLMResponse(
            text=text,
            prompt_tokens=int(usage.get("input_tokens", 0)),
            completion_tokens=int(usage.get("output_tokens", 0)),
            model=self._model,
            latency_seconds=elapsed,
        )
