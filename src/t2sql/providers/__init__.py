"""LLM providers behind one thin interface."""

from __future__ import annotations

from pathlib import Path

from t2sql.providers.base import (
    LLMProvider,
    LLMResponse,
    ProviderError,
    ProviderUnavailableError,
)
from t2sql.providers.cache import CachingProvider
from t2sql.providers.fake import FakeProvider

__all__ = [
    "CachingProvider",
    "FakeProvider",
    "LLMProvider",
    "LLMResponse",
    "ProviderError",
    "ProviderUnavailableError",
    "build_provider",
]


def build_provider(
    spec: str,
    *,
    cache_path: Path | str | None = None,
    cache_enabled: bool = True,
) -> LLMProvider:
    """Build a provider from a spec string.

    Format is `backend/model`, split on the FIRST slash only, because model
    names contain colons and slashes (`qwen2.5-coder:7b`, `library/model`).

        ollama/qwen2.5-coder:7b
        anthropic/claude-haiku-4-5
        fake                        (tests only)

    Imports are deferred so that a missing API key for one backend never
    prevents another from being constructed.
    """
    backend, _, model = spec.partition("/")
    backend = backend.strip().lower()

    inner: LLMProvider
    if backend == "ollama":
        from t2sql.providers.ollama import DEFAULT_MODEL, OllamaProvider

        inner = OllamaProvider(model or DEFAULT_MODEL)
    elif backend == "anthropic":
        from t2sql.providers.anthropic import DEFAULT_MODEL, AnthropicProvider

        inner = AnthropicProvider(model or DEFAULT_MODEL)
    elif backend == "fake":
        inner = FakeProvider(model or "SELECT 1")
    else:
        raise ProviderError(
            f"unknown provider backend {backend!r}. Expected one of: ollama, anthropic, fake."
        )

    if cache_path is None:
        return inner
    return CachingProvider(inner, cache_path, enabled=cache_enabled)
