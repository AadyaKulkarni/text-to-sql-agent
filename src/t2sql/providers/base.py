"""The LLM interface the rest of the project codes against.

Deliberately thin: one method, plain data in and out. Everything above this
layer - prompting, schema linking, the self-correction loop - is provider
agnostic, so swapping Ollama for a hosted model is a flag, not a refactor.

Implemented with stdlib `urllib` rather than an SDK. The surface actually
needed is one POST and a token count, and a hand-written client keeps the
dependency list short enough that every line of the request path can be
explained.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """One completion, with the token counts the provider actually reported.

    Token counts are never estimated. If a provider does not report them they
    stay at zero and the metric is reported as unavailable, because a plausible
    guess in a cost column is indistinguishable from a measurement.
    """

    text: str
    prompt_tokens: int
    completion_tokens: int
    model: str
    latency_seconds: float
    cached: bool = False

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ProviderError(RuntimeError):
    """A provider could not produce a completion.

    Raised rather than returned so that the runner records it as
    PROVIDER_ERROR - a fault of ours, counted separately from model mistakes.
    """


class ProviderUnavailableError(ProviderError):
    """The provider could not be reached at all (not running, bad host, DNS)."""


@runtime_checkable
class LLMProvider(Protocol):
    """Anything that can turn a prompt into text."""

    @property
    def name(self) -> str:
        """Short identifier recorded with every run, e.g. 'ollama'."""
        ...

    @property
    def model(self) -> str:
        """Exact model identifier, recorded with every run."""
        ...

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Return a completion for `prompt`.

        Raises:
            ProviderError: on any failure to obtain a completion.
        """
        ...
