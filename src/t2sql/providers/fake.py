"""Deterministic in-process provider for tests.

Every test above the provider layer uses this: tests that depend on a real
model are not tests, they are weather reports. It also records the prompts it
received, which is how the prompt-construction tests assert that schema
linking actually shrank the schema.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from t2sql.providers.base import LLMResponse, ProviderError


class FakeProvider:
    """Returns scripted responses and remembers what it was asked."""

    def __init__(
        self,
        responses: Sequence[str] | Callable[[str], str] | str = "SELECT 1",
        *,
        model: str = "fake-model",
        prompt_tokens: int = 100,
        completion_tokens: int = 10,
        fail_after: int | None = None,
    ) -> None:
        self._responses = responses
        self._model = model
        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens
        self._fail_after = fail_after
        self.prompts: list[str] = []
        self.systems: list[str | None] = []
        self.call_count = 0

    @property
    def name(self) -> str:
        return "fake"

    @property
    def model(self) -> str:
        return self._model

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 512,  # noqa: ARG002 - part of the LLMProvider signature
        temperature: float = 0.0,  # noqa: ARG002 - part of the LLMProvider signature
    ) -> LLMResponse:
        self.prompts.append(prompt)
        self.systems.append(system)
        self.call_count += 1

        if self._fail_after is not None and self.call_count > self._fail_after:
            raise ProviderError(f"fake provider failing after {self._fail_after} calls")

        if callable(self._responses):
            text = self._responses(prompt)
        elif isinstance(self._responses, str):
            text = self._responses
        else:
            index = min(self.call_count - 1, len(self._responses) - 1)
            text = self._responses[index]

        return LLMResponse(
            text=text,
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
            model=self._model,
            latency_seconds=0.0,
        )
