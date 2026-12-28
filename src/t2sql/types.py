"""Core data types shared by the harness, the datasets and (later) the agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class Question:
    """One benchmark question with its gold answer."""

    question_id: str
    db_id: str
    question: str
    gold_sql: str
    db_path: Path
    # BIRD ships an "evidence" string of external knowledge with each question.
    # Whether the model is allowed to see it is a first-order design decision -
    # see docs/decisions/0004. Spider has no equivalent and leaves this None.
    evidence: str | None = None
    difficulty: str | None = None


@dataclass(slots=True)
class Attempt:
    """A single generate-and-execute cycle, kept for the attempt history."""

    sql: str
    outcome: str
    error: str | None = None


@dataclass(slots=True)
class Prediction:
    """What a question -> SQL function returns.

    Token counts default to zero so that a predictor which makes no model call
    (the gold-echo predictor used to verify the harness) reports an honest zero
    rather than a fabricated estimate.
    """

    sql: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    attempts: list[Attempt] = field(default_factory=list)
    error: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "sql": self.sql,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "attempts": [
                {"sql": a.sql, "outcome": a.outcome, "error": a.error} for a in self.attempts
            ],
            "error": self.error,
        }
