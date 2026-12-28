"""Reference predictors used to verify the harness.

These make no model calls. They exist so that the harness can be checked
against known-correct and known-wrong inputs, which is the only way to know
that an accuracy number means anything.

Agent predictors (Phase 2 onwards) live in t2sql/agent/ and are not part of
this module.
"""

from __future__ import annotations

from collections.abc import Callable

from t2sql.types import Prediction, Question


def gold_echo(question: Question) -> Prediction:
    """Return the gold SQL as the prediction.

    Feeding this to the runner must score 100%. Anything less is a harness bug:
    either the comparison rules reject a query against its own output, or the
    gold SQL itself does not run.

    Token counts are zero because no model was called - reporting a plausible
    estimate here would be exactly the kind of invented number the project
    forbids.
    """
    return Prediction(sql=question.gold_sql)


def always(sql: str) -> Callable[[Question], Prediction]:
    """A predictor that returns the same SQL for every question."""

    def _predict(question: Question) -> Prediction:  # noqa: ARG001
        return Prediction(sql=sql)

    return _predict


def broken(question: Question) -> Prediction:  # noqa: ARG001
    """A predictor that always emits invalid SQL."""
    return Prediction(sql="SELECT * FROM table_that_does_not_exist")


def crashing(question: Question) -> Prediction:  # noqa: ARG001
    """A predictor that raises, to check the runner records PROVIDER_ERROR."""
    raise RuntimeError("simulated provider failure")
