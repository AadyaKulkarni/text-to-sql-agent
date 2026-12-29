"""Result plausibility checks.

The weakest of the four improvements, and the write-up should say so. These
are heuristics over a result set with no access to the right answer; each one
can fire on a correct query.

An empty result is the clearest example: "which singers are over 100 years old"
may correctly return nothing. So the retry prompt built from these concerns
explicitly permits the model to return the same SQL unchanged, and the ablation
measures whether this helps at all. It may well not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from t2sql.compare import _KIND_NUMBER, _kind


@dataclass(frozen=True, slots=True)
class Concern:
    """A reason to doubt a result, phrased for a retry prompt."""

    code: str
    message: str


def check_result(
    rows: list[tuple[Any, ...]],
    *,
    truncated: bool = False,
) -> Concern | None:
    """Return a concern about `rows`, or None if nothing looks wrong.

    Only the first concern is returned: the retry prompt can act on one
    specific doubt far better than on a list.
    """
    if truncated:
        return Concern(
            "truncated",
            "the query returned more rows than the result limit, which usually "
            "means a join condition is missing",
        )

    if not rows:
        return Concern(
            "empty_result",
            "the query returned no rows at all",
        )

    # A single NULL is what an aggregate over an empty selection returns -
    # COUNT would give 0, so a NULL here usually means the filter matched nothing.
    if len(rows) == 1 and len(rows[0]) == 1 and rows[0][0] is None:
        return Concern(
            "null_aggregate",
            "the query returned a single NULL, which usually means the aggregate "
            "was computed over zero matching rows",
        )

    # A single zero from a COUNT-shaped query is suspicious for the same reason,
    # though it is legitimately the answer often enough that it is only a hint.
    if (
        len(rows) == 1
        and len(rows[0]) == 1
        and _kind(rows[0][0]) == _KIND_NUMBER
        and float(rows[0][0]) == 0.0
    ):
        return Concern(
            "zero_aggregate",
            "the query returned a single 0, which may mean the filter matched no rows",
        )

    return None
