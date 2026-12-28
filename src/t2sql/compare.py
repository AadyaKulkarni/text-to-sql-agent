"""Result-set comparison for execution accuracy.

Execution accuracy asks: does the predicted SQL return the same thing as the
gold SQL? "The same thing" needs five decisions, each of which changes the
headline number. They are implemented here and justified in
docs/decisions/0001-result-comparison-rules.md.

  1. Row order     - significant only when the gold query has ORDER BY.
  2. Duplicates    - significant. Compared as multisets, not sets.
  3. Column order  - positional by default; names ignored entirely.
  4. NULL          - NULL equals NULL (unlike SQL's own three-valued logic).
  5. Floats        - compared with a relative tolerance, not exactly.

Changing any of these changes every accuracy figure, so the config used for a
run is recorded in that run's output.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import permutations
from typing import Any

from t2sql.db import QueryResult
from t2sql.errors import Outcome
from t2sql.safety import has_order_by

# Value kinds, used to give heterogeneous SQLite values a total order.
_KIND_NULL = 0
_KIND_NUMBER = 1
_KIND_TEXT = 2


@dataclass(frozen=True, slots=True)
class ComparisonConfig:
    """Knobs that affect what counts as a correct answer."""

    # Tolerance exists only to absorb floating-point representation noise
    # between two equivalent computations (AVG(x) vs SUM(x)/COUNT(x) differ by
    # a few ULPs, i.e. ~1e-16 relative). It must NOT be loose enough to absorb
    # a genuine difference: at rel_tol=1e-6 a monetary value of 1_250_000 would
    # treat anything within +/-1.25 as equal, which silently inflates accuracy.
    float_rel_tol: float = 1e-9
    float_abs_tol: float = 1e-12

    # Off by default: strict positional column comparison, which matches BIRD's
    # official evaluator. Turning it on makes the comparison permissive about
    # column order, closer to Spider's official evaluator. See decision 0001.
    allow_column_permutation: bool = False
    max_permutation_columns: int = 7
    max_permutation_rows: int = 1000

    def describe(self) -> dict[str, Any]:
        """Serialisable record of the rules, written into every run's output."""
        return {
            "float_rel_tol": self.float_rel_tol,
            "float_abs_tol": self.float_abs_tol,
            "allow_column_permutation": self.allow_column_permutation,
            "max_permutation_columns": self.max_permutation_columns,
            "max_permutation_rows": self.max_permutation_rows,
            "row_order": "significant only when gold SQL has a top-level ORDER BY",
            "duplicate_rows": "significant (multiset comparison)",
            "column_names": "ignored",
            "null_equality": "NULL == NULL",
            "nan_equality": "NaN == NaN",
            "text_vs_number": "distinct ('3' != 3)",
        }


def _kind(value: Any) -> int:
    if value is None:
        return _KIND_NULL
    if isinstance(value, bool | int | float):
        return _KIND_NUMBER
    return _KIND_TEXT


def _as_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _canonical(value: Any) -> tuple[int, float, str]:
    """A hashable, totally ordered key for sorting rows.

    Floats are rounded to 6 significant figures so that two values which are
    equal within tolerance also sort adjacently - otherwise tolerance-equal
    rows could land in different positions and compare unequal.
    """
    kind = _kind(value)
    if kind == _KIND_NULL:
        return (_KIND_NULL, 0.0, "")
    if kind == _KIND_NUMBER:
        f = float(value)
        if math.isnan(f):
            return (_KIND_NUMBER, math.inf, "nan")
        if f == 0.0:
            return (_KIND_NUMBER, 0.0, "")
        # Rounded far finer than float_rel_tol, so this only affects ordering,
        # never equality: values equal within tolerance still sort adjacently,
        # while genuinely distinct values keep a stable relative order.
        return (_KIND_NUMBER, float(f"{f:.12e}"), "")
    return (_KIND_TEXT, 0.0, _as_text(value))


def _row_sort_key(row: tuple[Any, ...]) -> tuple[tuple[int, float, str], ...]:
    return tuple(_canonical(v) for v in row)


def values_equal(a: Any, b: Any, config: ComparisonConfig) -> bool:
    """Compare two scalar cells under the configured rules."""
    ka, kb = _kind(a), _kind(b)
    if ka != kb:
        return False
    if ka == _KIND_NULL:
        return True
    if ka == _KIND_NUMBER:
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        if math.isnan(fa) or math.isnan(fb):
            return False
        if math.isinf(fa) or math.isinf(fb):
            return fa == fb
        return math.isclose(fa, fb, rel_tol=config.float_rel_tol, abs_tol=config.float_abs_tol)
    return _as_text(a) == _as_text(b)


def _rows_equal(
    gold_rows: list[tuple[Any, ...]],
    pred_rows: list[tuple[Any, ...]],
    config: ComparisonConfig,
) -> bool:
    """Element-wise comparison of two equally ordered, equally shaped row lists."""
    if len(gold_rows) != len(pred_rows):
        return False
    return all(
        len(g) == len(p) and all(values_equal(gv, pv, config) for gv, pv in zip(g, p, strict=True))
        for g, p in zip(gold_rows, pred_rows, strict=True)
    )


def _compare_in_fixed_column_order(
    gold_rows: list[tuple[Any, ...]],
    pred_rows: list[tuple[Any, ...]],
    *,
    order_matters: bool,
    config: ComparisonConfig,
) -> bool:
    if order_matters:
        return _rows_equal(gold_rows, pred_rows, config)
    # Multiset comparison: sort both sides by a canonical key, then compare
    # position by position. This preserves duplicate counts, which a set
    # comparison would discard.
    return _rows_equal(
        sorted(gold_rows, key=_row_sort_key),
        sorted(pred_rows, key=_row_sort_key),
        config,
    )


def results_match(
    gold_rows: list[tuple[Any, ...]],
    pred_rows: list[tuple[Any, ...]],
    *,
    order_matters: bool,
    config: ComparisonConfig | None = None,
) -> bool:
    """True if the two result sets are equal under the configured rules."""
    cfg = config or ComparisonConfig()

    if len(gold_rows) != len(pred_rows):
        return False
    if not gold_rows:
        return True

    n_cols = len(gold_rows[0])
    if any(len(r) != n_cols for r in pred_rows):
        return False

    if _compare_in_fixed_column_order(
        gold_rows, pred_rows, order_matters=order_matters, config=cfg
    ):
        return True

    if not cfg.allow_column_permutation:
        return False
    if n_cols > cfg.max_permutation_columns or len(gold_rows) > cfg.max_permutation_rows:
        return False

    # Try reorderings of the predicted columns. Bounded by the caps above
    # because this is factorial in the column count.
    for perm in permutations(range(n_cols)):
        if perm == tuple(range(n_cols)):
            continue  # already tried
        permuted = [tuple(row[i] for i in perm) for row in pred_rows]
        if _compare_in_fixed_column_order(
            gold_rows, permuted, order_matters=order_matters, config=cfg
        ):
            return True
    return False


def _is_single_number(rows: list[tuple[Any, ...]]) -> bool:
    return len(rows) == 1 and len(rows[0]) == 1 and _kind(rows[0][0]) == _KIND_NUMBER


def compare_query_results(
    gold: QueryResult,
    pred: QueryResult,
    *,
    gold_sql: str,
    config: ComparisonConfig | None = None,
) -> Outcome:
    """Full comparison of two executed queries, returning a taxonomy Outcome.

    Order sensitivity is derived from the gold SQL: a result is only required
    to be in a particular order if the question asked for one.
    """
    cfg = config or ComparisonConfig()

    # The gold query failing is our problem, not the model's. Surface it.
    if not gold.ok:
        return Outcome.GOLD_FAILED
    if not pred.ok:
        return pred.outcome

    gold_cols = len(gold.rows[0]) if gold.rows else len(gold.column_names)
    pred_cols = len(pred.rows[0]) if pred.rows else len(pred.column_names)
    if gold_cols != pred_cols:
        return Outcome.SHAPE_MISMATCH

    order_matters = has_order_by(gold_sql)

    if results_match(gold.rows, pred.rows, order_matters=order_matters, config=cfg):
        return Outcome.OK

    if gold.rows and not pred.rows:
        return Outcome.EMPTY_RESULT_MISMATCH
    if _is_single_number(gold.rows) and _is_single_number(pred.rows):
        # Both sides returned one number and the numbers differ. Usually a
        # wrong aggregate or a wrong filter. This is a heuristic label, not a
        # proof - see docs/decisions/0001.
        return Outcome.SCALAR_MISMATCH
    return Outcome.RESULT_MISMATCH
