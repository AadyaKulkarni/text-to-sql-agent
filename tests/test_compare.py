"""Comparison semantics.

Every assertion here corresponds to a documented rule in
docs/decisions/0001-result-comparison-rules.md. If a rule changes, a test here
must change with it - that coupling is deliberate.
"""

from __future__ import annotations

from pathlib import Path

from t2sql.compare import (
    ComparisonConfig,
    compare_query_results,
    results_match,
    values_equal,
)
from t2sql.db import QueryResult, execute_select, open_readonly
from t2sql.errors import Outcome

CFG = ComparisonConfig()


def ok(rows: list[tuple], cols: list[str] | None = None) -> QueryResult:
    """Build a successful QueryResult for comparison tests."""
    n = len(rows[0]) if rows else 0
    return QueryResult(
        outcome=Outcome.OK,
        rows=rows,
        column_names=cols or [f"c{i}" for i in range(n)],
    )


class TestRowOrder:
    """Rule 1: order is significant only when the gold query has ORDER BY."""

    def test_order_ignored_without_order_by(self) -> None:
        assert results_match([(1,), (2,)], [(2,), (1,)], order_matters=False)

    def test_order_enforced_with_order_by(self) -> None:
        assert not results_match([(1,), (2,)], [(2,), (1,)], order_matters=True)

    def test_same_order_passes_when_enforced(self) -> None:
        assert results_match([(1,), (2,)], [(1,), (2,)], order_matters=True)

    def test_derived_from_gold_sql(self) -> None:
        gold = ok([("Ava",), ("Ben",)])
        pred = ok([("Ben",), ("Ava",)])
        # Unordered question: either order is acceptable.
        assert compare_query_results(gold, pred, gold_sql="SELECT name FROM singer") is Outcome.OK
        # Ordered question: the order is part of the answer.
        assert (
            compare_query_results(gold, pred, gold_sql="SELECT name FROM singer ORDER BY name")
            is Outcome.RESULT_MISMATCH
        )


class TestDuplicates:
    """Rule 2: duplicate rows are significant - multiset, not set."""

    def test_extra_duplicate_is_a_mismatch(self) -> None:
        assert not results_match([(1,)], [(1,), (1,)], order_matters=False)

    def test_missing_duplicate_is_a_mismatch(self) -> None:
        assert not results_match([(1,), (1,)], [(1,)], order_matters=False)

    def test_matching_duplicates_pass(self) -> None:
        assert results_match([(1,), (1,), (2,)], [(2,), (1,), (1,)], order_matters=False)

    def test_distinct_vs_non_distinct_is_caught(self) -> None:
        """SELECT title vs SELECT DISTINCT title must not score as equal."""
        gold = ok([("Monsoon",), ("Monsoon",), ("Quiet",)])
        pred = ok([("Monsoon",), ("Quiet",)])
        assert (
            compare_query_results(gold, pred, gold_sql="SELECT title FROM song") is not Outcome.OK
        )


class TestColumns:
    """Rule 3: names ignored, position significant unless permutation is enabled."""

    def test_column_names_are_ignored(self) -> None:
        gold = ok([(1,)], ["count(*)"])
        pred = ok([(1,)], ["total"])
        assert compare_query_results(gold, pred, gold_sql="SELECT COUNT(*) FROM t") is Outcome.OK

    def test_column_count_mismatch_is_shape_mismatch(self) -> None:
        gold = ok([("Ava", 34)])
        pred = ok([("Ava",)])
        assert (
            compare_query_results(gold, pred, gold_sql="SELECT name, age FROM singer")
            is Outcome.SHAPE_MISMATCH
        )

    def test_swapped_columns_fail_by_default(self) -> None:
        assert not results_match([("Ava", 34)], [(34, "Ava")], order_matters=False)

    def test_swapped_columns_pass_when_permutation_enabled(self) -> None:
        cfg = ComparisonConfig(allow_column_permutation=True)
        assert results_match([("Ava", 34)], [(34, "Ava")], order_matters=False, config=cfg)

    def test_permutation_respects_column_cap(self) -> None:
        cfg = ComparisonConfig(allow_column_permutation=True, max_permutation_columns=2)
        gold = [(1, 2, 3)]
        pred = [(3, 2, 1)]
        assert not results_match(gold, pred, order_matters=False, config=cfg)


class TestNulls:
    """Rule 4: NULL equals NULL for comparison purposes."""

    def test_null_equals_null(self) -> None:
        assert values_equal(None, None, CFG)

    def test_null_not_equal_to_zero(self) -> None:
        assert not values_equal(None, 0, CFG)

    def test_null_not_equal_to_empty_string(self) -> None:
        assert not values_equal(None, "", CFG)

    def test_null_rows_compare(self) -> None:
        assert results_match([("Cleo", None)], [("Cleo", None)], order_matters=False)

    def test_null_vs_value_is_a_mismatch(self) -> None:
        assert not results_match([("Cleo", None)], [("Cleo", 0)], order_matters=False)


class TestFloats:
    """Rule 5: floats compare within a relative tolerance."""

    def test_tiny_difference_is_equal(self) -> None:
        assert values_equal(1250000.5, 1250000.5000001, CFG)

    def test_real_difference_is_not_equal(self) -> None:
        assert not values_equal(1250000.5, 1250001.5, CFG)

    def test_int_and_float_of_same_value_are_equal(self) -> None:
        assert values_equal(3, 3.0, CFG)

    def test_bool_compares_as_number(self) -> None:
        assert values_equal(True, 1, CFG)

    def test_text_number_is_not_a_number(self) -> None:
        assert not values_equal("3", 3, CFG)

    def test_nan_equals_nan(self) -> None:
        assert values_equal(float("nan"), float("nan"), CFG)

    def test_float_rows_sort_consistently_within_tolerance(self) -> None:
        gold = [(1.0000000001,), (2.0,)]
        pred = [(2.0,), (1.0,)]
        assert results_match(gold, pred, order_matters=False)

    def test_zero_handling(self) -> None:
        assert values_equal(0.0, 0.0, CFG)
        assert values_equal(0.0, -0.0, CFG)
        assert not values_equal(0.0, 1e-3, CFG)


class TestOutcomeClassification:
    def test_gold_failure_is_attributed_to_the_harness(self) -> None:
        gold = QueryResult(outcome=Outcome.NO_SUCH_TABLE, error="no such table")
        pred = ok([(1,)])
        assert compare_query_results(gold, pred, gold_sql="SELECT 1") is Outcome.GOLD_FAILED

    def test_prediction_error_is_passed_through(self) -> None:
        gold = ok([(1,)])
        pred = QueryResult(outcome=Outcome.NO_SUCH_COLUMN, error="no such column: x")
        assert compare_query_results(gold, pred, gold_sql="SELECT 1") is Outcome.NO_SUCH_COLUMN

    def test_empty_prediction_against_non_empty_gold(self) -> None:
        gold = ok([("Ava",)])
        pred = QueryResult(outcome=Outcome.OK, rows=[], column_names=["name"])
        assert (
            compare_query_results(gold, pred, gold_sql="SELECT name FROM singer")
            is Outcome.EMPTY_RESULT_MISMATCH
        )

    def test_both_empty_is_correct(self) -> None:
        gold = QueryResult(outcome=Outcome.OK, rows=[], column_names=["name"])
        pred = QueryResult(outcome=Outcome.OK, rows=[], column_names=["name"])
        assert compare_query_results(gold, pred, gold_sql="SELECT name FROM singer") is Outcome.OK

    def test_differing_scalars_flagged_as_scalar_mismatch(self) -> None:
        gold = ok([(4,)])
        pred = ok([(3,)])
        assert (
            compare_query_results(gold, pred, gold_sql="SELECT COUNT(*) FROM singer")
            is Outcome.SCALAR_MISMATCH
        )

    def test_general_mismatch(self) -> None:
        gold = ok([("Ava", 34), ("Ben", 41)])
        pred = ok([("Ava", 34), ("Cleo", 29)])
        assert (
            compare_query_results(gold, pred, gold_sql="SELECT name, age FROM singer")
            is Outcome.RESULT_MISMATCH
        )


class TestAgainstRealSqlite:
    """End-to-end on an actual database, not hand-built row lists."""

    def test_equivalent_sql_written_differently_scores_correct(self, tiny_db: Path) -> None:
        gold_sql = "SELECT name FROM singer WHERE country = 'India'"
        pred_sql = "SELECT s.name FROM singer AS s WHERE s.country LIKE 'India'"
        with open_readonly(tiny_db) as conn:
            gold = execute_select(conn, gold_sql)
            pred = execute_select(conn, pred_sql)
        assert compare_query_results(gold, pred, gold_sql=gold_sql) is Outcome.OK

    def test_wrong_aggregate_is_caught(self, tiny_db: Path) -> None:
        gold_sql = "SELECT COUNT(*) FROM singer"
        pred_sql = "SELECT COUNT(DISTINCT age) FROM singer"
        with open_readonly(tiny_db) as conn:
            gold = execute_select(conn, gold_sql)
            pred = execute_select(conn, pred_sql)
        assert compare_query_results(gold, pred, gold_sql=gold_sql) is Outcome.SCALAR_MISMATCH

    def test_null_aware_average_matches(self, tiny_db: Path) -> None:
        """AVG skips NULLs in SQLite; both sides should agree on that."""
        gold_sql = "SELECT AVG(net_worth) FROM singer"
        with open_readonly(tiny_db) as conn:
            gold = execute_select(conn, gold_sql)
            pred = execute_select(conn, "SELECT SUM(net_worth) / COUNT(net_worth) FROM singer")
        assert compare_query_results(gold, pred, gold_sql=gold_sql) is Outcome.OK

    def test_order_by_direction_matters(self, tiny_db: Path) -> None:
        gold_sql = "SELECT name FROM singer ORDER BY age DESC"
        with open_readonly(tiny_db) as conn:
            gold = execute_select(conn, gold_sql)
            pred = execute_select(conn, "SELECT name FROM singer ORDER BY age ASC")
        assert compare_query_results(gold, pred, gold_sql=gold_sql) is not Outcome.OK
