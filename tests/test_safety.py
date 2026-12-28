"""The SELECT-only gate must refuse everything that could change data."""

from __future__ import annotations

import pytest

from t2sql.errors import UnsafeStatementError
from t2sql.safety import assert_single_select, has_order_by, is_single_select

ALLOWED = [
    "SELECT 1",
    "SELECT name FROM singer WHERE age > 30",
    "SELECT name FROM singer ORDER BY age DESC LIMIT 2",
    "WITH c AS (SELECT singer_id FROM song) SELECT COUNT(*) FROM c",
    "SELECT a FROM t UNION SELECT b FROM u",
    "SELECT a FROM t INTERSECT SELECT b FROM u",
    "SELECT a FROM t EXCEPT SELECT b FROM u",
    "SELECT (SELECT MAX(age) FROM singer) AS oldest",
    "select  name  from  singer",  # lowercase and extra whitespace
]

REFUSED = [
    # Direct writes
    "INSERT INTO singer VALUES (9, 'X', 'IN', 20, 1.0)",
    "UPDATE singer SET age = 0",
    "DELETE FROM singer",
    "DROP TABLE singer",
    "CREATE TABLE evil (x INT)",
    "ALTER TABLE singer ADD COLUMN x INT",
    "CREATE VIEW v AS SELECT 1",
    # Statement batching - the classic way to smuggle a write past a naive check
    "SELECT 1; DROP TABLE singer",
    "SELECT 1;DELETE FROM singer",
    # Undoing our own defences
    "PRAGMA query_only = OFF",
    "ATTACH DATABASE 'other.db' AS other",
    "DETACH DATABASE other",
    "VACUUM",
    # Writes hidden inside a CTE
    "WITH x AS (DELETE FROM singer RETURNING *) SELECT * FROM x",
    # Nothing at all
    "",
    "   ",
    # Unparseable input is refused rather than passed through
    "SELEKT * FRM singer",
]


@pytest.mark.parametrize("sql", ALLOWED)
def test_allows_reads(sql: str) -> None:
    assert is_single_select(sql), f"should have been allowed: {sql!r}"


@pytest.mark.parametrize("sql", REFUSED)
def test_refuses_everything_else(sql: str) -> None:
    assert not is_single_select(sql), f"should have been refused: {sql!r}"
    with pytest.raises(UnsafeStatementError):
        assert_single_select(sql)


def test_refusal_message_is_specific() -> None:
    with pytest.raises(UnsafeStatementError, match="found 2"):
        assert_single_select("SELECT 1; SELECT 2")


class TestOrderBySignificance:
    """Row order only matters when the gold query asked for an order."""

    def test_top_level_order_by_detected(self) -> None:
        assert has_order_by("SELECT name FROM singer ORDER BY age")

    def test_no_order_by(self) -> None:
        assert not has_order_by("SELECT name FROM singer")

    def test_order_by_in_subquery_does_not_count(self) -> None:
        # The outer result is unordered even though a subquery sorted rows.
        sql = "SELECT name FROM (SELECT name FROM singer ORDER BY age)"
        assert not has_order_by(sql)

    def test_order_by_in_cte_does_not_count(self) -> None:
        sql = "WITH c AS (SELECT name FROM singer ORDER BY age) SELECT name FROM c"
        assert not has_order_by(sql)

    def test_unparseable_sql_is_treated_as_unordered(self) -> None:
        assert not has_order_by("SELEKT nonsense")
