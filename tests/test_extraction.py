"""SQL extraction from model output.

A correct query that the extractor mangles is recorded as a model failure, so
this is pinned hard.
"""

from __future__ import annotations

import pytest

from t2sql.extraction import extract_sql


class TestFencedBlocks:
    def test_sql_fence(self) -> None:
        assert extract_sql("```sql\nSELECT 1\n```") == "SELECT 1"

    def test_bare_fence(self) -> None:
        assert extract_sql("```\nSELECT 1\n```") == "SELECT 1"

    def test_dialect_fence(self) -> None:
        assert extract_sql("```sqlite\nSELECT 1\n```") == "SELECT 1"

    def test_prose_around_fence(self) -> None:
        text = "Sure! Here's the query:\n\n```sql\nSELECT name FROM t\n```\n\nHope that helps."
        assert extract_sql(text) == "SELECT name FROM t"

    def test_picks_the_fence_containing_a_statement(self) -> None:
        """A model may fence the schema first and the answer second."""
        text = "Schema:\n```\nCREATE TABLE t (a INT)\n```\nAnswer:\n```sql\nSELECT a FROM t\n```"
        assert extract_sql(text) == "SELECT a FROM t"

    def test_multiline_sql_is_preserved(self) -> None:
        text = "```sql\nSELECT a\nFROM t\nWHERE b = 1\n```"
        assert extract_sql(text) == "SELECT a\nFROM t\nWHERE b = 1"


class TestUnfenced:
    def test_bare_select(self) -> None:
        assert extract_sql("SELECT 1") == "SELECT 1"

    def test_leading_prose(self) -> None:
        assert extract_sql("Here is the query: \nSELECT a FROM t") == "SELECT a FROM t"

    def test_trailing_explanation_is_dropped(self) -> None:
        text = "SELECT a FROM t\nThis query returns column a."
        assert extract_sql(text) == "SELECT a FROM t"

    def test_with_cte(self) -> None:
        assert extract_sql("WITH c AS (SELECT 1) SELECT * FROM c") == (
            "WITH c AS (SELECT 1) SELECT * FROM c"
        )

    def test_lowercase_select(self) -> None:
        assert extract_sql("select a from t") == "select a from t"


class TestStatementSplitting:
    def test_only_first_statement_kept(self) -> None:
        assert extract_sql("SELECT 1; DROP TABLE t") == "SELECT 1"

    def test_semicolon_inside_string_is_not_a_split(self) -> None:
        sql = "SELECT a FROM t WHERE note = 'x;y'"
        assert extract_sql(sql) == sql

    def test_semicolon_inside_double_quotes(self) -> None:
        sql = 'SELECT a FROM t WHERE note = "x;y"'
        assert extract_sql(sql) == sql

    def test_trailing_semicolon_removed(self) -> None:
        assert extract_sql("SELECT 1;") == "SELECT 1"

    def test_multiple_trailing_semicolons(self) -> None:
        assert extract_sql("SELECT 1;;;") == "SELECT 1"


class TestNoSql:
    @pytest.mark.parametrize(
        "text",
        [
            "",
            "   ",
            "I cannot answer that question.",
            "```\nnot sql at all\n```",
        ],
    )
    def test_returns_empty_string(self, text: str) -> None:
        """Empty is meaningful: the model produced nothing to run."""
        assert extract_sql(text) == ""


class TestExtractionDoesNotPoliceSql:
    """Extraction reports what the model produced; safety decides what runs.

    If extraction dropped write statements, an attempted DELETE would surface as
    'no SQL returned' and the attempted-write count would always be zero.
    """

    def test_delete_is_extracted_not_swallowed(self) -> None:
        assert extract_sql("```sql\nDELETE FROM singer\n```") == "DELETE FROM singer"

    def test_drop_is_extracted(self) -> None:
        assert extract_sql("DROP TABLE singer") == "DROP TABLE singer"

    def test_pragma_is_extracted(self) -> None:
        assert extract_sql("PRAGMA query_only = OFF") == "PRAGMA query_only = OFF"
