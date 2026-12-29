"""Schema-linking recall: the accuracy ceiling, measured without a model."""

from __future__ import annotations

from pathlib import Path

import pytest

from t2sql import synthetic
from t2sql.datasets import load_dataset
from t2sql.diagnostics import diagnose_schema_linking, tables_referenced
from t2sql.types import Question


@pytest.fixture
def questions(tmp_path: Path) -> list[Question]:
    return load_dataset(synthetic.build(tmp_path / "bench"), benchmark="bird")


class TestTablesReferenced:
    def test_single_table(self) -> None:
        assert tables_referenced("SELECT a FROM t") == {"t"}

    def test_join(self) -> None:
        sql = "SELECT s.name FROM singer AS s JOIN song ON song.singer_id = s.singer_id"
        assert tables_referenced(sql) == {"singer", "song"}

    def test_subquery(self) -> None:
        sql = "SELECT a FROM t WHERE b IN (SELECT b FROM u)"
        assert tables_referenced(sql) == {"t", "u"}

    def test_cte_name_is_not_a_table(self) -> None:
        """Counting the CTE alias would report a phantom miss on every schema."""
        sql = "WITH recent AS (SELECT * FROM song) SELECT * FROM recent"
        assert tables_referenced(sql) == {"song"}

    def test_lowercased(self) -> None:
        assert tables_referenced("SELECT a FROM Singer") == {"singer"}

    def test_unparseable_returns_empty(self) -> None:
        assert tables_referenced("SELEKT nonsense FRM") == set()

    def test_no_table_query(self) -> None:
        assert tables_referenced("SELECT 1") == set()


class TestDiagnostic:
    def test_generous_budget_has_a_perfect_ceiling(self, questions: list[Question]) -> None:
        diagnostic = diagnose_schema_linking(questions, max_tables=20)
        assert diagnostic.recall == 1.0
        assert diagnostic.misses == []

    def test_tight_budget_drops_required_tables(self, questions: list[Question]) -> None:
        """The whole point: an aggressive budget caps accuracy below 100%."""
        diagnostic = diagnose_schema_linking(questions, max_tables=1)
        assert diagnostic.recall < 1.0
        assert diagnostic.misses

    def test_misses_name_the_missing_table(self, questions: list[Question]) -> None:
        diagnostic = diagnose_schema_linking(questions, max_tables=1)
        miss = diagnostic.misses[0]
        assert miss.missing
        assert all(t not in miss.kept for t in miss.missing)

    def test_recall_is_the_accuracy_ceiling(self, questions: list[Question]) -> None:
        diagnostic = diagnose_schema_linking(questions, max_tables=1)
        payload = diagnostic.to_dict()
        assert payload["accuracy_ceiling"] == payload["recall"]

    def test_foreign_key_expansion_raises_the_ceiling(self, questions: list[Question]) -> None:
        """Join questions name one table and reach the other through a key."""
        without = diagnose_schema_linking(questions, max_tables=1, expand_foreign_keys=False)
        with_fk = diagnose_schema_linking(questions, max_tables=1, expand_foreign_keys=True)
        assert with_fk.recall >= without.recall

    def test_summary_mentions_the_ceiling(self, questions: list[Question]) -> None:
        summary = diagnose_schema_linking(questions, max_tables=1).format_summary()
        assert "ACCURACY CEILING" in summary

    def test_empty_question_set(self) -> None:
        diagnostic = diagnose_schema_linking([])
        assert diagnostic.recall == 1.0
        assert diagnostic.n_questions == 0

    def test_unparseable_gold_is_excluded_not_counted_as_a_miss(
        self, questions: list[Question]
    ) -> None:
        broken = Question(
            question_id="broken",
            db_id=questions[0].db_id,
            question="?",
            gold_sql="SELEKT nonsense FRM",
            db_path=questions[0].db_path,
        )
        diagnostic = diagnose_schema_linking([broken], max_tables=1)
        assert diagnostic.n_unparseable == 1
        assert diagnostic.misses == []
        assert diagnostic.recall == 1.0

    def test_table_absent_from_the_schema_is_not_a_linking_failure(
        self, questions: list[Question]
    ) -> None:
        """A gold query naming a table the database lacks is a dataset problem."""
        phantom = Question(
            question_id="phantom",
            db_id=questions[0].db_id,
            question="?",
            gold_sql="SELECT * FROM table_not_in_this_database",
            db_path=questions[0].db_path,
        )
        diagnostic = diagnose_schema_linking([phantom], max_tables=1)
        assert diagnostic.misses == []
