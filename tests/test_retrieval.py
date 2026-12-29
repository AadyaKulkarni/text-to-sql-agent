"""Few-shot retrieval, and the leakage guard."""

from __future__ import annotations

from pathlib import Path

import pytest

from t2sql.retrieval import LeakageError, NullRetriever, TfIdfExamplePool
from t2sql.types import Question


def q(index: int, text: str, sql: str = "SELECT 1") -> Question:
    return Question(f"q-{index:03d}", "db", text, sql, Path("/x.sqlite"))


POOL = [
    q(1, "How many singers are from India?", "SELECT COUNT(*) FROM singer WHERE country='India'"),
    q(2, "What is the average age of singers?", "SELECT AVG(age) FROM singer"),
    q(3, "List all stadium locations", "SELECT location FROM stadium"),
    q(4, "How many concerts were held in 2020?", "SELECT COUNT(*) FROM concert WHERE year=2020"),
]


class TestLeakage:
    """Retrieving the question under evaluation would let the model copy the
    gold SQL, producing a meaningless number."""

    def test_evaluation_questions_are_excluded(self) -> None:
        pool = TfIdfExamplePool.from_split(POOL, [POOL[1]])
        assert pool.size == 3
        assert pool.excluded_count == 1

    def test_excluded_question_is_never_retrieved(self) -> None:
        pool = TfIdfExamplePool.from_split(POOL, [POOL[1]])
        retrieved = pool.retrieve("What is the average age of singers?", k=4)
        assert all(text != "What is the average age of singers?" for text, _ in retrieved)

    def test_total_overlap_raises(self) -> None:
        with pytest.raises(LeakageError):
            TfIdfExamplePool.from_split(POOL, POOL)


class TestRetrieval:
    def test_finds_the_most_similar(self) -> None:
        pool = TfIdfExamplePool(POOL)
        top = pool.retrieve("How many singers come from France?", k=1)
        assert top[0][0] == "How many singers are from India?"

    def test_returns_sql_with_the_question(self) -> None:
        pool = TfIdfExamplePool(POOL)
        _, sql = pool.retrieve("How many singers come from France?", k=1)[0]
        assert "COUNT(*)" in sql

    def test_respects_k(self) -> None:
        pool = TfIdfExamplePool(POOL)
        assert len(pool.retrieve("singers", k=2)) <= 2

    def test_k_zero_returns_nothing(self) -> None:
        assert TfIdfExamplePool(POOL).retrieve("singers", k=0) == []

    def test_no_shared_vocabulary_returns_nothing(self) -> None:
        """The honest limitation of lexical retrieval."""
        assert TfIdfExamplePool(POOL).retrieve("zzzz qqqq", k=3) == []

    def test_empty_pool(self) -> None:
        assert TfIdfExamplePool([]).retrieve("anything", k=3) == []

    def test_deterministic(self) -> None:
        pool = TfIdfExamplePool(POOL)
        assert pool.retrieve("singers", k=3) == pool.retrieve("singers", k=3)

    def test_rare_terms_outrank_common_ones(self) -> None:
        """That is what the IDF weighting is for."""
        pool = TfIdfExamplePool(POOL)
        top = pool.retrieve("stadium locations", k=1)
        assert top[0][0] == "List all stadium locations"


class TestNullRetriever:
    def test_retrieves_nothing(self) -> None:
        assert NullRetriever().retrieve("anything", 5) == []
        assert NullRetriever().size == 0
