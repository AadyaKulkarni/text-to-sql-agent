"""Subset selection must be deterministic and representative."""

from __future__ import annotations

from pathlib import Path

import pytest

from t2sql import synthetic
from t2sql.datasets import load_dataset
from t2sql.subset import (
    apply_manifest,
    build_manifest,
    select_subset,
)
from t2sql.types import Question


@pytest.fixture
def questions(tmp_path: Path) -> list[Question]:
    root = synthetic.build(tmp_path / "bench")
    return load_dataset(root, benchmark="bird")


def make_questions(n: int, difficulties: list[str] | None = None) -> list[Question]:
    diffs = difficulties or ["simple", "moderate", "challenging"]
    return [
        Question(
            question_id=f"q-{i:04d}",
            db_id="db",
            question=f"question {i}",
            gold_sql=f"SELECT {i}",
            db_path=Path("/nonexistent.sqlite"),
            difficulty=diffs[i % len(diffs)],
        )
        for i in range(n)
    ]


class TestDeterminism:
    def test_same_seed_gives_same_subset(self) -> None:
        pool = make_questions(1000)
        a = select_subset(pool, size=200, seed=42)
        b = select_subset(pool, size=200, seed=42)
        assert [q.question_id for q in a] == [q.question_id for q in b]

    def test_different_seed_gives_different_subset(self) -> None:
        pool = make_questions(1000)
        a = select_subset(pool, size=200, seed=1)
        b = select_subset(pool, size=200, seed=2)
        assert [q.question_id for q in a] != [q.question_id for q in b]

    def test_independent_of_input_order(self) -> None:
        """Shuffling the loader's output must not change the subset."""
        pool = make_questions(500)
        shuffled = list(reversed(pool))
        a = select_subset(pool, size=100, seed=7)
        b = select_subset(shuffled, size=100, seed=7)
        assert [q.question_id for q in a] == [q.question_id for q in b]

    def test_exact_size(self) -> None:
        pool = make_questions(1000)
        assert len(select_subset(pool, size=200, seed=3)) == 200

    def test_size_larger_than_pool_returns_everything(self) -> None:
        pool = make_questions(10)
        assert len(select_subset(pool, size=200, seed=3)) == 10


class TestStratification:
    def test_difficulty_mix_is_preserved(self) -> None:
        # 600 simple, 300 moderate, 100 challenging
        pool = (
            make_questions(600, ["simple"])
            + [
                Question(
                    question_id=f"m-{i:04d}",
                    db_id="db",
                    question="q",
                    gold_sql="SELECT 1",
                    db_path=Path("/x.sqlite"),
                    difficulty="moderate",
                )
                for i in range(300)
            ]
            + [
                Question(
                    question_id=f"c-{i:04d}",
                    db_id="db",
                    question="q",
                    gold_sql="SELECT 1",
                    db_path=Path("/x.sqlite"),
                    difficulty="challenging",
                )
                for i in range(100)
            ]
        )
        subset = select_subset(pool, size=200, seed=11)
        counts = {d: 0 for d in ("simple", "moderate", "challenging")}
        for q in subset:
            counts[q.difficulty or "unlabelled"] += 1
        assert len(subset) == 200
        assert counts["simple"] == 120
        assert counts["moderate"] == 60
        assert counts["challenging"] == 20

    def test_unlabelled_dataset_falls_back_to_uniform(self) -> None:
        """Spider has no difficulty labels; selection must still work."""
        pool = [
            Question(
                question_id=f"s-{i:04d}",
                db_id="db",
                question="q",
                gold_sql="SELECT 1",
                db_path=Path("/x.sqlite"),
            )
            for i in range(500)
        ]
        subset = select_subset(pool, size=50, seed=5)
        assert len(subset) == 50


class TestManifest:
    def test_round_trip(self, questions: list[Question]) -> None:
        subset = select_subset(questions, size=5, seed=9)
        manifest = build_manifest(questions, subset, benchmark="bird", seed=9)
        restored = apply_manifest(questions, manifest)
        assert [q.question_id for q in restored] == [q.question_id for q in subset]

    def test_manifest_records_provenance(self, questions: list[Question]) -> None:
        subset = select_subset(questions, size=5, seed=9)
        manifest = build_manifest(questions, subset, benchmark="bird", seed=9)
        assert manifest["seed"] == 9
        assert manifest["subset_size"] == 5
        assert manifest["full_split_size"] == len(questions)
        assert len(manifest["full_split_fingerprint"]) == 16

    def test_changed_dataset_is_detected(self, questions: list[Question]) -> None:
        """If a gold query changes, the fingerprint must change with it."""
        subset = select_subset(questions, size=5, seed=9)
        before = build_manifest(questions, subset, benchmark="bird", seed=9)

        altered = list(questions)
        altered[0] = Question(
            question_id=altered[0].question_id,
            db_id=altered[0].db_id,
            question=altered[0].question,
            gold_sql="SELECT 999",
            db_path=altered[0].db_path,
        )
        after = build_manifest(altered, subset, benchmark="bird", seed=9)
        assert before["full_split_fingerprint"] != after["full_split_fingerprint"]

    def test_missing_question_raises(self, questions: list[Question]) -> None:
        subset = select_subset(questions, size=5, seed=9)
        manifest = build_manifest(questions, subset, benchmark="bird", seed=9)
        with pytest.raises(KeyError, match="not in the loaded"):
            apply_manifest(questions[:1], manifest)
