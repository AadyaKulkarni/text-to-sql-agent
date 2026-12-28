"""Loader behaviour, especially its failure messages.

A loader that silently finds the wrong file is how a project ends up reporting
a number for a split it did not evaluate. These tests pin the failure modes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from t2sql import synthetic
from t2sql.datasets import DatasetError, load_dataset


class TestHappyPath:
    def test_loads_synthetic_bird_layout(self, tmp_path: Path) -> None:
        root = synthetic.build(tmp_path / "bench")
        questions = load_dataset(root, benchmark="bird")
        assert len(questions) == synthetic.question_count()
        assert all(q.db_path.is_file() for q in questions)

    def test_question_ids_are_namespaced(self, tmp_path: Path) -> None:
        root = synthetic.build(tmp_path / "bench")
        questions = load_dataset(root, benchmark="bird")
        assert questions[0].question_id.startswith("bird-")

    def test_evidence_and_difficulty_are_carried(self, tmp_path: Path) -> None:
        root = synthetic.build(tmp_path / "bench")
        questions = load_dataset(root, benchmark="bird")
        assert any(q.evidence for q in questions)
        assert {q.difficulty for q in questions} >= {"simple", "moderate"}

    def test_empty_evidence_becomes_none(self, tmp_path: Path) -> None:
        root = synthetic.build(tmp_path / "bench")
        questions = load_dataset(root, benchmark="bird")
        blank = [q for q in questions if not q.evidence]
        assert blank and all(q.evidence is None for q in blank)

    def test_spider_layout(self, tmp_path: Path) -> None:
        """Spider uses dev.json + database/, and names gold SQL 'query'."""
        root = tmp_path / "spider"
        (root / "database" / "music").mkdir(parents=True)
        synthetic.build(tmp_path / "src")
        # Reuse one synthetic sqlite file under the Spider layout.
        src_db = tmp_path / "src" / "dev_databases" / "music" / "music.sqlite"
        (root / "database" / "music" / "music.sqlite").write_bytes(src_db.read_bytes())
        (root / "dev.json").write_text(
            json.dumps(
                [
                    {
                        "db_id": "music",
                        "question": "How many singers?",
                        "query": "SELECT COUNT(*) FROM singer",
                    }
                ]
            ),
            encoding="utf-8",
        )
        questions = load_dataset(root, benchmark="spider")
        assert len(questions) == 1
        assert questions[0].question_id == "spider-0"
        assert questions[0].evidence is None


class TestFailureMessages:
    def test_unknown_benchmark(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetError, match="unknown benchmark"):
            load_dataset(tmp_path, benchmark="imaginary")

    def test_missing_question_file_lists_what_it_looked_for(self, tmp_path: Path) -> None:
        (tmp_path / "something_else.txt").write_text("x")
        with pytest.raises(DatasetError, match=r"mini_dev_sqlite\.json"):
            load_dataset(tmp_path, benchmark="bird")

    def test_missing_database_dir_is_reported(self, tmp_path: Path) -> None:
        (tmp_path / "mini_dev_sqlite.json").write_text(
            json.dumps([{"db_id": "x", "question": "q", "SQL": "SELECT 1"}])
        )
        with pytest.raises(DatasetError, match="database directory"):
            load_dataset(tmp_path, benchmark="bird")

    def test_malformed_json(self, tmp_path: Path) -> None:
        (tmp_path / "mini_dev_sqlite.json").write_text("{not json")
        (tmp_path / "dev_databases").mkdir()
        with pytest.raises(DatasetError, match="not valid JSON"):
            load_dataset(tmp_path, benchmark="bird")

    def test_json_object_instead_of_list(self, tmp_path: Path) -> None:
        (tmp_path / "mini_dev_sqlite.json").write_text(json.dumps({"a": 1}))
        (tmp_path / "dev_databases").mkdir()
        with pytest.raises(DatasetError, match="JSON list"):
            load_dataset(tmp_path, benchmark="bird")

    def test_record_missing_required_field(self, tmp_path: Path) -> None:
        (tmp_path / "mini_dev_sqlite.json").write_text(
            json.dumps([{"db_id": "x", "question": "q"}])  # no SQL
        )
        (tmp_path / "dev_databases").mkdir()
        with pytest.raises(DatasetError, match="missing one of"):
            load_dataset(tmp_path, benchmark="bird")

    def test_missing_sqlite_file_names_the_db(self, tmp_path: Path) -> None:
        (tmp_path / "mini_dev_sqlite.json").write_text(
            json.dumps([{"db_id": "ghost", "question": "q", "SQL": "SELECT 1"}])
        )
        (tmp_path / "dev_databases").mkdir()
        with pytest.raises(DatasetError, match="ghost"):
            load_dataset(tmp_path, benchmark="bird")

    def test_empty_question_list(self, tmp_path: Path) -> None:
        (tmp_path / "mini_dev_sqlite.json").write_text("[]")
        (tmp_path / "dev_databases").mkdir()
        with pytest.raises(DatasetError, match="no questions"):
            load_dataset(tmp_path, benchmark="bird")
