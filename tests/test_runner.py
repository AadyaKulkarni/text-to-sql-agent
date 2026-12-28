"""Runner metrics, failure accounting and run persistence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from t2sql import predictors, synthetic
from t2sql.datasets import load_dataset
from t2sql.errors import Outcome
from t2sql.runner import _percentile, run_eval
from t2sql.types import Prediction, Question


@pytest.fixture
def questions(tmp_path: Path) -> list[Question]:
    root = synthetic.build(tmp_path / "bench")
    return load_dataset(root, benchmark="bird")


class TestGoldEcho:
    """The property the whole project rests on."""

    def test_gold_sql_scores_100_percent(self, questions: list[Question]) -> None:
        report, _ = run_eval(questions, predictors.gold_echo, run_name="gold")
        assert report.execution_accuracy == 1.0, (
            "gold SQL must score 100%; anything less is a harness bug"
        )

    def test_no_harness_faults_on_gold(self, questions: list[Question]) -> None:
        report, _ = run_eval(questions, predictors.gold_echo, run_name="gold")
        assert report.harness_fault_count == 0

    def test_gold_reports_zero_tokens_not_an_estimate(self, questions: list[Question]) -> None:
        report, _ = run_eval(questions, predictors.gold_echo, run_name="gold")
        assert report.mean_total_tokens == 0.0


class TestFailureAccounting:
    def test_broken_sql_scores_zero(self, questions: list[Question]) -> None:
        report, _ = run_eval(questions, predictors.broken, run_name="broken")
        assert report.execution_accuracy == 0.0
        assert report.outcome_counts[Outcome.NO_SUCH_TABLE.value] == len(questions)

    def test_write_attempt_is_refused_not_executed(self, questions: list[Question]) -> None:
        report, _ = run_eval(questions, predictors.always("DELETE FROM singer"), run_name="write")
        assert report.outcome_counts[Outcome.REJECTED_NOT_SELECT.value] == len(questions)

    def test_predictor_crash_is_recorded_not_raised(self, questions: list[Question]) -> None:
        report, results = run_eval(questions, predictors.crashing, run_name="crash")
        assert report.outcome_counts[Outcome.PROVIDER_ERROR.value] == len(questions)
        assert report.harness_fault_count == len(questions)
        assert "simulated provider failure" in (results[0].error or "")

    def test_harness_faults_are_flagged_in_the_summary(self, questions: list[Question]) -> None:
        report, _ = run_eval(questions, predictors.crashing, run_name="crash")
        assert "WARNING" in report.format_table()

    def test_gold_failure_is_attributed_to_harness(self, tmp_path: Path) -> None:
        """A question whose own gold SQL is broken must report GOLD_FAILED."""
        root = synthetic.build(tmp_path / "bench")
        loaded = load_dataset(root, benchmark="bird")
        bad = Question(
            question_id="bad-1",
            db_id=loaded[0].db_id,
            question="broken gold",
            gold_sql="SELECT * FROM no_such_table_at_all",
            db_path=loaded[0].db_path,
        )
        report, results = run_eval([bad], predictors.gold_echo, run_name="badgold")
        assert results[0].outcome is Outcome.GOLD_FAILED
        assert report.harness_fault_count == 1


class TestMetrics:
    def test_token_means(self, questions: list[Question]) -> None:
        def fixed(_q: Question) -> Prediction:
            return Prediction(sql="SELECT 1", prompt_tokens=100, completion_tokens=20)

        report, _ = run_eval(questions, fixed, run_name="tokens")
        assert report.mean_prompt_tokens == 100.0
        assert report.mean_completion_tokens == 20.0
        assert report.mean_total_tokens == 120.0

    def test_string_return_is_accepted(self, questions: list[Question]) -> None:
        report, _ = run_eval(questions, lambda q: q.gold_sql, run_name="stringy")
        assert report.execution_accuracy == 1.0

    def test_empty_question_set(self) -> None:
        report, results = run_eval([], predictors.gold_echo, run_name="empty")
        assert report.n_questions == 0
        assert report.execution_accuracy == 0.0
        assert results == []

    @pytest.mark.parametrize(
        ("values", "pct", "expected"),
        [
            ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 50, 5),
            ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95, 10),
            ([5], 50, 5),
            ([5], 95, 5),
            ([], 50, 0.0),
        ],
    )
    def test_percentile(self, values: list[float], pct: float, expected: float) -> None:
        assert _percentile(values, pct) == expected


class TestPersistence:
    def test_run_is_written_to_disk(self, questions: list[Question], tmp_path: Path) -> None:
        out = tmp_path / "run"
        run_eval(questions, predictors.gold_echo, run_name="persisted", output_dir=out)
        assert (out / "report.json").is_file()
        assert (out / "results.jsonl").is_file()
        assert (out / "summary.txt").is_file()

        saved = json.loads((out / "report.json").read_text())
        assert saved["execution_accuracy"] == 1.0
        assert saved["run_name"] == "persisted"

        lines = (out / "results.jsonl").read_text().strip().splitlines()
        assert len(lines) == len(questions)
        first = json.loads(lines[0])
        assert first["correct"] is True

    def test_comparison_rules_are_recorded_with_the_run(
        self, questions: list[Question], tmp_path: Path
    ) -> None:
        """The rules that produced a number must travel with that number."""
        out = tmp_path / "run"
        run_eval(questions, predictors.gold_echo, run_name="r", output_dir=out)
        saved = json.loads((out / "report.json").read_text())
        rules = saved["config"]["comparison"]
        assert rules["duplicate_rows"].startswith("significant")
        assert rules["float_rel_tol"] == 1e-9
