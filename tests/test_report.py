"""Report generation, and the mechanism that stops hand-written numbers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from t2sql.report import (
    ABLATION_BEGIN,
    ABLATION_END,
    FAILURE_BEGIN,
    FAILURE_END,
    load_runs,
    render_ablation_table,
    render_failure_breakdown,
    render_readme,
)


def write_run(
    runs_dir: Path,
    name: str,
    *,
    accuracy: float,
    predictor: str,
    n: int = 200,
    tokens: float = 1000.0,
    harness_faults: int = 0,
    results: list[dict] | None = None,
) -> Path:
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True)
    (run_dir / "report.json").write_text(
        json.dumps(
            {
                "run_name": name,
                "n_questions": n,
                "n_correct": round(accuracy * n),
                "execution_accuracy": accuracy,
                "mean_total_tokens": tokens,
                "latency_p50_seconds": 1.5,
                "latency_p95_seconds": 4.0,
                "harness_fault_count": harness_faults,
                "outcome_counts": {"ok": round(accuracy * n)},
                "config": {
                    "predictor": predictor,
                    "scope": "subset bird_200.json (seed 1, n=200)",
                    "model": "qwen2.5-coder:7b",
                },
            }
        ),
        encoding="utf-8",
    )
    if results is not None:
        (run_dir / "results.jsonl").write_text(
            "\n".join(json.dumps(r) for r in results), encoding="utf-8"
        )
    return run_dir


class TestLoading:
    def test_empty_directory(self, tmp_path: Path) -> None:
        assert load_runs(tmp_path) == []

    def test_missing_directory(self, tmp_path: Path) -> None:
        assert load_runs(tmp_path / "nope") == []

    def test_reads_runs(self, tmp_path: Path) -> None:
        write_run(tmp_path, "bird-baseline", accuracy=0.3, predictor="baseline")
        runs = load_runs(tmp_path)
        assert len(runs) == 1
        assert runs[0].accuracy == 0.3

    def test_malformed_report_is_skipped(self, tmp_path: Path) -> None:
        (tmp_path / "broken").mkdir()
        (tmp_path / "broken" / "report.json").write_text("{not json", encoding="utf-8")
        write_run(tmp_path, "good", accuracy=0.5, predictor="baseline")
        assert len(load_runs(tmp_path)) == 1


class TestAblationTable:
    def test_no_runs_says_not_measured(self, tmp_path: Path) -> None:
        """Honest emptiness, not a plausible placeholder."""
        table = render_ablation_table(load_runs(tmp_path))
        assert "not yet measured" in table
        assert "%" not in table.replace("not yet measured", "")

    def test_rows_follow_build_order_not_score(self, tmp_path: Path) -> None:
        write_run(tmp_path, "c", accuracy=0.9, predictor="self-correction")
        write_run(tmp_path, "a", accuracy=0.3, predictor="baseline")
        write_run(tmp_path, "b", accuracy=0.5, predictor="schema-linking")
        table = render_ablation_table(load_runs(tmp_path))
        assert (
            table.index("baseline") < table.index("schema-linking") < table.index("self-correction")
        )

    def test_delta_against_baseline(self, tmp_path: Path) -> None:
        write_run(tmp_path, "a", accuracy=0.30, predictor="baseline")
        write_run(tmp_path, "b", accuracy=0.42, predictor="schema-linking")
        table = render_ablation_table(load_runs(tmp_path))
        assert "+12.0 pp" in table

    def test_regression_is_shown_not_hidden(self, tmp_path: Path) -> None:
        """An improvement that did not work is a finding."""
        write_run(tmp_path, "a", accuracy=0.40, predictor="baseline")
        write_run(tmp_path, "b", accuracy=0.35, predictor="plausibility")
        table = render_ablation_table(load_runs(tmp_path))
        assert "-5.0 pp" in table

    def test_gold_run_is_not_an_ablation_row(self, tmp_path: Path) -> None:
        write_run(tmp_path, "g", accuracy=1.0, predictor="gold")
        assert "not yet measured" in render_ablation_table(load_runs(tmp_path))

    def test_harness_faults_are_surfaced_as_a_warning(self, tmp_path: Path) -> None:
        write_run(tmp_path, "a", accuracy=0.3, predictor="baseline", harness_faults=4)
        table = render_ablation_table(load_runs(tmp_path))
        assert "Warning" in table and "4 harness fault" in table

    def test_scope_is_always_stated(self, tmp_path: Path) -> None:
        """Subset and full-split numbers must never be confusable."""
        write_run(tmp_path, "a", accuracy=0.3, predictor="baseline")
        assert "subset bird_200.json" in render_ablation_table(load_runs(tmp_path))


class TestFailureBreakdown:
    def test_no_runs(self, tmp_path: Path) -> None:
        assert "No run has produced failures" in render_failure_breakdown(load_runs(tmp_path))

    def test_groups_by_outcome(self, tmp_path: Path) -> None:
        results = [
            {
                "question_id": "q1",
                "correct": True,
                "outcome": "ok",
                "question": "a",
                "gold_sql": "SELECT 1",
                "predicted_sql": "SELECT 1",
            },
            {
                "question_id": "q2",
                "correct": False,
                "outcome": "no_such_column",
                "question": "b",
                "gold_sql": "SELECT a FROM t",
                "predicted_sql": "SELECT x FROM t",
                "error": "no such column: x",
            },
            {
                "question_id": "q3",
                "correct": False,
                "outcome": "no_such_column",
                "question": "c",
                "gold_sql": "SELECT b FROM t",
                "predicted_sql": "SELECT y FROM t",
                "error": "no such column: y",
            },
        ]
        write_run(tmp_path, "a", accuracy=0.33, predictor="baseline", n=3, results=results)
        section = render_failure_breakdown(load_runs(tmp_path))
        assert "`no_such_column` | 2" in section
        assert "2 of 3 questions wrong" in section

    def test_includes_real_examples(self, tmp_path: Path) -> None:
        results = [
            {
                "question_id": "q2",
                "correct": False,
                "outcome": "no_such_column",
                "question": "Which singers?",
                "gold_sql": "SELECT a FROM t",
                "predicted_sql": "SELECT x FROM t",
                "error": "no such column: x",
            },
        ]
        write_run(tmp_path, "a", accuracy=0.0, predictor="baseline", n=1, results=results)
        section = render_failure_breakdown(load_runs(tmp_path))
        assert "Which singers?" in section
        assert "SELECT x FROM t" in section

    def test_perfect_run_says_so(self, tmp_path: Path) -> None:
        results = [
            {
                "question_id": "q1",
                "correct": True,
                "outcome": "ok",
                "question": "a",
                "gold_sql": "SELECT 1",
                "predicted_sql": "SELECT 1",
            }
        ]
        write_run(tmp_path, "a", accuracy=1.0, predictor="baseline", n=1, results=results)
        assert "every question correctly" in render_failure_breakdown(load_runs(tmp_path))

    def test_missing_results_file(self, tmp_path: Path) -> None:
        write_run(tmp_path, "a", accuracy=0.3, predictor="baseline")
        assert "is missing" in render_failure_breakdown(load_runs(tmp_path))


class TestReadmeRendering:
    README = (
        f"# Project\n\nIntro.\n\n## Ablation\n\n{ABLATION_BEGIN}\nold content\n{ABLATION_END}\n\n"
        f"## Failures\n\n{FAILURE_BEGIN}\nold content\n{FAILURE_END}\n\nTail.\n"
    )

    def test_replaces_both_sections(self, tmp_path: Path) -> None:
        updated = render_readme(self.README, load_runs(tmp_path))
        assert "old content" not in updated
        assert "not yet measured" in updated
        assert updated.startswith("# Project")
        assert updated.endswith("Tail.\n")

    def test_is_idempotent(self, tmp_path: Path) -> None:
        """--check compares exact text, so rendering twice must be stable."""
        once = render_readme(self.README, load_runs(tmp_path))
        twice = render_readme(once, load_runs(tmp_path))
        assert once == twice

    def test_carries_a_do_not_edit_note(self, tmp_path: Path) -> None:
        assert "Do not edit by hand" in render_readme(self.README, load_runs(tmp_path))

    def test_missing_markers_raise(self) -> None:
        with pytest.raises(ValueError, match="markers"):
            render_readme("# no markers here", [])
