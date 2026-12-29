"""End-to-end: the full ablation sequence through the real code paths.

Uses FakeProvider, so it proves the wiring rather than any model's ability.
Everything is written to a temporary directory: a fake-provider run must never
land in runs/ where the report generator would treat it as a measurement.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from t2sql import synthetic
from t2sql.agent import Pipeline
from t2sql.agent.config import ABLATION_SEQUENCE, few_shot_sweep
from t2sql.datasets import load_dataset
from t2sql.providers import CachingProvider, FakeProvider
from t2sql.report import load_runs, render_ablation_table
from t2sql.retrieval import TfIdfExamplePool
from t2sql.runner import run_eval
from t2sql.subset import build_manifest, select_subset
from t2sql.types import Question


@pytest.fixture
def questions(tmp_path: Path) -> list[Question]:
    return load_dataset(synthetic.build(tmp_path / "bench"), benchmark="bird")


def oracle(questions: list[Question]):
    def respond(prompt: str) -> str:
        for q in questions:
            if q.question in prompt:
                return f"```sql\n{q.gold_sql}\n```"
        return "SELECT 1"

    return respond


class TestFullAblationSequence:
    def test_every_configuration_runs(self, questions: list[Question], tmp_path: Path) -> None:
        """All five configurations complete and write their artifacts."""
        runs_dir = tmp_path / "runs"
        for config in ABLATION_SEQUENCE:
            retriever = (
                TfIdfExamplePool.from_split(questions, questions[:1])
                if config.few_shot_k > 0
                else None
            )
            pipeline = Pipeline(FakeProvider(oracle(questions)), config, retriever)
            report, _ = run_eval(
                questions,
                pipeline,
                run_name=config.name,
                output_dir=runs_dir / config.name,
                extra_config={"predictor": config.name, "scope": "synthetic", "model": "fake"},
            )
            assert report.n_questions == len(questions)
            assert (runs_dir / config.name / "report.json").is_file()
            assert (runs_dir / config.name / "results.jsonl").is_file()

    def test_report_renders_from_those_runs(
        self, questions: list[Question], tmp_path: Path
    ) -> None:
        runs_dir = tmp_path / "runs"
        for config in ABLATION_SEQUENCE[:2]:
            pipeline = Pipeline(FakeProvider(oracle(questions)), config)
            run_eval(
                questions,
                pipeline,
                run_name=config.name,
                output_dir=runs_dir / config.name,
                extra_config={"predictor": config.name, "scope": "synthetic", "model": "fake"},
            )
        table = render_ablation_table(load_runs(runs_dir))
        assert "`baseline`" in table
        assert "`schema-linking`" in table

    def test_k_sweep_configurations_differ_only_in_k(self) -> None:
        sweep = few_shot_sweep((1, 3, 5))
        assert [c.few_shot_k for c in sweep] == [1, 3, 5]
        for config in sweep:
            assert config.schema_linking is True


class TestCacheAcrossRuns:
    def test_second_run_makes_no_model_calls(
        self, questions: list[Question], tmp_path: Path
    ) -> None:
        """What makes re-measuring free on a zero budget."""
        inner = FakeProvider(oracle(questions))
        cached = CachingProvider(inner, tmp_path / "llm.sqlite")
        pipeline = Pipeline(cached, ABLATION_SEQUENCE[0])

        run_eval(questions, pipeline, run_name="first")
        calls_after_first = inner.call_count
        run_eval(questions, pipeline, run_name="second")

        assert calls_after_first == len(questions)
        assert inner.call_count == calls_after_first, "second run should be fully cached"
        assert cached.hits == len(questions)

    def test_cached_run_reports_the_same_accuracy(
        self, questions: list[Question], tmp_path: Path
    ) -> None:
        cached = CachingProvider(FakeProvider(oracle(questions)), tmp_path / "llm.sqlite")
        pipeline = Pipeline(cached, ABLATION_SEQUENCE[0])
        first, _ = run_eval(questions, pipeline, run_name="first")
        second, _ = run_eval(questions, pipeline, run_name="second")
        assert first.execution_accuracy == second.execution_accuracy


class TestSubsetReproducibility:
    def test_same_manifest_selects_the_same_questions(self, questions: list[Question]) -> None:
        subset = select_subset(questions, size=5, seed=7)
        manifest = build_manifest(questions, subset, benchmark="bird", seed=7)
        again = select_subset(questions, size=5, seed=7)
        assert [q.question_id for q in again] == manifest["question_ids"]

    def test_ablations_share_the_identical_question_set(
        self, questions: list[Question], tmp_path: Path
    ) -> None:
        """Two ablations measured on different samples are not comparable."""
        subset = select_subset(questions, size=8, seed=3)
        ids_per_run: list[list[str]] = []
        for config in ABLATION_SEQUENCE[:3]:
            retriever = (
                TfIdfExamplePool.from_split(questions, subset) if config.few_shot_k > 0 else None
            )
            pipeline = Pipeline(FakeProvider(oracle(questions)), config, retriever)
            out = tmp_path / config.name
            run_eval(subset, pipeline, run_name=config.name, output_dir=out)
            rows = [
                json.loads(line)
                for line in (out / "results.jsonl").read_text().splitlines()
                if line.strip()
            ]
            ids_per_run.append([r["question_id"] for r in rows])
        assert all(ids == ids_per_run[0] for ids in ids_per_run)


class TestSafetyHoldsThroughTheWholePipeline:
    def test_persistent_write_attempts_never_change_the_database(
        self, questions: list[Question]
    ) -> None:
        """A model that only ever emits writes, with retries enabled."""
        import sqlite3

        db_path = questions[0].db_path
        before = sqlite3.connect(db_path).execute("SELECT COUNT(*) FROM singer").fetchone()

        provider = FakeProvider("```sql\nDELETE FROM singer\n```")
        config = ABLATION_SEQUENCE[3]  # self-correction enabled
        report, results = run_eval(questions, Pipeline(provider, config), run_name="hostile")

        after = sqlite3.connect(db_path).execute("SELECT COUNT(*) FROM singer").fetchone()
        assert before == after
        assert report.execution_accuracy == 0.0
        assert all(a["outcome"] == "rejected_not_select" for r in results for a in r.attempts)
