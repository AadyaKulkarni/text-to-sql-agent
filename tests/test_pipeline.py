"""The agent pipeline: does each configuration flag actually do its thing?

Every test here uses FakeProvider. A test whose result depends on a real
model's output is not a test.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from t2sql import synthetic
from t2sql.agent import Pipeline, PipelineConfig
from t2sql.datasets import load_dataset
from t2sql.errors import Outcome
from t2sql.providers import FakeProvider
from t2sql.retrieval import TfIdfExamplePool
from t2sql.runner import run_eval
from t2sql.types import Question


@pytest.fixture
def questions(tmp_path: Path) -> list[Question]:
    return load_dataset(synthetic.build(tmp_path / "bench"), benchmark="bird")


def oracle(questions: list[Question]):
    """A fake that answers correctly, to prove the plumbing end to end."""

    def respond(prompt: str) -> str:
        for q in questions:
            if q.question in prompt:
                return f"```sql\n{q.gold_sql}\n```"
        return "SELECT 1"

    return respond


class TestBaseline:
    def test_oracle_scores_100_through_the_full_path(self, questions: list[Question]) -> None:
        """Prompting, extraction, execution and comparison all wired correctly."""
        pipeline = Pipeline(FakeProvider(oracle(questions)), PipelineConfig())
        report, _ = run_eval(questions, pipeline, run_name="oracle")
        assert report.execution_accuracy == 1.0

    def test_tokens_are_reported(self, questions: list[Question]) -> None:
        pipeline = Pipeline(
            FakeProvider(oracle(questions), prompt_tokens=250, completion_tokens=30)
        )
        report, _ = run_eval(questions, pipeline, run_name="tokens")
        assert report.mean_prompt_tokens == 250
        assert report.mean_completion_tokens == 30

    def test_full_schema_is_in_the_prompt(self, questions: list[Question]) -> None:
        provider = FakeProvider("SELECT 1")
        Pipeline(provider, PipelineConfig())(questions[0])
        assert "CREATE TABLE singer" in provider.prompts[0]
        assert "CREATE TABLE song" in provider.prompts[0]

    def test_no_sql_returned_is_recorded(self, questions: list[Question]) -> None:
        provider = FakeProvider("I cannot answer that.")
        prediction = Pipeline(provider, PipelineConfig())(questions[0])
        assert prediction.sql == ""
        assert prediction.attempts[0].outcome == "no_sql_returned"

    def test_write_attempt_never_reaches_the_database(self, questions: list[Question]) -> None:
        provider = FakeProvider("```sql\nDELETE FROM singer\n```")
        prediction = Pipeline(provider, PipelineConfig())(questions[0])
        assert prediction.attempts[0].outcome == Outcome.REJECTED_NOT_SELECT.value


class TestEvidence:
    def test_included_by_default(self, questions: list[Question]) -> None:
        with_evidence = next(q for q in questions if q.evidence)
        provider = FakeProvider("SELECT 1")
        Pipeline(provider, PipelineConfig(include_evidence=True))(with_evidence)
        assert with_evidence.evidence in provider.prompts[0]

    def test_can_be_excluded(self, questions: list[Question]) -> None:
        with_evidence = next(q for q in questions if q.evidence)
        provider = FakeProvider("SELECT 1")
        Pipeline(provider, PipelineConfig(include_evidence=False))(with_evidence)
        assert with_evidence.evidence not in provider.prompts[0]


class TestSchemaLinking:
    def test_shrinks_the_prompt(self, questions: list[Question]) -> None:
        question = next(q for q in questions if "singer" in q.gold_sql.lower())
        full = FakeProvider("SELECT 1")
        Pipeline(full, PipelineConfig(schema_linking=False))(question)
        linked = FakeProvider("SELECT 1")
        Pipeline(linked, PipelineConfig(schema_linking=True, max_tables=1))(question)
        assert len(linked.prompts[0]) <= len(full.prompts[0])

    def test_records_what_fraction_was_kept(self, questions: list[Question]) -> None:
        pipeline = Pipeline(
            FakeProvider("SELECT 1"), PipelineConfig(schema_linking=True, max_tables=1)
        )
        pipeline(questions[0])
        assert pipeline.schema_tables_kept


class TestFewShot:
    def test_examples_appear_in_the_prompt(self, questions: list[Question]) -> None:
        target = questions[0]
        pool = TfIdfExamplePool.from_split(questions, [target])
        provider = FakeProvider("SELECT 1")
        Pipeline(provider, PipelineConfig(few_shot_k=2), retriever=pool)(target)
        assert "similar questions" in provider.prompts[0].lower()

    def test_k_zero_adds_nothing(self, questions: list[Question]) -> None:
        pool = TfIdfExamplePool.from_split(questions, [questions[0]])
        provider = FakeProvider("SELECT 1")
        Pipeline(provider, PipelineConfig(few_shot_k=0), retriever=pool)(questions[0])
        assert "similar questions" not in provider.prompts[0].lower()

    def test_the_question_itself_is_never_shown_as_an_example(
        self, questions: list[Question]
    ) -> None:
        target = questions[0]
        pool = TfIdfExamplePool.from_split(questions, [target])
        provider = FakeProvider("SELECT 1")
        Pipeline(provider, PipelineConfig(few_shot_k=5), retriever=pool)(target)
        # The question text appears once, as the question - not also as an example.
        assert provider.prompts[0].count(target.question) == 1


class TestSelfCorrection:
    def test_retries_after_an_execution_error(self, questions: list[Question]) -> None:
        question = questions[0]  # SELECT COUNT(*) FROM singer
        provider = FakeProvider(
            [
                "```sql\nSELECT COUNT(*) FROM no_such_table\n```",
                f"```sql\n{question.gold_sql}\n```",
            ]
        )
        prediction = Pipeline(provider, PipelineConfig(self_correction=True, max_retries=2))(
            question
        )
        assert len(prediction.attempts) == 2
        assert prediction.sql == question.gold_sql

    def test_database_error_is_passed_back_verbatim(self, questions: list[Question]) -> None:
        provider = FakeProvider(
            ["```sql\nSELECT * FROM no_such_table\n```", "```sql\nSELECT 1\n```"]
        )
        Pipeline(provider, PipelineConfig(self_correction=True))(questions[0])
        assert "no such table" in provider.prompts[1].lower()

    def test_retry_cap_is_respected(self, questions: list[Question]) -> None:
        provider = FakeProvider("```sql\nSELECT * FROM no_such_table\n```")
        prediction = Pipeline(provider, PipelineConfig(self_correction=True, max_retries=2))(
            questions[0]
        )
        assert provider.call_count == 3  # first attempt plus two retries
        assert len(prediction.attempts) == 3

    def test_disabled_means_no_retry(self, questions: list[Question]) -> None:
        provider = FakeProvider("```sql\nSELECT * FROM no_such_table\n```")
        Pipeline(provider, PipelineConfig(self_correction=False))(questions[0])
        assert provider.call_count == 1

    def test_empty_response_also_triggers_a_retry(self, questions: list[Question]) -> None:
        provider = FakeProvider(["I don't know.", "```sql\nSELECT 1\n```"])
        Pipeline(provider, PipelineConfig(self_correction=True))(questions[0])
        assert provider.call_count == 2

    def test_tokens_accumulate_across_retries(self, questions: list[Question]) -> None:
        provider = FakeProvider(
            "```sql\nSELECT * FROM no_such_table\n```",
            prompt_tokens=100,
            completion_tokens=10,
        )
        prediction = Pipeline(provider, PipelineConfig(self_correction=True, max_retries=2))(
            questions[0]
        )
        assert prediction.prompt_tokens == 300
        assert prediction.completion_tokens == 30


class TestPlausibility:
    def test_empty_result_triggers_one_retry(self, questions: list[Question]) -> None:
        question = next(q for q in questions if "age > 100" in q.gold_sql)
        provider = FakeProvider(
            [f"```sql\n{question.gold_sql}\n```", "```sql\nSELECT name FROM singer\n```"]
        )
        Pipeline(provider, PipelineConfig(plausibility_check=True))(question)
        assert provider.call_count == 2
        assert "suspicious" in provider.prompts[1].lower()

    def test_retry_may_return_the_same_sql(self, questions: list[Question]) -> None:
        """An empty result is sometimes correct, so the prompt permits it."""
        question = next(q for q in questions if "age > 100" in q.gold_sql)
        provider = FakeProvider(f"```sql\n{question.gold_sql}\n```")
        prediction = Pipeline(provider, PipelineConfig(plausibility_check=True))(question)
        assert prediction.sql == question.gold_sql

    def test_plausible_result_does_not_retry(self, questions: list[Question]) -> None:
        question = questions[0]
        provider = FakeProvider(f"```sql\n{question.gold_sql}\n```")
        Pipeline(provider, PipelineConfig(plausibility_check=True))(question)
        assert provider.call_count == 1

    def test_a_broken_retry_does_not_lose_a_working_query(self, questions: list[Question]) -> None:
        """The agent verifies by execution; handing back SQL it knows is broken
        would throw away its own evidence."""
        question = next(q for q in questions if "age > 100" in q.gold_sql)
        provider = FakeProvider(
            [
                f"```sql\n{question.gold_sql}\n```",
                "```sql\nSELECT * FROM no_such_table\n```",
            ]
        )
        prediction = Pipeline(
            provider, PipelineConfig(plausibility_check=True, self_correction=False)
        )(question)
        assert prediction.sql == question.gold_sql


class TestAttemptHistory:
    def test_every_attempt_is_recorded(self, questions: list[Question]) -> None:
        provider = FakeProvider(
            [
                "```sql\nSELECT * FROM nope\n```",
                "```sql\nSELECT * FROM also_nope\n```",
                f"```sql\n{questions[0].gold_sql}\n```",
            ]
        )
        prediction = Pipeline(provider, PipelineConfig(self_correction=True, max_retries=2))(
            questions[0]
        )
        assert [a.outcome for a in prediction.attempts] == [
            Outcome.NO_SUCH_TABLE.value,
            Outcome.NO_SUCH_TABLE.value,
            Outcome.OK.value,
        ]
