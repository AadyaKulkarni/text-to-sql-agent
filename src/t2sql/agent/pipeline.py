"""The agent: question in, SQL out, with execution verification.

One class covers the baseline and every ablation; `PipelineConfig` decides
which steps run. Written as an explicit loop rather than with an agent
framework, so each decision is visible and explainable.

## Execution verification

The agent runs its own candidate SQL before returning it, through the same
read-only, SELECT-only, timeout-bounded path the evaluator uses. That is what
the self-correction and plausibility steps act on, and it means the agent never
returns a query it has not tried.

If a retry produces SQL that fails while an earlier attempt ran cleanly, the
earlier one is returned. An agent that verifies by execution and then hands
back the candidate it knows is broken would be throwing away its own evidence.
"""

from __future__ import annotations

from pathlib import Path

from t2sql import prompts
from t2sql.agent.config import PipelineConfig
from t2sql.db import execute_select, get_schema_ddl, open_readonly
from t2sql.errors import Outcome
from t2sql.extraction import extract_sql
from t2sql.plausibility import check_result
from t2sql.providers.base import LLMProvider
from t2sql.retrieval import ExampleRetriever, NullRetriever
from t2sql.schema_linking import link_schema
from t2sql.types import Attempt, Prediction, Question

NO_SQL_ERROR = "your response contained no SQL statement"


class Pipeline:
    """A configured text-to-SQL agent. Call it with a Question."""

    def __init__(
        self,
        provider: LLMProvider,
        config: PipelineConfig | None = None,
        retriever: ExampleRetriever | None = None,
    ) -> None:
        self.provider = provider
        self.config = config or PipelineConfig()
        self.retriever = retriever or NullRetriever()
        self._ddl_cache: dict[Path, dict[str, str]] = {}
        # Reported alongside the ablation so the token column can be explained.
        self.schema_tables_kept: list[float] = []

    def _ddl(self, db_path: Path) -> dict[str, str]:
        if db_path not in self._ddl_cache:
            self._ddl_cache[db_path] = get_schema_ddl(db_path)
        return self._ddl_cache[db_path]

    def _schema_text(self, question: Question) -> str:
        ddl = self._ddl(question.db_path)
        if not self.config.schema_linking:
            return prompts.render_schema(ddl)

        linked = link_schema(
            ddl,
            question.question,
            evidence=question.evidence if self.config.include_evidence else None,
            max_tables=self.config.max_tables,
            expand_foreign_keys=self.config.expand_foreign_keys,
        )
        self.schema_tables_kept.append(linked.kept_fraction)
        return prompts.render_schema(ddl, linked.tables)

    def __call__(self, question: Question) -> Prediction:
        config = self.config
        schema_text = self._schema_text(question)

        examples = (
            self.retriever.retrieve(question.question, config.few_shot_k)
            if config.few_shot_k > 0
            else []
        )

        prompt = prompts.build_prompt(
            question,
            schema_text,
            include_evidence=config.include_evidence,
            examples=examples,
        )

        attempts: list[Attempt] = []
        prompt_tokens = 0
        completion_tokens = 0
        error_retries_left = config.max_retries if config.self_correction else 0
        plausibility_retries_left = (
            config.max_plausibility_retries if config.plausibility_check else 0
        )

        final_sql = ""
        last_clean_sql: str | None = None

        with open_readonly(question.db_path) as conn:
            while True:
                response = self.provider.complete(
                    prompt,
                    system=prompts.SYSTEM_PROMPT,
                    max_tokens=config.max_tokens,
                    temperature=config.temperature,
                )
                prompt_tokens += response.prompt_tokens
                completion_tokens += response.completion_tokens

                sql = extract_sql(response.text)
                final_sql = sql

                if not sql:
                    attempts.append(Attempt(sql="", outcome="no_sql_returned", error=NO_SQL_ERROR))
                    if error_retries_left > 0:
                        error_retries_left -= 1
                        prompt = prompts.build_retry_prompt(
                            question,
                            schema_text,
                            failed_sql="(nothing)",
                            error=NO_SQL_ERROR,
                            include_evidence=config.include_evidence,
                            examples=examples,
                        )
                        continue
                    break

                result = execute_select(conn, sql, timeout_seconds=config.query_timeout)
                attempts.append(Attempt(sql=sql, outcome=result.outcome.value, error=result.error))

                if result.outcome is not Outcome.OK:
                    if error_retries_left > 0:
                        error_retries_left -= 1
                        prompt = prompts.build_retry_prompt(
                            question,
                            schema_text,
                            failed_sql=sql,
                            error=result.error or result.outcome.value,
                            include_evidence=config.include_evidence,
                            examples=examples,
                        )
                        continue
                    break

                # Ran cleanly.
                last_clean_sql = sql

                if plausibility_retries_left > 0:
                    concern = check_result(result.rows, truncated=result.truncated)
                    if concern is not None:
                        plausibility_retries_left -= 1
                        prompt = prompts.build_plausibility_retry_prompt(
                            question,
                            schema_text,
                            previous_sql=sql,
                            concern=concern.message,
                            include_evidence=config.include_evidence,
                            examples=examples,
                        )
                        continue
                break

        # Prefer a candidate that actually executed over one that did not.
        if last_clean_sql is not None:
            final_sql = last_clean_sql

        return Prediction(
            sql=final_sql,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            attempts=attempts,
        )
