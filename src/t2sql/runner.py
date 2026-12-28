"""The evaluation runner.

Takes any `question -> SQL` callable and produces the metrics the project is
judged on. Deliberately knows nothing about LLMs: the baseline, each ablation
and the gold-echo verification predictor all go through this same path, which
is what makes their numbers comparable.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from t2sql.compare import ComparisonConfig, compare_query_results
from t2sql.db import DEFAULT_MAX_ROWS, DEFAULT_TIMEOUT_SECONDS, execute_select, open_readonly
from t2sql.errors import Outcome
from t2sql.types import Prediction, Question

# A predictor may return a full Prediction or just the SQL string.
Predictor = Callable[[Question], "Prediction | str"]


@dataclass(slots=True)
class QuestionResult:
    """Everything recorded about one question. Written to results.jsonl."""

    question_id: str
    db_id: str
    question: str
    gold_sql: str
    predicted_sql: str
    outcome: Outcome
    prompt_tokens: int
    completion_tokens: int
    predictor_seconds: float
    execution_seconds: float
    total_seconds: float
    error: str | None = None
    difficulty: str | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "db_id": self.db_id,
            "question": self.question,
            "gold_sql": self.gold_sql,
            "predicted_sql": self.predicted_sql,
            "outcome": self.outcome.value,
            "correct": self.outcome.is_success,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "predictor_seconds": round(self.predictor_seconds, 4),
            "execution_seconds": round(self.execution_seconds, 4),
            "total_seconds": round(self.total_seconds, 4),
            "error": self.error,
            "difficulty": self.difficulty,
            "attempts": self.attempts,
        }


@dataclass(slots=True)
class EvalReport:
    """Aggregate metrics for one run."""

    run_name: str
    n_questions: int
    n_correct: int
    outcome_counts: dict[str, int]
    mean_prompt_tokens: float
    mean_completion_tokens: float
    mean_total_tokens: float
    latency_p50: float
    latency_p95: float
    latency_mean: float
    wall_clock_seconds: float
    config: dict[str, Any]
    started_at: str

    @property
    def execution_accuracy(self) -> float:
        """Fraction of questions whose predicted SQL returned the gold result."""
        if self.n_questions == 0:
            return 0.0
        return self.n_correct / self.n_questions

    @property
    def harness_fault_count(self) -> int:
        """Questions that failed because of us, not the model."""
        return sum(
            count for name, count in self.outcome_counts.items() if Outcome(name).is_harness_fault
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_name": self.run_name,
            "started_at": self.started_at,
            "n_questions": self.n_questions,
            "n_correct": self.n_correct,
            "execution_accuracy": round(self.execution_accuracy, 4),
            "outcome_counts": self.outcome_counts,
            "harness_fault_count": self.harness_fault_count,
            "mean_prompt_tokens": round(self.mean_prompt_tokens, 1),
            "mean_completion_tokens": round(self.mean_completion_tokens, 1),
            "mean_total_tokens": round(self.mean_total_tokens, 1),
            "latency_p50_seconds": round(self.latency_p50, 3),
            "latency_p95_seconds": round(self.latency_p95, 3),
            "latency_mean_seconds": round(self.latency_mean, 3),
            "wall_clock_seconds": round(self.wall_clock_seconds, 1),
            "config": self.config,
        }

    def format_table(self) -> str:
        """Human-readable summary for the terminal and the README."""
        lines = [
            f"run:                {self.run_name}",
            f"questions:          {self.n_questions}",
            f"execution accuracy: {self.execution_accuracy:.1%}  "
            f"({self.n_correct}/{self.n_questions})",
            f"mean tokens/q:      {self.mean_total_tokens:.0f}  "
            f"(prompt {self.mean_prompt_tokens:.0f} + completion {self.mean_completion_tokens:.0f})",
            f"latency p50/p95:    {self.latency_p50:.2f}s / {self.latency_p95:.2f}s",
            f"wall clock:         {self.wall_clock_seconds:.0f}s",
        ]
        if self.harness_fault_count:
            lines.append(
                f"WARNING: {self.harness_fault_count} question(s) failed due to the "
                "harness or predictor, not the model. Investigate before trusting this number."
            )
        lines.append("")
        lines.append("failure breakdown:")
        for name, count in sorted(self.outcome_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if name == Outcome.OK.value:
                continue
            lines.append(f"  {name:<24} {count:>4}  ({count / max(self.n_questions, 1):.1%})")
        return "\n".join(lines)


def _percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile. Explicit rather than relying on an interpolation
    choice that could differ between numpy versions."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def evaluate_question(
    question: Question,
    predictor: Predictor,
    *,
    comparison: ComparisonConfig,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> QuestionResult:
    """Run one question end to end and classify the outcome."""
    started = time.perf_counter()

    try:
        raw = predictor(question)
        prediction = Prediction(sql=raw) if isinstance(raw, str) else raw
    except Exception as e:  # noqa: BLE001 - a predictor crash is a measurement
        elapsed = time.perf_counter() - started
        return QuestionResult(
            question_id=question.question_id,
            db_id=question.db_id,
            question=question.question,
            gold_sql=question.gold_sql,
            predicted_sql="",
            outcome=Outcome.PROVIDER_ERROR,
            prompt_tokens=0,
            completion_tokens=0,
            predictor_seconds=elapsed,
            execution_seconds=0.0,
            total_seconds=elapsed,
            error=f"{type(e).__name__}: {e}",
            difficulty=question.difficulty,
        )

    predictor_seconds = time.perf_counter() - started

    exec_started = time.perf_counter()
    with open_readonly(question.db_path) as conn:
        gold = execute_select(
            conn, question.gold_sql, timeout_seconds=timeout_seconds, max_rows=max_rows
        )
        pred = execute_select(
            conn, prediction.sql, timeout_seconds=timeout_seconds, max_rows=max_rows
        )
    execution_seconds = time.perf_counter() - exec_started

    outcome = compare_query_results(gold, pred, gold_sql=question.gold_sql, config=comparison)

    error = pred.error
    if outcome is Outcome.GOLD_FAILED:
        error = f"gold SQL failed: {gold.error}"

    return QuestionResult(
        question_id=question.question_id,
        db_id=question.db_id,
        question=question.question,
        gold_sql=question.gold_sql,
        predicted_sql=prediction.sql,
        outcome=outcome,
        prompt_tokens=prediction.prompt_tokens,
        completion_tokens=prediction.completion_tokens,
        predictor_seconds=predictor_seconds,
        execution_seconds=execution_seconds,
        total_seconds=predictor_seconds + execution_seconds,
        error=error,
        difficulty=question.difficulty,
        attempts=[
            {"sql": a.sql, "outcome": a.outcome, "error": a.error} for a in prediction.attempts
        ],
    )


def run_eval(
    questions: Iterable[Question],
    predictor: Predictor,
    *,
    run_name: str,
    comparison: ComparisonConfig | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_rows: int = DEFAULT_MAX_ROWS,
    output_dir: Path | None = None,
    extra_config: dict[str, Any] | None = None,
    progress: bool = False,
) -> tuple[EvalReport, list[QuestionResult]]:
    """Evaluate `predictor` over `questions` and return the report and per-question rows.

    Questions are processed sequentially. Concurrency would shorten wall clock
    but would make the latency percentiles describe a contended system rather
    than per-question cost, and those percentages are a reported metric.
    """
    cfg = comparison or ComparisonConfig()
    question_list = list(questions)
    started_at = datetime.now(UTC).isoformat()
    wall_start = time.perf_counter()

    results: list[QuestionResult] = []
    for i, question in enumerate(question_list, start=1):
        result = evaluate_question(
            question,
            predictor,
            comparison=cfg,
            timeout_seconds=timeout_seconds,
            max_rows=max_rows,
        )
        results.append(result)
        if progress:
            running = sum(1 for r in results if r.outcome.is_success)
            print(
                f"\r[{i}/{len(question_list)}] running accuracy {running / i:.1%}",
                end="",
                flush=True,
            )
    if progress:
        print()

    wall_clock = time.perf_counter() - wall_start
    latencies = [r.total_seconds for r in results]
    counts = Counter(r.outcome.value for r in results)

    report = EvalReport(
        run_name=run_name,
        n_questions=len(results),
        n_correct=sum(1 for r in results if r.outcome.is_success),
        outcome_counts=dict(counts),
        mean_prompt_tokens=statistics.fmean([r.prompt_tokens for r in results]) if results else 0.0,
        mean_completion_tokens=(
            statistics.fmean([r.completion_tokens for r in results]) if results else 0.0
        ),
        mean_total_tokens=(
            statistics.fmean([r.prompt_tokens + r.completion_tokens for r in results])
            if results
            else 0.0
        ),
        latency_p50=_percentile(latencies, 50),
        latency_p95=_percentile(latencies, 95),
        latency_mean=statistics.fmean(latencies) if latencies else 0.0,
        wall_clock_seconds=wall_clock,
        config={
            "comparison": cfg.describe(),
            "timeout_seconds": timeout_seconds,
            "max_rows": max_rows,
            **(extra_config or {}),
        },
        started_at=started_at,
    )

    if output_dir is not None:
        write_run(output_dir, report, results)

    return report, results


def write_run(output_dir: Path, report: EvalReport, results: list[QuestionResult]) -> None:
    """Persist a run so its numbers can be reproduced and quoted."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(
        json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as fh:
        for result in results:
            fh.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
    (output_dir / "summary.txt").write_text(report.format_table() + "\n", encoding="utf-8")
