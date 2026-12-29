"""Model-free diagnostics.

Measuring end-to-end accuracy tells you a configuration is worse, not why. These
compute properties of the pipeline that need no model at all, which means they
are free, instant, and reproducible.

The main one is schema-linking recall. If linking drops a table the gold query
needs, that question is *guaranteed* to fail no matter how good the model is -
the necessary table is not in the prompt. Recall therefore puts a hard ceiling
on the accuracy of every schema-linked configuration, and separating that
ceiling from the model's own error rate is the difference between "schema
linking hurt" and "schema linking hurt because it was too aggressive at
max_tables=6".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import sqlglot
from sqlglot import expressions as exp

from t2sql.db import get_schema_ddl
from t2sql.schema_linking import link_schema
from t2sql.types import Question


def tables_referenced(sql: str, *, dialect: str = "sqlite") -> set[str]:
    """Table names a query reads from, lowercased.

    CTE names are excluded: `WITH recent AS (...) SELECT * FROM recent` reads
    from whatever the CTE reads from, and counting `recent` as a table would
    report a phantom miss against every schema.
    """
    try:
        parsed = sqlglot.parse_one(sql, read=dialect)
    except Exception:  # noqa: BLE001 - unparseable gold SQL is itself a finding
        return set()
    if parsed is None:
        return set()

    cte_names = {cte.alias_or_name.lower() for cte in parsed.find_all(exp.CTE) if cte.alias_or_name}
    names = {table.name.lower() for table in parsed.find_all(exp.Table) if table.name}
    return names - cte_names


@dataclass(frozen=True, slots=True)
class LinkingMiss:
    """A question whose gold tables were not all retained."""

    question_id: str
    db_id: str
    question: str
    gold_sql: str
    required: list[str]
    kept: list[str]
    missing: list[str]


@dataclass(frozen=True, slots=True)
class LinkingDiagnostic:
    """Schema-linking recall over a question set."""

    n_questions: int
    n_complete: int
    n_unparseable: int
    misses: list[LinkingMiss]
    mean_tables_kept_fraction: float
    max_tables: int

    @property
    def recall(self) -> float:
        """Fraction of questions whose every required table survived linking.

        This is the accuracy ceiling for a schema-linked configuration.
        """
        scored = self.n_questions - self.n_unparseable
        return self.n_complete / scored if scored else 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_tables": self.max_tables,
            "n_questions": self.n_questions,
            "n_unparseable_gold": self.n_unparseable,
            "n_all_required_tables_kept": self.n_complete,
            "recall": round(self.recall, 4),
            "accuracy_ceiling": round(self.recall, 4),
            "mean_fraction_of_schema_kept": round(self.mean_tables_kept_fraction, 4),
            "n_misses": len(self.misses),
            "misses": [
                {
                    "question_id": m.question_id,
                    "db_id": m.db_id,
                    "question": m.question,
                    "missing_tables": m.missing,
                    "kept_tables": m.kept,
                }
                for m in self.misses
            ],
        }

    def format_summary(self) -> str:
        lines = [
            f"schema linking at max_tables={self.max_tables}",
            f"  questions:                {self.n_questions}",
            f"  all required tables kept: {self.n_complete} ({self.recall:.1%})",
            f"  ACCURACY CEILING:         {self.recall:.1%}",
            f"  mean schema kept:         {self.mean_tables_kept_fraction:.1%} of tables",
        ]
        if self.n_unparseable:
            lines.append(f"  gold SQL unparseable:     {self.n_unparseable} (excluded from recall)")
        if self.misses:
            lines.append("")
            lines.append(f"  {len(self.misses)} question(s) cannot succeed; first few:")
            for miss in self.misses[:5]:
                lines.append(f"    {miss.question_id} [{miss.db_id}] missing {miss.missing}")
        return "\n".join(lines)


def diagnose_schema_linking(
    questions: Sequence[Question],
    *,
    max_tables: int = 6,
    expand_foreign_keys: bool = True,
    include_evidence: bool = True,
) -> LinkingDiagnostic:
    """Measure what fraction of questions keep every table their gold SQL needs."""
    ddl_cache: dict[Any, dict[str, str]] = {}
    complete = 0
    unparseable = 0
    misses: list[LinkingMiss] = []
    kept_fractions: list[float] = []

    for question in questions:
        if question.db_path not in ddl_cache:
            ddl_cache[question.db_path] = get_schema_ddl(question.db_path)
        ddl = ddl_cache[question.db_path]

        required = tables_referenced(question.gold_sql)
        if not required:
            unparseable += 1
            continue

        linked = link_schema(
            ddl,
            question.question,
            evidence=question.evidence if include_evidence else None,
            max_tables=max_tables,
            expand_foreign_keys=expand_foreign_keys,
        )
        kept_fractions.append(linked.kept_fraction)
        kept_lower = {t.lower() for t in linked.tables}

        # Only count a table as missing if the schema actually has it; a gold
        # query naming a table the database does not contain is a dataset
        # problem, not a linking failure.
        present = {t.lower() for t in ddl}
        missing = sorted((required & present) - kept_lower)

        if missing:
            misses.append(
                LinkingMiss(
                    question_id=question.question_id,
                    db_id=question.db_id,
                    question=question.question,
                    gold_sql=question.gold_sql,
                    required=sorted(required),
                    kept=sorted(linked.tables),
                    missing=missing,
                )
            )
        else:
            complete += 1

    mean_kept = sum(kept_fractions) / len(kept_fractions) if kept_fractions else 1.0
    return LinkingDiagnostic(
        n_questions=len(questions),
        n_complete=complete,
        n_unparseable=unparseable,
        misses=misses,
        mean_tables_kept_fraction=mean_kept,
        max_tables=max_tables,
    )
