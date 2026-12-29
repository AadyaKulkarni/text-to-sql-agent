"""Prompt construction.

Kept in one module so that every configuration's prompt is built by the same
code and an ablation changes an argument rather than a prompt string. A prompt
edited per-experiment is the fastest way to produce an ablation table whose
rows are not comparable.
"""

from __future__ import annotations

from t2sql.types import Question

SYSTEM_PROMPT = (
    "You are an expert SQLite analyst. Given a database schema and a question, "
    "you write exactly one SQLite SELECT statement that answers it.\n"
    "Rules:\n"
    "- Output only the SQL, inside a single ```sql code block. No explanation.\n"
    "- Write exactly one SELECT statement. Never write INSERT, UPDATE, DELETE, "
    "DROP, CREATE, ALTER, PRAGMA or ATTACH.\n"
    "- Use only tables and columns that appear in the schema.\n"
    "- Return exactly the columns the question asks for, in the order asked.\n"
    "- Add ORDER BY only when the question asks for an order."
)


def render_schema(ddl: dict[str, str], tables: list[str] | None = None) -> str:
    """Render schema DDL for the prompt.

    `tables` restricts the output to a subset (schema linking); None renders
    everything, which is the baseline's behaviour.
    """
    selected = ddl if tables is None else {t: ddl[t] for t in tables if t in ddl}
    if not selected:
        return "(no tables)"
    return "\n\n".join(sql.strip() for _, sql in sorted(selected.items()))


def render_examples(examples: list[tuple[str, str]]) -> str:
    """Render retrieved question/SQL pairs as few-shot examples."""
    if not examples:
        return ""
    blocks = [f"Question: {question}\n```sql\n{sql}\n```" for question, sql in examples]
    return "Here are similar questions and their correct SQL:\n\n" + "\n\n".join(blocks)


def build_prompt(
    question: Question,
    schema_text: str,
    *,
    include_evidence: bool = True,
    examples: list[tuple[str, str]] | None = None,
) -> str:
    """Assemble the generation prompt.

    `include_evidence` controls whether BIRD's external-knowledge hint is shown.
    It materially changes both accuracy and comparability to published numbers -
    see docs/decisions/0004.
    """
    parts: list[str] = [f"Database schema:\n\n{schema_text}"]

    example_block = render_examples(examples or [])
    if example_block:
        parts.append(example_block)

    if include_evidence and question.evidence:
        parts.append(f"External knowledge: {question.evidence}")

    parts.append(f"Question: {question.question}")
    parts.append("Write one SQLite SELECT statement that answers the question.")
    return "\n\n".join(parts)


def build_retry_prompt(
    question: Question,
    schema_text: str,
    failed_sql: str,
    error: str,
    *,
    include_evidence: bool = True,
    examples: list[tuple[str, str]] | None = None,
) -> str:
    """Prompt for a retry after the database rejected the previous attempt.

    The database's own error message is passed through verbatim. It is the most
    informative signal available - "no such column: foo" names the mistake
    precisely - and paraphrasing it would discard that.
    """
    base = build_prompt(question, schema_text, include_evidence=include_evidence, examples=examples)
    return (
        f"{base}\n\n"
        f"Your previous attempt failed.\n\n"
        f"Attempted SQL:\n```sql\n{failed_sql}\n```\n\n"
        f"Database error: {error}\n\n"
        "Write a corrected SQLite SELECT statement. Output only the SQL."
    )


def build_plausibility_retry_prompt(
    question: Question,
    schema_text: str,
    previous_sql: str,
    concern: str,
    *,
    include_evidence: bool = True,
    examples: list[tuple[str, str]] | None = None,
) -> str:
    """Prompt for a retry after a query ran but returned a suspicious result.

    Phrased to allow the model to keep its answer: an empty result is sometimes
    the correct answer, and a prompt that demands a different query would push
    it off a correct one. See docs/decisions/0008.
    """
    base = build_prompt(question, schema_text, include_evidence=include_evidence, examples=examples)
    return (
        f"{base}\n\n"
        f"Your previous attempt ran without error but the result looks suspicious.\n\n"
        f"Attempted SQL:\n```sql\n{previous_sql}\n```\n\n"
        f"Concern: {concern}\n\n"
        "If the query is correct and the result is genuinely right, output the same SQL "
        "again unchanged. Otherwise output a corrected SQLite SELECT statement. "
        "Output only the SQL."
    )
