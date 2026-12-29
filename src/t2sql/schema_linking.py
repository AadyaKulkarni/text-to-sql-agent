"""Schema linking: send only the tables the question plausibly needs.

BIRD databases are large - dumping every CREATE TABLE statement into the prompt
costs thousands of tokens and buries the two relevant tables among thirty. This
selects a subset.

Lexical, not embedding-based, on purpose:
  - it needs no model, no API call and no download, so it runs identically on a
    zero-budget local setup and in CI;
  - schema linking is mostly a *name matching* problem, and database
    identifiers share surface forms with the words people use in questions;
  - it is deterministic, so the ablation it produces is reproducible.

The cost is real and is reported rather than hidden: a question that refers to
a table only semantically ("employees" for a `staff` table) will miss, and the
resulting failure shows up as `no_such_table`. The accuracy-versus-tokens
trade-off is exactly what the ablation measures.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from t2sql.tokenize import split_identifier, tokenize_text

# FOREIGN KEY ... REFERENCES "other"(col)  /  REFERENCES other (col)
_REFERENCES = re.compile(r"references\s+[\"'`\[]?([A-Za-z0-9_]+)", re.IGNORECASE)
# Column names from a CREATE TABLE body, good enough for name matching.
_COLUMN_LINE = re.compile(r"^\s*[\"'`\[]?([A-Za-z0-9_]+)", re.MULTILINE)

TABLE_NAME_WEIGHT = 3.0
COLUMN_NAME_WEIGHT = 1.0


@dataclass(frozen=True, slots=True)
class LinkedSchema:
    """The outcome of linking, kept so the ablation can report what it did."""

    tables: list[str]
    all_tables: list[str]
    scores: dict[str, float]
    expanded_by_foreign_key: list[str]

    @property
    def kept_fraction(self) -> float:
        return len(self.tables) / len(self.all_tables) if self.all_tables else 1.0


def _table_tokens(table: str, ddl: str) -> tuple[set[str], set[str]]:
    """(tokens from the table name, tokens from its column names)."""
    name_tokens = set(split_identifier(table))

    body_start = ddl.find("(")
    body = ddl[body_start:] if body_start != -1 else ""
    column_tokens: set[str] = set()
    for candidate in _COLUMN_LINE.findall(body):
        lowered = candidate.lower()
        if lowered in {
            "primary",
            "foreign",
            "unique",
            "constraint",
            "key",
            "check",
            "create",
            "table",
            "references",
            "not",
            "null",
            "default",
        }:
            continue
        column_tokens.update(split_identifier(candidate))
    return name_tokens, column_tokens


def foreign_key_neighbours(ddl: dict[str, str], tables: set[str]) -> set[str]:
    """Tables reachable in one foreign-key hop from `tables`, either direction.

    A join question names one table explicitly and reaches the other through a
    key - "songs by Indian singers" names songs and India, not the join. Without
    this expansion, linking drops the table the join needs and turns a
    recoverable question into a guaranteed failure.
    """
    known = {t.lower(): t for t in ddl}
    neighbours: set[str] = set()

    for table in tables:
        for referenced in _REFERENCES.findall(ddl.get(table, "")):
            actual = known.get(referenced.lower())
            if actual and actual not in tables:
                neighbours.add(actual)

    # Reverse direction: tables that point AT the selected ones.
    for other, other_ddl in ddl.items():
        if other in tables:
            continue
        for referenced in _REFERENCES.findall(other_ddl):
            actual = known.get(referenced.lower())
            if actual in tables:
                neighbours.add(other)
                break

    return neighbours


def link_schema(
    ddl: dict[str, str],
    question: str,
    *,
    evidence: str | None = None,
    max_tables: int = 6,
    expand_foreign_keys: bool = True,
) -> LinkedSchema:
    """Choose which tables to put in the prompt."""
    all_tables = sorted(ddl)
    if not all_tables:
        return LinkedSchema([], [], {}, [])

    query_tokens = set(tokenize_text(question))
    if evidence:
        query_tokens |= set(tokenize_text(evidence))

    scores: dict[str, float] = {}
    for table in all_tables:
        name_tokens, column_tokens = _table_tokens(table, ddl[table])
        score = TABLE_NAME_WEIGHT * len(query_tokens & name_tokens)
        score += COLUMN_NAME_WEIGHT * len(query_tokens & column_tokens)
        scores[table] = score

    # Deterministic: score descending, then name, so ties never reorder between runs.
    ranked = sorted(all_tables, key=lambda t: (-scores[t], t))

    if max_tables >= len(all_tables):
        return LinkedSchema(all_tables, all_tables, scores, [])

    selected = {t for t in ranked[:max_tables] if scores[t] > 0}
    if not selected:
        # Nothing matched by name. Falling back to the whole schema is the safe
        # choice: a wrong subset guarantees failure, while the full schema only
        # costs tokens.
        return LinkedSchema(all_tables, all_tables, scores, [])

    expanded: list[str] = []
    if expand_foreign_keys:
        neighbours = foreign_key_neighbours(ddl, selected)
        # Respect the budget, but never drop a directly matched table for a neighbour.
        room = max(0, max_tables - len(selected))
        for neighbour in sorted(neighbours, key=lambda t: (-scores.get(t, 0.0), t))[:room]:
            selected.add(neighbour)
            expanded.append(neighbour)

    return LinkedSchema(sorted(selected), all_tables, scores, sorted(expanded))
