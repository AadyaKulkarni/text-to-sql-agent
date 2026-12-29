"""Pulling SQL out of whatever the model actually said.

Models do not reliably return bare SQL. They wrap it in fences, prefix it with
"Here is the query:", append an explanation, or emit several candidates. This
is unglamorous and it directly moves the accuracy number: a correct query that
the extractor mangles is recorded as a model failure, which would be a lie
about where the error was.

Everything here is pure string handling with no model involved, so it is
exhaustively testable - see tests/test_extraction.py.
"""

from __future__ import annotations

import re

# ```sql ... ```, ```sqlite ... ```, or a bare ``` ... ```.
# The language tag is matched as a generic word rather than an alternation of
# known dialects: an alternation like (?:sql|sqlite) matches "sql" first and
# leaves "ite" at the front of the captured block.
_FENCE = re.compile(r"```[A-Za-z0-9_+-]*[ \t]*\r?\n?(.*?)```", re.DOTALL)

# The first place a statement plausibly begins.
#
# Deliberately includes write keywords. Extraction answers "what SQL did the
# model produce?", not "is it allowed?" - that is the safety layer's job. If
# extraction silently dropped a DELETE, an attempted write would be recorded as
# `no_sql_returned` instead of `rejected_not_select`, and the count of attempted
# writes - one of the few safety numbers this project can actually report -
# would always read zero.
_STATEMENT_START = re.compile(
    r"(?im)^\s*(WITH|SELECT|INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|REPLACE"
    r"|TRUNCATE|PRAGMA|ATTACH|DETACH|VACUUM|EXPLAIN|BEGIN|COMMIT)\b"
)

# A query specifically, as opposed to any statement. Preferred when choosing
# between several fenced blocks, since a model often echoes the schema's
# CREATE TABLE statements in a fence before answering.
_QUERY_START = re.compile(r"(?im)^\s*(WITH|SELECT)\b")

# Chatter models like to append after the SQL.
_TRAILING_PROSE = re.compile(
    r"(?im)^\s*(?:this query|the query|explanation|note|here'?s|note that|"
    r"i hope|let me know|in this query)\b.*$"
)


def _strip_trailing_semicolon(sql: str) -> str:
    stripped = sql.strip()
    while stripped.endswith(";"):
        stripped = stripped[:-1].rstrip()
    return stripped


def _first_statement(sql: str) -> str:
    """Keep only the first statement.

    A model that emits two statements has, at best, answered once. Passing both
    on would be refused by the safety layer as a statement batch, which would
    record a semantic failure as a safety refusal and muddy the breakdown.
    """
    # Avoid splitting on a semicolon inside a string literal.
    out: list[str] = []
    in_single = False
    in_double = False
    for char in sql:
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif char == ";" and not in_single and not in_double:
            break
        out.append(char)
    return "".join(out)


def extract_sql(text: str) -> str:
    """Return the SQL in `text`, or an empty string if there is none.

    An empty string is a meaningful result: the model produced no statement,
    which the harness records as a refusal rather than guessing at an answer.
    """
    if not text or not text.strip():
        return ""

    candidate: str | None = None

    # 1. A fenced block is the strongest signal. Prefer a fence holding a
    #    query; fall back to one holding any statement. Models routinely echo
    #    the schema's CREATE TABLE statements in a fence before answering, so
    #    "first fence with any SQL in it" picks the wrong block.
    fences = _FENCE.findall(text)
    for block in fences:
        if _QUERY_START.search(block):
            candidate = block
            break
    if candidate is None:
        for block in fences:
            if _STATEMENT_START.search(block):
                candidate = block
                break
    # 2. No fence held a statement: search the raw text instead. A fence
    #    containing prose is not SQL, and returning it would hand the harness
    #    something that can only fail, mislabelled as the model's SQL.
    if candidate is None:
        match = _STATEMENT_START.search(text)
        if match is None:
            return ""
        candidate = text[match.start() :]

    # 3. Drop trailing commentary.
    candidate = _TRAILING_PROSE.sub("", candidate)

    # 4. One statement, no trailing semicolon, normalised whitespace.
    candidate = _first_statement(candidate)
    candidate = _strip_trailing_semicolon(candidate)
    candidate = re.sub(r"[ \t]+", " ", candidate)
    candidate = re.sub(r"\n{2,}", "\n", candidate)

    return candidate.strip()
