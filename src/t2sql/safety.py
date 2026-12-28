"""Structural prevention of writes.

The agent must be *incapable* of modifying a database, not merely told not to.
This module is defence layer 2 of 3:

  Layer 1: the connection is opened read-only (see db.open_readonly).
  Layer 2: every statement is parsed and rejected unless it is a single SELECT.
  Layer 3: PRAGMA query_only = ON is set on the connection.

Layer 2 exists because layer 1 and 3 are both *SQLite* guarantees. If this code
is ever pointed at another engine, or at a SQLite build where the URI flag is
ignored, the parser still refuses anything that is not a read. It also gives a
clean, countable refusal (Outcome.REJECTED_NOT_SELECT) instead of an opaque
engine error, which matters for the error breakdown.

Prompt-level instructions are not a layer. See docs/decisions/0002.
"""

from __future__ import annotations

import sqlglot
from sqlglot import expressions as exp

from t2sql.errors import UnsafeStatementError

# Expression types that read and nothing else. A SELECT with CTEs parses as
# exp.Select carrying a `with` argument, so it is covered here.
_READ_ONLY_ROOTS: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
    exp.Subquery,
)

# Any of these appearing anywhere in the tree - including inside a CTE or a
# subquery - disqualifies the statement.
_FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.TruncateTable,
    exp.Pragma,  # e.g. PRAGMA query_only = OFF, which would undo defence layer 3
    exp.Attach,  # attaching a second database would sidestep the read-only path
    exp.Detach,
    exp.Command,  # VACUUM and anything else sqlglot cannot give a specific type
)


def assert_single_select(sql: str, *, dialect: str = "sqlite") -> exp.Expression:
    """Parse `sql` and return its AST, or raise UnsafeStatementError.

    Fails closed: a statement that cannot be parsed is rejected rather than
    passed through, because an unparsed statement cannot be shown to be a read.

    Raises:
        UnsafeStatementError: not exactly one statement, not a SELECT, or
            containing a write node anywhere in the tree.
    """
    if not sql or not sql.strip():
        raise UnsafeStatementError("empty statement")

    try:
        statements = sqlglot.parse(sql, read=dialect)
    except Exception as e:  # sqlglot raises several different error types
        raise UnsafeStatementError(f"could not parse SQL: {e}") from e

    present = [s for s in statements if s is not None]
    if len(present) == 0:
        raise UnsafeStatementError("no statement found")
    if len(present) > 1:
        raise UnsafeStatementError(
            f"expected exactly 1 statement, found {len(present)}; statement batches are refused"
        )

    root = present[0]

    if not isinstance(root, _READ_ONLY_ROOTS):
        raise UnsafeStatementError(
            f"statement root is {type(root).__name__}, only SELECT is allowed"
        )

    for node_type in _FORBIDDEN_NODES:
        found = list(root.find_all(node_type))
        if found:
            raise UnsafeStatementError(
                f"statement contains a {node_type.__name__} node, which can modify data"
            )

    return root


def is_single_select(sql: str, *, dialect: str = "sqlite") -> bool:
    """Boolean form of assert_single_select, for tests and filtering."""
    try:
        assert_single_select(sql, dialect=dialect)
    except UnsafeStatementError:
        return False
    return True


def has_order_by(sql: str, *, dialect: str = "sqlite") -> bool:
    """True if the statement's outermost query has an ORDER BY.

    Row order in a result set is only meaningful when the query asked for an
    order. An ORDER BY inside a subquery or CTE does not make the outer result
    ordered, so only the top level is inspected.
    """
    try:
        statements = sqlglot.parse(sql, read=dialect)
    except Exception:  # noqa: BLE001
        return False

    present = [s for s in statements if s is not None]
    if not present:
        return False

    root = present[0]
    return root.args.get("order") is not None
