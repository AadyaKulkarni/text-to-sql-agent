"""Failure taxonomy for evaluation.

Every attempt to answer a question ends in exactly one Outcome. The taxonomy
separates three different kinds of failure that are easy to conflate:

1. Safety refusals   - we blocked the statement before it ever reached SQLite.
2. Execution errors  - SQLite rejected or could not finish the query.
3. Semantic failures - the query ran fine and returned the wrong thing.

Only (3) is a "the model misunderstood the question" failure. Reporting them
as one number hides which part of the system needs work.
"""

from __future__ import annotations

from enum import StrEnum


class Outcome(StrEnum):
    """Why a single question succeeded or failed."""

    # Success
    OK = "ok"

    # Safety layer refused the statement (never executed)
    REJECTED_NOT_SELECT = "rejected_not_select"

    # SQLite could not run it
    SYNTAX_ERROR = "syntax_error"
    NO_SUCH_TABLE = "no_such_table"
    NO_SUCH_COLUMN = "no_such_column"
    TIMEOUT = "timeout"
    EXECUTION_ERROR = "execution_error"

    # Ran successfully, wrong answer
    SHAPE_MISMATCH = "shape_mismatch"
    SCALAR_MISMATCH = "scalar_mismatch"
    EMPTY_RESULT_MISMATCH = "empty_result_mismatch"
    RESULT_MISMATCH = "result_mismatch"

    # Problems that are ours, not the model's
    GOLD_FAILED = "gold_failed"
    PROVIDER_ERROR = "provider_error"

    @property
    def is_success(self) -> bool:
        return self is Outcome.OK

    @property
    def is_harness_fault(self) -> bool:
        """Outcomes that indicate a bug in our harness or dataset, not a model error.

        These must never be silently counted as model failures - a rising
        GOLD_FAILED rate means the harness is broken.
        """
        return self in (Outcome.GOLD_FAILED, Outcome.PROVIDER_ERROR)


# SQLite error message fragments -> Outcome. SQLite does not give error codes
# that distinguish these, so message matching is the only option available.
_SQLITE_MESSAGE_MAP: tuple[tuple[str, Outcome], ...] = (
    ("no such table", Outcome.NO_SUCH_TABLE),
    ("no such column", Outcome.NO_SUCH_COLUMN),
    ("ambiguous column name", Outcome.NO_SUCH_COLUMN),
    ("syntax error", Outcome.SYNTAX_ERROR),
    ("incomplete input", Outcome.SYNTAX_ERROR),
    ("interrupted", Outcome.TIMEOUT),
    ("no such function", Outcome.EXECUTION_ERROR),
)


def classify_sqlite_error(message: str) -> Outcome:
    """Map a sqlite3 exception message onto the taxonomy.

    Falls back to EXECUTION_ERROR rather than guessing, so unknown failures
    stay visible in the breakdown instead of being absorbed into a known bucket.
    """
    lowered = message.lower()
    for fragment, outcome in _SQLITE_MESSAGE_MAP:
        if fragment in lowered:
            return outcome
    return Outcome.EXECUTION_ERROR


class UnsafeStatementError(Exception):
    """Raised when a statement fails the SELECT-only check."""
