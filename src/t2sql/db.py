"""Read-only SQLite access with a hard per-query timeout.

Defence layers 1 and 3 from docs/decisions/0002 live here. Layer 2 (the
SELECT-only parser) is in safety.py and is applied by execute_select before
anything reaches SQLite.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from t2sql.errors import Outcome, UnsafeStatementError, classify_sqlite_error
from t2sql.safety import assert_single_select

# A query returning more rows than this is treated as a result we will not
# compare. Spider/BIRD gold answers are small; a multi-million-row result means
# a cross join, and materialising it would take the eval down.
DEFAULT_MAX_ROWS = 100_000

DEFAULT_TIMEOUT_SECONDS = 30.0


@dataclass(slots=True)
class QueryResult:
    """The outcome of running one statement."""

    outcome: Outcome
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    column_names: list[str] = field(default_factory=list)
    error: str | None = None
    truncated: bool = False
    elapsed_seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.outcome is Outcome.OK


@contextmanager
def open_readonly(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    """Open `db_path` read-only. Writes are impossible on this connection.

    Two independent mechanisms:
      - the `mode=ro` URI flag, which makes SQLite open the file without a
        write journal and refuse any write at the VFS level;
      - `PRAGMA query_only = ON`, which makes the connection refuse writes at
        the statement level even if the file were somehow writable.

    Raises:
        FileNotFoundError: if the database file does not exist. (A read-only
            URI connection will not create one, but SQLite's own error for a
            missing file is unhelpfully generic.)
    """
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"database file not found: {path}")

    uri = f"file:{path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0, check_same_thread=False)
    try:
        conn.execute("PRAGMA query_only = ON")
        # Tolerate the malformed text that real benchmark databases contain
        # rather than dying mid-eval on a decode error.
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
        yield conn
    finally:
        conn.close()


def execute_select(
    conn: sqlite3.Connection,
    sql: str,
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> QueryResult:
    """Validate, then run, a single SELECT under a wall-clock timeout.

    The timeout is enforced with sqlite3's `interrupt()`, called from a timer
    thread. Unlike a signal-based timeout this works on Windows and off the
    main thread, which matters because the eval runner is threaded.

    Never raises for a bad query: every failure is returned as a QueryResult
    with the matching Outcome, because "this query failed" is a measurement,
    not an exception.
    """
    import time

    try:
        assert_single_select(sql)
    except UnsafeStatementError as e:
        return QueryResult(outcome=Outcome.REJECTED_NOT_SELECT, error=str(e))

    timed_out = threading.Event()

    def _interrupt() -> None:
        timed_out.set()
        conn.interrupt()

    timer = threading.Timer(timeout_seconds, _interrupt)
    timer.daemon = True
    started = time.perf_counter()
    timer.start()
    try:
        cursor = conn.execute(sql)
        rows: list[tuple[Any, ...]] = []
        truncated = False
        for row in cursor:
            if len(rows) >= max_rows:
                truncated = True
                break
            rows.append(tuple(row))
        columns = [d[0] for d in cursor.description] if cursor.description else []
        cursor.close()
        elapsed = time.perf_counter() - started
        return QueryResult(
            outcome=Outcome.OK,
            rows=rows,
            column_names=columns,
            truncated=truncated,
            elapsed_seconds=elapsed,
        )
    except sqlite3.Error as e:
        elapsed = time.perf_counter() - started
        if timed_out.is_set():
            return QueryResult(
                outcome=Outcome.TIMEOUT,
                error=f"exceeded {timeout_seconds}s",
                elapsed_seconds=elapsed,
            )
        return QueryResult(
            outcome=classify_sqlite_error(str(e)),
            error=str(e),
            elapsed_seconds=elapsed,
        )
    finally:
        timer.cancel()


def get_schema_ddl(db_path: str | Path) -> dict[str, str]:
    """Return {table_name: CREATE TABLE statement} for a database.

    Used to build prompts in Phase 2 and to drive schema linking in Phase 3.
    """
    ddl: dict[str, str] = {}
    with open_readonly(db_path) as conn:
        cursor = conn.execute(
            "SELECT name, sql FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        for name, sql in cursor.fetchall():
            if sql:
                ddl[name] = sql
    return ddl
