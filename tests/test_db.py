"""Read-only enforcement, timeouts and error classification."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from t2sql.db import execute_select, get_schema_ddl, open_readonly
from t2sql.errors import Outcome


class TestReadOnlyConnection:
    """Defence layers 1 and 3: writes must fail at the connection, not just the parser."""

    def test_select_works(self, tiny_db: Path) -> None:
        with open_readonly(tiny_db) as conn:
            rows = conn.execute("SELECT COUNT(*) FROM singer").fetchall()
        assert rows == [(4,)]

    @pytest.mark.parametrize(
        "write_sql",
        [
            "INSERT INTO t VALUES (2, 'b')",
            "UPDATE t SET v = 'z'",
            "DELETE FROM t",
            "DROP TABLE t",
            "CREATE TABLE evil (x INT)",
        ],
    )
    def test_writes_fail_even_bypassing_the_parser(self, writable_db: Path, write_sql: str) -> None:
        """Deliberately skip safety.assert_single_select and go straight to SQLite.

        This is the test that proves the agent is *structurally* unable to
        write: even with the statement validator out of the picture, the
        connection itself refuses.
        """
        with open_readonly(writable_db) as conn, pytest.raises(sqlite3.Error):
            conn.execute(write_sql)

    def test_database_is_unchanged_after_write_attempts(self, writable_db: Path) -> None:
        with open_readonly(writable_db) as conn, pytest.raises(sqlite3.Error):
            conn.execute("DELETE FROM t")
        # Re-open normally and confirm the row survived.
        check = sqlite3.connect(writable_db)
        assert check.execute("SELECT COUNT(*) FROM t").fetchone() == (1,)
        check.close()

    def test_query_only_pragma_is_on(self, tiny_db: Path) -> None:
        with open_readonly(tiny_db) as conn:
            assert conn.execute("PRAGMA query_only").fetchone()[0] == 1

    def test_missing_file_raises_clearly(self, tmp_path: Path) -> None:
        with (
            pytest.raises(FileNotFoundError, match="database file not found"),
            open_readonly(tmp_path / "nope.sqlite"),
        ):
            pass

    def test_readonly_does_not_create_a_file(self, tmp_path: Path) -> None:
        target = tmp_path / "ghost.sqlite"
        with pytest.raises(FileNotFoundError), open_readonly(target):
            pass
        assert not target.exists()


class TestExecuteSelect:
    def test_returns_rows_and_columns(self, tiny_db: Path) -> None:
        with open_readonly(tiny_db) as conn:
            result = execute_select(conn, "SELECT name, age FROM singer ORDER BY singer_id")
        assert result.outcome is Outcome.OK
        assert result.rows == [("Ava", 34), ("Ben", 41), ("Cleo", 29), ("Dev", 34)]
        assert result.column_names == ["name", "age"]

    def test_write_is_refused_before_execution(self, writable_db: Path) -> None:
        with open_readonly(writable_db) as conn:
            result = execute_select(conn, "DELETE FROM t")
        assert result.outcome is Outcome.REJECTED_NOT_SELECT
        assert result.rows == []

    @pytest.mark.parametrize(
        ("sql", "expected"),
        [
            ("SELECT * FROM no_table", Outcome.NO_SUCH_TABLE),
            ("SELECT no_column FROM singer", Outcome.NO_SUCH_COLUMN),
            ("SELECT * FROM singer WHERE", Outcome.REJECTED_NOT_SELECT),
        ],
    )
    def test_error_classification(self, tiny_db: Path, sql: str, expected: Outcome) -> None:
        with open_readonly(tiny_db) as conn:
            result = execute_select(conn, sql)
        assert result.outcome is expected

    def test_never_raises_on_bad_sql(self, tiny_db: Path) -> None:
        with open_readonly(tiny_db) as conn:
            for sql in ["SELECT * FROM nope", "SELEKT", "", "DROP TABLE singer"]:
                result = execute_select(conn, sql)
                assert not result.ok

    def test_timeout_interrupts_a_runaway_query(self, tiny_db: Path) -> None:
        """A recursive CTE that never finishes must be cut off, not hang the eval."""
        runaway = (
            "WITH RECURSIVE forever(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM forever) "
            "SELECT COUNT(*) FROM forever"
        )
        started = time.perf_counter()
        with open_readonly(tiny_db) as conn:
            result = execute_select(conn, runaway, timeout_seconds=1.0)
        elapsed = time.perf_counter() - started
        assert result.outcome is Outcome.TIMEOUT
        assert elapsed < 10.0, "timeout did not actually interrupt the query"

    def test_max_rows_truncates(self, tiny_db: Path) -> None:
        with open_readonly(tiny_db) as conn:
            result = execute_select(conn, "SELECT * FROM singer", max_rows=2)
        assert result.truncated
        assert len(result.rows) == 2


class TestSchemaExtraction:
    def test_returns_create_statements(self, tiny_db: Path) -> None:
        ddl = get_schema_ddl(tiny_db)
        assert set(ddl) == {"singer", "song"}
        assert "CREATE TABLE singer" in ddl["singer"]
