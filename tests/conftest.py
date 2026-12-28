"""Shared fixtures: small synthetic SQLite databases.

These let the whole harness be tested without downloading a benchmark, which
matters because CI must not depend on a 20GB download or an API key.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture
def tiny_db(tmp_path: Path) -> Iterator[Path]:
    """A two-table database with NULLs, duplicates, floats and text."""
    path = tmp_path / "tiny.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE singer (
            singer_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            country TEXT,
            age INTEGER,
            net_worth REAL
        );
        CREATE TABLE song (
            song_id INTEGER PRIMARY KEY,
            singer_id INTEGER REFERENCES singer(singer_id),
            title TEXT NOT NULL,
            sales REAL
        );
        INSERT INTO singer VALUES
            (1, 'Ava',  'India',  34, 1250000.5),
            (2, 'Ben',  'France', 41, 980000.0),
            (3, 'Cleo', 'India',  29, NULL),
            (4, 'Dev',  NULL,     34, 500000.25);
        INSERT INTO song VALUES
            (1, 1, 'Monsoon',   120000.0),
            (2, 1, 'Monsoon',   120000.0),
            (3, 2, 'Paris Sky',  85000.5),
            (4, 3, 'Quiet',          0.0),
            (5, 4, 'Dust',          NULL);
        """
    )
    conn.commit()
    conn.close()
    yield path


@pytest.fixture
def writable_db(tmp_path: Path) -> Iterator[Path]:
    """A database used to prove that write attempts actually fail."""
    path = tmp_path / "writable.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT); INSERT INTO t VALUES (1, 'a');"
    )
    conn.commit()
    conn.close()
    yield path
