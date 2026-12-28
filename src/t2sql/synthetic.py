"""A small synthetic benchmark in the real BIRD on-disk format.

This exists so the harness can be proven correct without downloading a
multi-gigabyte benchmark and without an API key. CI runs against it, and
scripts/verify_harness.py uses it for the gold-as-prediction check.

It is NOT a substitute for the real gold-SQL check on BIRD/Spider - that has to
be run once the real data is downloaded. It is the check that can be run now,
and on every commit, forever.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

# (db_id, DDL + seed data)
_DATABASES: dict[str, str] = {
    "music": """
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
            (2, 'Ben',  'France', 41,  980000.0),
            (3, 'Cleo', 'India',  29, NULL),
            (4, 'Dev',  NULL,     34,  500000.25),
            (5, 'Esha', 'India',  52, 2100000.0);
        INSERT INTO song VALUES
            (1, 1, 'Monsoon',   120000.0),
            (2, 1, 'Monsoon',   120000.0),
            (3, 2, 'Paris Sky',  85000.5),
            (4, 3, 'Quiet',          0.0),
            (5, 4, 'Dust',          NULL),
            (6, 5, 'Harvest',   310000.75);
    """,
    "school": """
        CREATE TABLE student (
            student_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            grade INTEGER,
            score REAL
        );
        CREATE TABLE club (
            club_id INTEGER PRIMARY KEY,
            student_id INTEGER REFERENCES student(student_id),
            club_name TEXT NOT NULL
        );
        INSERT INTO student VALUES
            (1, 'Kiran', 10, 88.5),
            (2, 'Lata',  11, 91.25),
            (3, 'Manu',  10, 88.5),
            (4, 'Nina',  12, NULL);
        INSERT INTO club VALUES
            (1, 1, 'Chess'),
            (2, 1, 'Robotics'),
            (3, 2, 'Chess'),
            (4, 4, 'Debate');
    """,
}

# Questions deliberately cover each comparison rule:
# ORDER BY, duplicates, NULL handling, float aggregates, multi-column, joins,
# empty results, and GROUP BY.
_QUESTIONS: list[dict[str, object]] = [
    {
        "question_id": 0,
        "db_id": "music",
        "question": "How many singers are there?",
        "evidence": "",
        "SQL": "SELECT COUNT(*) FROM singer",
        "difficulty": "simple",
    },
    {
        "question_id": 1,
        "db_id": "music",
        "question": "List singer names from India.",
        "evidence": "",
        "SQL": "SELECT name FROM singer WHERE country = 'India'",
        "difficulty": "simple",
    },
    {
        "question_id": 2,
        "db_id": "music",
        "question": "List singer names ordered by age descending.",
        "evidence": "",
        "SQL": "SELECT name FROM singer ORDER BY age DESC",
        "difficulty": "simple",
    },
    {
        "question_id": 3,
        "db_id": "music",
        "question": "What is the average net worth of singers?",
        "evidence": "Net worth may be missing for some singers.",
        "SQL": "SELECT AVG(net_worth) FROM singer",
        "difficulty": "moderate",
    },
    {
        "question_id": 4,
        "db_id": "music",
        "question": "List every song title, including repeats.",
        "evidence": "",
        "SQL": "SELECT title FROM song",
        "difficulty": "simple",
    },
    {
        "question_id": 5,
        "db_id": "music",
        "question": "Which singers have a null country?",
        "evidence": "",
        "SQL": "SELECT name FROM singer WHERE country IS NULL",
        "difficulty": "simple",
    },
    {
        "question_id": 6,
        "db_id": "music",
        "question": "Show each singer's name and total song sales.",
        "evidence": "",
        "SQL": (
            "SELECT s.name, SUM(so.sales) FROM singer AS s "
            "JOIN song AS so ON so.singer_id = s.singer_id GROUP BY s.name"
        ),
        "difficulty": "moderate",
    },
    {
        "question_id": 7,
        "db_id": "music",
        "question": "Which singers are older than 100?",
        "evidence": "",
        "SQL": "SELECT name FROM singer WHERE age > 100",
        "difficulty": "simple",
    },
    {
        "question_id": 8,
        "db_id": "music",
        "question": "What is the name and age of the richest singer?",
        "evidence": "",
        "SQL": "SELECT name, age FROM singer ORDER BY net_worth DESC LIMIT 1",
        "difficulty": "moderate",
    },
    {
        "question_id": 9,
        "db_id": "school",
        "question": "How many students are in grade 10?",
        "evidence": "",
        "SQL": "SELECT COUNT(*) FROM student WHERE grade = 10",
        "difficulty": "simple",
    },
    {
        "question_id": 10,
        "db_id": "school",
        "question": "List distinct club names.",
        "evidence": "",
        "SQL": "SELECT DISTINCT club_name FROM club",
        "difficulty": "simple",
    },
    {
        "question_id": 11,
        "db_id": "school",
        "question": "Which students are in the Chess club?",
        "evidence": "",
        "SQL": (
            "SELECT st.name FROM student AS st JOIN club AS c "
            "ON c.student_id = st.student_id WHERE c.club_name = 'Chess'"
        ),
        "difficulty": "moderate",
    },
    {
        "question_id": 12,
        "db_id": "school",
        "question": "What is the average score of grade 10 students?",
        "evidence": "",
        "SQL": "SELECT AVG(score) FROM student WHERE grade = 10",
        "difficulty": "moderate",
    },
    {
        "question_id": 13,
        "db_id": "school",
        "question": "How many clubs does each student belong to?",
        "evidence": "",
        "SQL": "SELECT student_id, COUNT(*) FROM club GROUP BY student_id",
        "difficulty": "moderate",
    },
    {
        "question_id": 14,
        "db_id": "school",
        "question": "Which students have no score recorded?",
        "evidence": "",
        "SQL": "SELECT name FROM student WHERE score IS NULL",
        "difficulty": "challenging",
    },
]


def build(root: Path) -> Path:
    """Create the synthetic benchmark under `root` and return that path.

    Layout mirrors BIRD Mini-Dev:
        root/mini_dev_sqlite.json
        root/dev_databases/<db_id>/<db_id>.sqlite
    """
    root = Path(root)
    db_root = root / "dev_databases"
    db_root.mkdir(parents=True, exist_ok=True)

    for db_id, script in _DATABASES.items():
        db_dir = db_root / db_id
        db_dir.mkdir(parents=True, exist_ok=True)
        db_file = db_dir / f"{db_id}.sqlite"
        if db_file.exists():
            db_file.unlink()
        conn = sqlite3.connect(db_file)
        conn.executescript(script)
        conn.commit()
        conn.close()

    (root / "mini_dev_sqlite.json").write_text(
        json.dumps(_QUESTIONS, indent=2) + "\n", encoding="utf-8"
    )
    return root


def question_count() -> int:
    return len(_QUESTIONS)
