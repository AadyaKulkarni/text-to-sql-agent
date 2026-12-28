"""Loading BIRD Mini-Dev and Spider dev from an extracted download.

The exact filenames inside each archive have changed across releases, so the
loaders search a list of known candidates and, on failure, report exactly what
they looked for and what they found. A loader that guessed silently would be
the easiest way to end up evaluating against the wrong split.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from t2sql.types import Question


class DatasetError(RuntimeError):
    """Raised when a benchmark cannot be located or parsed."""


# Known filenames for the question file, newest first.
_BIRD_QUESTION_FILES = (
    "mini_dev_sqlite.json",
    "mini_dev_sqlite_updated.json",
    "dev.json",
)
_SPIDER_QUESTION_FILES = ("dev.json",)

# Known directory names holding the per-database .sqlite files.
_DB_DIRS = ("dev_databases", "database", "databases", "dev_databases/dev_databases")


def _find_first(root: Path, candidates: tuple[str, ...]) -> Path | None:
    for name in candidates:
        direct = root / name
        if direct.exists():
            return direct
    # Fall back to a bounded recursive search - archives often add one wrapper dir.
    for name in candidates:
        matches = sorted(root.glob(f"*/{name}")) or sorted(root.glob(f"*/*/{name}"))
        if matches:
            return matches[0]
    return None


def _describe_tree(root: Path, limit: int = 25) -> str:
    if not root.exists():
        return f"(path does not exist: {root})"
    entries = sorted(p.relative_to(root).as_posix() for p in root.glob("*"))
    shown = entries[:limit]
    suffix = f" ... and {len(entries) - limit} more" if len(entries) > limit else ""
    return ", ".join(shown) + suffix if shown else "(empty directory)"


def _resolve_db_path(db_root: Path, db_id: str) -> Path:
    """Locate <db_id>.sqlite under the database root."""
    for candidate in (
        db_root / db_id / f"{db_id}.sqlite",
        db_root / db_id / f"{db_id}.db",
        db_root / f"{db_id}.sqlite",
    ):
        if candidate.is_file():
            return candidate
    raise DatasetError(
        f"database file for db_id={db_id!r} not found under {db_root}. "
        f"Looked for {db_id}/{db_id}.sqlite and variants. "
        f"Contents: {_describe_tree(db_root)}"
    )


def _load_records(path: Path) -> list[dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise DatasetError(f"{path} is not valid JSON: {e}") from e
    if not isinstance(payload, list):
        raise DatasetError(f"{path} should contain a JSON list, found {type(payload).__name__}")
    return payload


def load_dataset(
    root: str | Path,
    *,
    benchmark: str,
    require_db_files: bool = True,
) -> list[Question]:
    """Load a benchmark from an extracted archive at `root`.

    Args:
        root: Directory the archive was extracted into.
        benchmark: "bird" or "spider".
        require_db_files: If True, every question's .sqlite file must exist.
            Set False only to inspect the question file without the databases.

    Raises:
        DatasetError: with a message naming what was searched for, if the
            question file or the database directory cannot be found.
    """
    root_path = Path(root)
    key = benchmark.strip().lower()
    if key not in {"bird", "spider"}:
        raise DatasetError(f"unknown benchmark {benchmark!r}; expected 'bird' or 'spider'")

    question_files = _BIRD_QUESTION_FILES if key == "bird" else _SPIDER_QUESTION_FILES
    question_file = _find_first(root_path, question_files)
    if question_file is None:
        raise DatasetError(
            f"could not find a {key} question file under {root_path}. "
            f"Looked for: {', '.join(question_files)}. "
            f"Found at top level: {_describe_tree(root_path)}"
        )

    db_root = _find_first(root_path, _DB_DIRS)
    if db_root is None:
        if require_db_files:
            raise DatasetError(
                f"could not find a database directory under {root_path}. "
                f"Looked for: {', '.join(_DB_DIRS)}. "
                f"Found at top level: {_describe_tree(root_path)}"
            )
        db_root = root_path

    records = _load_records(question_file)
    questions: list[Question] = []
    for index, record in enumerate(records):
        gold_sql = record.get("SQL") or record.get("query") or record.get("gold_sql")
        db_id = record.get("db_id")
        text = record.get("question")
        if not (gold_sql and db_id and text):
            raise DatasetError(
                f"record {index} in {question_file} is missing one of "
                f"db_id/question/SQL. Keys present: {sorted(record)}"
            )

        raw_id = record.get("question_id", index)
        question_id = f"{key}-{raw_id}"

        if require_db_files:
            db_path = _resolve_db_path(db_root, str(db_id))
        else:
            db_path = db_root / str(db_id) / f"{db_id}.sqlite"

        questions.append(
            Question(
                question_id=question_id,
                db_id=str(db_id),
                question=str(text).strip(),
                gold_sql=str(gold_sql).strip(),
                db_path=db_path,
                evidence=(str(record["evidence"]).strip() if record.get("evidence") else None),
                difficulty=(str(record["difficulty"]) if record.get("difficulty") else None),
            )
        )

    if not questions:
        raise DatasetError(f"{question_file} contained no questions")

    return questions
