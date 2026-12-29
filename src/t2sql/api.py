"""HTTP interface to the agent.

Question plus database name in; SQL, results and the full attempt history out.
The attempt history is the interesting part of the response: it shows what the
agent tried, what the database said, and how it recovered, which is the whole
point of execution verification.

Read-only enforcement is not re-implemented here. Requests go through the same
`Pipeline` and the same `open_readonly` / `assert_single_select` path as the
evaluation harness, so the API cannot be a way around the safety layer. There
is deliberately no endpoint that accepts raw SQL.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from t2sql.agent import Pipeline, PipelineConfig
from t2sql.db import execute_select, get_schema_ddl, open_readonly
from t2sql.errors import Outcome
from t2sql.providers import LLMProvider, build_provider
from t2sql.types import Question

# A UI asking a question does not want a million rows back.
MAX_RESPONSE_ROWS = 200


class QueryRequest(BaseModel):
    """A question against one database."""

    question: str = Field(min_length=1, max_length=2000)
    database: str = Field(min_length=1, max_length=128)
    evidence: str | None = Field(default=None, max_length=4000)


class AttemptOut(BaseModel):
    sql: str
    outcome: str
    error: str | None = None


class QueryResponse(BaseModel):
    question: str
    database: str
    sql: str
    outcome: str
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool
    attempts: list[AttemptOut]
    prompt_tokens: int
    completion_tokens: int
    latency_seconds: float
    model: str


def _resolve_db(db_root: Path, database: str) -> Path:
    """Map a database name to its file, refusing anything outside the root.

    `database` arrives from the network, so it is treated as hostile: the
    resolved path must stay inside `db_root`, which blocks `../` traversal and
    absolute paths.
    """
    if not database or "/" in database or "\\" in database or database.startswith("."):
        raise HTTPException(status_code=400, detail="invalid database name")

    for candidate in (
        db_root / database / f"{database}.sqlite",
        db_root / f"{database}.sqlite",
    ):
        resolved = candidate.resolve()
        if not resolved.is_relative_to(db_root.resolve()):
            raise HTTPException(status_code=400, detail="invalid database name")
        if resolved.is_file():
            return resolved

    raise HTTPException(status_code=404, detail=f"unknown database: {database}")


def list_databases(db_root: Path) -> list[str]:
    """Database names available under `db_root`."""
    if not db_root.is_dir():
        return []
    names = {p.stem for p in db_root.glob("*.sqlite")}
    names |= {
        d.name for d in db_root.iterdir() if d.is_dir() and (d / f"{d.name}.sqlite").is_file()
    }
    return sorted(names)


def create_app(
    db_root: Path | str,
    provider: LLMProvider,
    config: PipelineConfig | None = None,
) -> FastAPI:
    """Build the application.

    A factory rather than a module-level app so tests can inject a fake
    provider and a temporary database root.
    """
    root = Path(db_root)
    pipeline = Pipeline(provider, config or PipelineConfig())

    app = FastAPI(
        title="text-to-sql-agent",
        description="Natural-language questions to verified SQLite SELECT statements.",
        version="0.1.0",
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "provider": provider.name,
            "model": provider.model,
            "databases": len(list_databases(root)),
        }

    @app.get("/databases")
    def databases() -> dict[str, list[str]]:
        return {"databases": list_databases(root)}

    @app.get("/databases/{database}/schema")
    def schema(database: str) -> dict[str, Any]:
        db_path = _resolve_db(root, database)
        return {"database": database, "tables": get_schema_ddl(db_path)}

    @app.post("/query", response_model=QueryResponse)
    def query(request: QueryRequest) -> QueryResponse:
        db_path = _resolve_db(root, request.database)

        question = Question(
            question_id="api",
            db_id=request.database,
            question=request.question,
            gold_sql="",  # no gold answer outside evaluation
            db_path=db_path,
            evidence=request.evidence,
        )

        started = time.perf_counter()
        prediction = pipeline(question)
        elapsed = time.perf_counter() - started

        columns: list[str] = []
        rows: list[list[Any]] = []
        outcome = Outcome.OK.value
        truncated = False
        row_count = 0

        if prediction.sql:
            with open_readonly(db_path) as conn:
                result = execute_select(conn, prediction.sql)
            outcome = result.outcome.value
            columns = result.column_names
            row_count = len(result.rows)
            truncated = result.truncated or row_count > MAX_RESPONSE_ROWS
            rows = [list(r) for r in result.rows[:MAX_RESPONSE_ROWS]]
        else:
            outcome = "no_sql_returned"

        return QueryResponse(
            question=request.question,
            database=request.database,
            sql=prediction.sql,
            outcome=outcome,
            columns=columns,
            rows=rows,
            row_count=row_count,
            truncated=truncated,
            attempts=[
                AttemptOut(sql=a.sql, outcome=a.outcome, error=a.error) for a in prediction.attempts
            ],
            prompt_tokens=prediction.prompt_tokens,
            completion_tokens=prediction.completion_tokens,
            latency_seconds=round(elapsed, 3),
            model=provider.model,
        )

    return app


def build_default_app() -> FastAPI:
    """App for `uvicorn t2sql.api:app`, configured from the environment.

    T2SQL_DB_ROOT   directory holding the .sqlite databases
    T2SQL_PROVIDER  provider spec, e.g. ollama/qwen2.5-coder:7b
    T2SQL_CACHE     response cache path (optional)
    """
    db_root = os.environ.get("T2SQL_DB_ROOT", "data/bird_mini_dev/dev_databases")
    spec = os.environ.get("T2SQL_PROVIDER", "ollama/qwen2.5-coder:7b")
    cache = os.environ.get("T2SQL_CACHE")
    provider = build_provider(spec, cache_path=cache)
    return create_app(db_root, provider, PipelineConfig(schema_linking=True, self_correction=True))
