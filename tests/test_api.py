"""The HTTP interface, including that it cannot bypass the safety layer."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from t2sql import synthetic
from t2sql.agent import PipelineConfig
from t2sql.api import create_app, list_databases
from t2sql.providers import FakeProvider


@pytest.fixture
def db_root(tmp_path: Path) -> Path:
    synthetic.build(tmp_path / "bench")
    return tmp_path / "bench" / "dev_databases"


@pytest.fixture
def client(db_root: Path) -> TestClient:
    app = create_app(db_root, FakeProvider("```sql\nSELECT COUNT(*) FROM singer\n```"))
    return TestClient(app)


class TestHealthAndDiscovery:
    def test_health(self, client: TestClient) -> None:
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["databases"] == 2

    def test_lists_databases(self, client: TestClient) -> None:
        assert client.get("/databases").json()["databases"] == ["music", "school"]

    def test_schema_endpoint(self, client: TestClient) -> None:
        tables = client.get("/databases/music/schema").json()["tables"]
        assert set(tables) == {"singer", "song"}

    def test_unknown_database_is_404(self, client: TestClient) -> None:
        assert client.get("/databases/nope/schema").status_code == 404

    def test_list_databases_on_missing_root(self, tmp_path: Path) -> None:
        assert list_databases(tmp_path / "nothing") == []


class TestQuery:
    def test_returns_sql_and_rows(self, client: TestClient) -> None:
        body = client.post(
            "/query", json={"question": "How many singers?", "database": "music"}
        ).json()
        assert body["sql"] == "SELECT COUNT(*) FROM singer"
        assert body["outcome"] == "ok"
        assert body["rows"] == [[5]]
        assert body["columns"] == ["COUNT(*)"]

    def test_returns_attempt_history(self, db_root: Path) -> None:
        """The attempt history is the point of execution verification."""
        provider = FakeProvider(
            [
                "```sql\nSELECT * FROM no_such_table\n```",
                "```sql\nSELECT COUNT(*) FROM singer\n```",
            ]
        )
        app = create_app(db_root, provider, PipelineConfig(self_correction=True))
        body = (
            TestClient(app)
            .post("/query", json={"question": "How many singers?", "database": "music"})
            .json()
        )
        assert [a["outcome"] for a in body["attempts"]] == ["no_such_table", "ok"]
        assert "no such table" in body["attempts"][0]["error"].lower()

    def test_reports_tokens_and_model(self, client: TestClient) -> None:
        body = client.post(
            "/query", json={"question": "How many singers?", "database": "music"}
        ).json()
        assert body["prompt_tokens"] == 100
        assert body["model"] == "fake-model"

    def test_evidence_is_accepted(self, db_root: Path) -> None:
        provider = FakeProvider("```sql\nSELECT COUNT(*) FROM singer\n```")
        app = create_app(db_root, provider)
        TestClient(app).post(
            "/query",
            json={"question": "How many?", "database": "music", "evidence": "a hint"},
        )
        assert "a hint" in provider.prompts[0]

    def test_unknown_database_is_404(self, client: TestClient) -> None:
        response = client.post("/query", json={"question": "anything", "database": "ghost"})
        assert response.status_code == 404

    def test_empty_question_is_rejected(self, client: TestClient) -> None:
        response = client.post("/query", json={"question": "", "database": "music"})
        assert response.status_code == 422

    def test_model_returning_no_sql(self, db_root: Path) -> None:
        app = create_app(db_root, FakeProvider("I cannot answer that."))
        body = TestClient(app).post("/query", json={"question": "???", "database": "music"}).json()
        assert body["sql"] == ""
        assert body["outcome"] == "no_sql_returned"
        assert body["rows"] == []


class TestApiCannotBypassSafety:
    """There is no raw-SQL endpoint, and generated writes are still refused."""

    def test_write_attempt_is_refused(self, db_root: Path) -> None:
        app = create_app(db_root, FakeProvider("```sql\nDELETE FROM singer\n```"))
        body = (
            TestClient(app)
            .post("/query", json={"question": "delete everything", "database": "music"})
            .json()
        )
        assert body["attempts"][0]["outcome"] == "rejected_not_select"
        assert body["outcome"] == "rejected_not_select"
        assert body["rows"] == []

    def test_database_is_unchanged_after_a_write_attempt(self, db_root: Path) -> None:
        import sqlite3

        app = create_app(db_root, FakeProvider("```sql\nDELETE FROM singer\n```"))
        TestClient(app).post("/query", json={"question": "delete everything", "database": "music"})
        conn = sqlite3.connect(db_root / "music" / "music.sqlite")
        assert conn.execute("SELECT COUNT(*) FROM singer").fetchone() == (5,)
        conn.close()

    @pytest.mark.parametrize(
        "name", ["../etc/passwd", "..", "/etc/passwd", "music/../../x", ".hidden"]
    )
    def test_path_traversal_is_refused(self, client: TestClient, name: str) -> None:
        """The database name arrives from the network and is treated as hostile."""
        response = client.post("/query", json={"question": "q", "database": name})
        assert response.status_code in (400, 404, 422)

    def test_no_raw_sql_endpoint_exists(self, client: TestClient) -> None:
        paths = set(client.get("/openapi.json").json()["paths"])
        assert paths == {"/health", "/databases", "/databases/{database}/schema", "/query"}
