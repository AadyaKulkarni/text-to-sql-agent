"""The HTTP clients, against the response shapes the real APIs document.

These never touch the network: `urllib.request.urlopen` is stubbed. They exist
because a wrong field name in a payload or response is invisible until the
first real run, and on a local model that first run is an hour of GPU time -
while on a hosted one it costs money to discover.
"""

from __future__ import annotations

import io
import json
import urllib.error
from collections.abc import Callable
from typing import Any

import pytest

from t2sql.providers._http import post_json
from t2sql.providers.anthropic import AnthropicProvider
from t2sql.providers.base import ProviderError, ProviderUnavailableError
from t2sql.providers.ollama import OllamaProvider


class FakeHTTPResponse(io.BytesIO):
    """Minimal stand-in for the object urlopen returns."""

    def __enter__(self) -> FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def stub_urlopen(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[Any], Any],
    *,
    module: str = "t2sql.providers._http",
) -> list[dict[str, Any]]:
    """Replace urlopen and record the request bodies that were sent."""
    sent: list[dict[str, Any]] = []

    def fake_urlopen(request: Any, timeout: float = 0) -> Any:  # noqa: ARG001
        sent.append(
            {
                "url": request.full_url,
                "headers": {k.lower(): v for k, v in request.headers.items()},
                "body": json.loads(request.data.decode("utf-8")),
            }
        )
        return handler(request)

    monkeypatch.setattr(f"{module}.urllib.request.urlopen", fake_urlopen)
    return sent


def json_response(payload: dict[str, Any]) -> Callable[[Any], Any]:
    return lambda _request: FakeHTTPResponse(json.dumps(payload).encode("utf-8"))


# Shapes taken from each provider's documented response.
OLLAMA_OK = {
    "model": "qwen2.5-coder:7b",
    "message": {"role": "assistant", "content": "```sql\nSELECT 1\n```"},
    "done": True,
    "prompt_eval_count": 842,
    "eval_count": 17,
}

ANTHROPIC_OK = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-4-5",
    "content": [{"type": "text", "text": "```sql\nSELECT 1\n```"}],
    "usage": {"input_tokens": 842, "output_tokens": 17},
}


class TestOllama:
    def test_parses_a_documented_response(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stub_urlopen(monkeypatch, json_response(OLLAMA_OK))
        response = OllamaProvider("qwen2.5-coder:7b").complete("hi")
        assert response.text == "```sql\nSELECT 1\n```"
        assert response.prompt_tokens == 842
        assert response.completion_tokens == 17

    def test_posts_to_the_chat_endpoint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent = stub_urlopen(monkeypatch, json_response(OLLAMA_OK))
        OllamaProvider("m", host="http://localhost:11434").complete("hi")
        assert sent[0]["url"] == "http://localhost:11434/api/chat"

    def test_sends_system_and_user_messages(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent = stub_urlopen(monkeypatch, json_response(OLLAMA_OK))
        OllamaProvider("m").complete("the question", system="the rules")
        messages = sent[0]["body"]["messages"]
        assert messages == [
            {"role": "system", "content": "the rules"},
            {"role": "user", "content": "the question"},
        ]

    def test_omits_system_when_not_given(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent = stub_urlopen(monkeypatch, json_response(OLLAMA_OK))
        OllamaProvider("m").complete("q")
        assert [m["role"] for m in sent[0]["body"]["messages"]] == ["user"]

    def test_requests_deterministic_decoding(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A re-run of the same configuration must reproduce the same number."""
        sent = stub_urlopen(monkeypatch, json_response(OLLAMA_OK))
        OllamaProvider("m").complete("q", temperature=0.0)
        options = sent[0]["body"]["options"]
        assert options["temperature"] == 0.0
        assert options["seed"] == 0
        assert sent[0]["body"]["stream"] is False

    def test_passes_max_tokens_as_num_predict(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent = stub_urlopen(monkeypatch, json_response(OLLAMA_OK))
        OllamaProvider("m").complete("q", max_tokens=256)
        assert sent[0]["body"]["options"]["num_predict"] == 256

    def test_trailing_slash_in_host_is_handled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent = stub_urlopen(monkeypatch, json_response(OLLAMA_OK))
        OllamaProvider("m", host="http://localhost:11434/").complete("q")
        assert sent[0]["url"] == "http://localhost:11434/api/chat"

    def test_missing_tokens_default_to_zero_not_an_estimate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub_urlopen(monkeypatch, json_response({"message": {"content": "SELECT 1"}}))
        response = OllamaProvider("m").complete("q")
        assert (response.prompt_tokens, response.completion_tokens) == (0, 0)

    def test_unexpected_shape_names_the_likely_cause(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Ollama returns an error object when the model is not pulled."""
        stub_urlopen(monkeypatch, json_response({"error": "model 'x' not found"}))
        with pytest.raises(ProviderError, match="ollama pull"):
            OllamaProvider("x").complete("q")

    def test_server_not_running_is_distinguishable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def refuse(_request: Any) -> Any:
            raise urllib.error.URLError("Connection refused")

        stub_urlopen(monkeypatch, refuse)
        with pytest.raises(ProviderUnavailableError, match="could not reach"):
            OllamaProvider("m").complete("q")


class TestAnthropic:
    def test_parses_a_documented_response(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stub_urlopen(monkeypatch, json_response(ANTHROPIC_OK))
        provider = AnthropicProvider("claude-haiku-4-5", api_key="k")
        response = provider.complete("hi")
        assert response.text == "```sql\nSELECT 1\n```"
        assert response.prompt_tokens == 842
        assert response.completion_tokens == 17

    def test_sends_required_headers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent = stub_urlopen(monkeypatch, json_response(ANTHROPIC_OK))
        AnthropicProvider("m", api_key="secret").complete("q")
        headers = sent[0]["headers"]
        assert headers["x-api-key"] == "secret"
        assert headers["anthropic-version"] == "2023-06-01"

    def test_system_goes_in_its_own_field_not_the_messages(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The Messages API takes a top-level `system`, unlike Ollama's chat API."""
        sent = stub_urlopen(monkeypatch, json_response(ANTHROPIC_OK))
        AnthropicProvider("m", api_key="k").complete("q", system="rules")
        assert sent[0]["body"]["system"] == "rules"
        assert sent[0]["body"]["messages"] == [{"role": "user", "content": "q"}]

    def test_concatenates_multiple_text_blocks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        payload = {
            **ANTHROPIC_OK,
            "content": [
                {"type": "text", "text": "SELECT "},
                {"type": "text", "text": "1"},
            ],
        }
        stub_urlopen(monkeypatch, json_response(payload))
        assert AnthropicProvider("m", api_key="k").complete("q").text == "SELECT 1"

    def test_ignores_non_text_blocks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        payload = {
            **ANTHROPIC_OK,
            "content": [
                {"type": "thinking", "thinking": "hmm"},
                {"type": "text", "text": "SELECT 1"},
            ],
        }
        stub_urlopen(monkeypatch, json_response(payload))
        assert AnthropicProvider("m", api_key="k").complete("q").text == "SELECT 1"

    def test_missing_key_fails_with_a_useful_message(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        with pytest.raises(ProviderError, match="ollama"):
            AnthropicProvider("m")

    def test_empty_content_is_an_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stub_urlopen(monkeypatch, json_response({**ANTHROPIC_OK, "content": []}))
        with pytest.raises(ProviderError, match="unexpected response shape"):
            AnthropicProvider("m", api_key="k").complete("q")


class TestRetries:
    def _http_error(self, code: int) -> Callable[[Any], Any]:
        def raise_it(_request: Any) -> Any:
            raise urllib.error.HTTPError("http://x", code, "err", {}, io.BytesIO(b'{"error":"x"}'))

        return raise_it

    @pytest.mark.parametrize("code", [400, 401, 403, 404, 422])
    def test_client_errors_are_not_retried(
        self, monkeypatch: pytest.MonkeyPatch, code: int
    ) -> None:
        """A bad key or malformed request will not fix itself, and on a paid
        provider retrying it costs money for nothing."""
        attempts = 0

        def count_and_fail(request: Any) -> Any:
            nonlocal attempts
            attempts += 1
            return self._http_error(code)(request)

        stub_urlopen(monkeypatch, count_and_fail)
        with pytest.raises(ProviderError):
            post_json("http://x", {}, max_attempts=3, backoff_base=0.0)
        assert attempts == 1

    @pytest.mark.parametrize("code", [429, 500, 502, 503])
    def test_transient_errors_are_retried(self, monkeypatch: pytest.MonkeyPatch, code: int) -> None:
        attempts = 0

        def count_and_fail(request: Any) -> Any:
            nonlocal attempts
            attempts += 1
            return self._http_error(code)(request)

        stub_urlopen(monkeypatch, count_and_fail)
        with pytest.raises(ProviderError):
            post_json("http://x", {}, max_attempts=3, backoff_base=0.0)
        assert attempts == 3

    def test_succeeds_after_a_transient_failure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        attempts = 0

        def flaky(request: Any) -> Any:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return self._http_error(503)(request)
            return json_response({"ok": True})(request)

        stub_urlopen(monkeypatch, flaky)
        assert post_json("http://x", {}, max_attempts=3, backoff_base=0.0) == {"ok": True}

    def test_unreachable_host_is_not_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Nothing is listening; retrying will not change that."""
        attempts = 0

        def refuse(_request: Any) -> Any:
            nonlocal attempts
            attempts += 1
            raise urllib.error.URLError("Connection refused")

        stub_urlopen(monkeypatch, refuse)
        with pytest.raises(ProviderUnavailableError):
            post_json("http://x", {}, max_attempts=3, backoff_base=0.0)
        assert attempts == 1

    def test_invalid_json_is_reported_clearly(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stub_urlopen(monkeypatch, lambda _r: FakeHTTPResponse(b"not json at all"))
        with pytest.raises(ProviderError, match="invalid JSON"):
            post_json("http://x", {}, max_attempts=1)
