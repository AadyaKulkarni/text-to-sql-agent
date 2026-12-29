"""On-disk cache of model responses.

On a zero budget this is what makes the project workable: re-running an
ablation after a bug fix in the harness costs nothing, so there is never a
financial reason to avoid re-measuring.

## The measurement trap

A naive cache reports a cache hit as taking ~0 seconds. Re-run an evaluation
and the latency percentiles collapse to zero - a reported metric silently
becomes a lie about a system nobody ran.

So the cache stores the *original* latency alongside the response and replays
it. A cached run reports the latency the real call took when it was made.
`LLMResponse.cached` marks it, the run report records how many responses were
served from cache, and any run with cache hits is labelled as such, because a
replayed latency is a record of an earlier measurement rather than a fresh one.

Token counts are replayed unchanged: the tokens were genuinely consumed, and
the token cost of a configuration is a property of that configuration.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path

from t2sql.providers.base import LLMProvider, LLMResponse

_SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    key              TEXT PRIMARY KEY,
    provider         TEXT NOT NULL,
    model            TEXT NOT NULL,
    text             TEXT NOT NULL,
    prompt_tokens    INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    latency_seconds  REAL NOT NULL,
    created_at       TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def cache_key(
    provider: str,
    model: str,
    prompt: str,
    system: str | None,
    max_tokens: int,
    temperature: float,
) -> str:
    """Hash of everything that can change a response.

    Any of these differing must miss the cache, or an ablation would silently
    read another configuration's answer.
    """
    payload = json.dumps(
        {
            "provider": provider,
            "model": model,
            "prompt": prompt,
            "system": system,
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class CachingProvider:
    """Wraps a provider with a persistent response cache.

    Only deterministic requests are cached. At temperature > 0 the model is
    being asked for variety, and replaying one sample as if it were a fresh
    draw would misrepresent the system.
    """

    def __init__(
        self,
        inner: LLMProvider,
        cache_path: Path | str,
        *,
        enabled: bool = True,
    ) -> None:
        self._inner = inner
        self._path = Path(cache_path)
        self._enabled = enabled
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

        if self._enabled:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as conn:
                conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        # The cache is ours and must be writable - unrelated to the read-only
        # connections used for benchmark databases.
        return sqlite3.connect(self._path, timeout=30.0)

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> LLMResponse:
        cacheable = self._enabled and temperature == 0.0
        key = ""
        if cacheable:
            key = cache_key(
                self._inner.name, self._inner.model, prompt, system, max_tokens, temperature
            )
            cached = self._lookup(key)
            if cached is not None:
                with self._lock:
                    self.hits += 1
                return cached

        response = self._inner.complete(
            prompt, system=system, max_tokens=max_tokens, temperature=temperature
        )
        with self._lock:
            self.misses += 1
        if cacheable:
            self._store(key, response)
        return response

    def _lookup(self, key: str) -> LLMResponse | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT text, prompt_tokens, completion_tokens, latency_seconds, model "
                "FROM responses WHERE key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        text, prompt_tokens, completion_tokens, latency, model = row
        return LLMResponse(
            text=text,
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
            model=str(model),
            # Replay the original latency, not zero. See the module docstring.
            latency_seconds=float(latency),
            cached=True,
        )

    def _store(self, key: str, response: LLMResponse) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO responses "
                "(key, provider, model, text, prompt_tokens, completion_tokens, latency_seconds) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    self._inner.name,
                    response.model,
                    response.text,
                    response.prompt_tokens,
                    response.completion_tokens,
                    response.latency_seconds,
                ),
            )
