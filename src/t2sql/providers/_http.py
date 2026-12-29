"""Minimal JSON-over-HTTP helper with bounded retries.

Shared by the provider backends. Retries only on failures that are plausibly
transient (connection errors, 429, 5xx); a 400 or 401 is a bug or a bad key and
retrying it just wastes time and, on a paid provider, money.
"""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from typing import Any

from t2sql.providers.base import ProviderError, ProviderUnavailableError

RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
    max_attempts: int = 3,
    backoff_base: float = 0.75,
) -> dict[str, Any]:
    """POST `payload` as JSON and return the decoded response.

    Raises:
        ProviderUnavailableError: the host could not be reached.
        ProviderError: non-retryable status, or retries exhausted.
    """
    body = json.dumps(payload).encode("utf-8")
    all_headers = {"Content-Type": "application/json", **(headers or {})}
    last_error: str = "no attempt made"

    for attempt in range(1, max_attempts + 1):
        request = urllib.request.Request(url, data=body, headers=all_headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8")
            decoded: dict[str, Any] = json.loads(raw)
            return decoded
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:400]
            last_error = f"HTTP {e.code}: {detail}"
            if e.code not in RETRYABLE_STATUS:
                raise ProviderError(f"{url} returned {last_error}") from e
        except urllib.error.URLError as e:
            # No server listening, DNS failure, refused connection.
            raise ProviderUnavailableError(f"could not reach {url}: {e.reason}") from e
        except TimeoutError as e:
            last_error = f"timed out after {timeout}s"
            if attempt == max_attempts:
                raise ProviderError(f"{url} {last_error}") from e
        except json.JSONDecodeError as e:
            raise ProviderError(f"{url} returned invalid JSON: {e}") from e

        if attempt < max_attempts:
            # Full jitter, so parallel workers do not retry in lockstep.
            # Not cryptographic: this only spreads retries out in time.
            delay = random.uniform(0, backoff_base * (2 ** (attempt - 1)))
            time.sleep(delay)

    raise ProviderError(f"{url} failed after {max_attempts} attempts: {last_error}")
