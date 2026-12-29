"""Provider interface, caching and the fake used by every other test."""

from __future__ import annotations

from pathlib import Path

import pytest

from t2sql.providers import CachingProvider, FakeProvider, build_provider
from t2sql.providers.base import LLMProvider, ProviderError


class TestFakeProvider:
    def test_constant_response(self) -> None:
        p = FakeProvider("SELECT 1")
        assert p.complete("anything").text == "SELECT 1"

    def test_scripted_sequence(self) -> None:
        p = FakeProvider(["first", "second", "third"])
        assert [p.complete("x").text for _ in range(3)] == ["first", "second", "third"]

    def test_sequence_repeats_last(self) -> None:
        p = FakeProvider(["only"])
        assert p.complete("x").text == "only"
        assert p.complete("x").text == "only"

    def test_callable_response(self) -> None:
        p = FakeProvider(lambda prompt: f"saw:{len(prompt)}")
        assert p.complete("abc").text == "saw:3"

    def test_records_prompts(self) -> None:
        p = FakeProvider()
        p.complete("question one", system="sys")
        assert p.prompts == ["question one"]
        assert p.systems == ["sys"]

    def test_can_be_made_to_fail(self) -> None:
        p = FakeProvider(fail_after=1)
        p.complete("ok")
        with pytest.raises(ProviderError):
            p.complete("boom")

    def test_satisfies_the_protocol(self) -> None:
        assert isinstance(FakeProvider(), LLMProvider)


class TestCaching:
    def test_second_identical_call_is_a_hit(self, tmp_path: Path) -> None:
        inner = FakeProvider("SELECT 1")
        cache = CachingProvider(inner, tmp_path / "c.sqlite")
        cache.complete("q")
        cache.complete("q")
        assert inner.call_count == 1
        assert (cache.hits, cache.misses) == (1, 1)

    def test_hit_is_marked_as_cached(self, tmp_path: Path) -> None:
        cache = CachingProvider(FakeProvider(), tmp_path / "c.sqlite")
        assert cache.complete("q").cached is False
        assert cache.complete("q").cached is True

    def test_original_latency_is_replayed_not_zero(self, tmp_path: Path) -> None:
        """The measurement trap: a cache that reports 0s destroys the latency
        percentiles on any re-run."""

        class SlowProvider(FakeProvider):
            def complete(self, prompt, *, system=None, max_tokens=512, temperature=0.0):  # type: ignore[no-untyped-def]
                response = super().complete(
                    prompt, system=system, max_tokens=max_tokens, temperature=temperature
                )
                return type(response)(
                    text=response.text,
                    prompt_tokens=response.prompt_tokens,
                    completion_tokens=response.completion_tokens,
                    model=response.model,
                    latency_seconds=2.5,
                )

        cache = CachingProvider(SlowProvider(), tmp_path / "c.sqlite")
        first = cache.complete("q")
        second = cache.complete("q")
        assert first.latency_seconds == 2.5
        assert second.latency_seconds == 2.5, "cached latency must replay, not collapse to 0"

    def test_tokens_are_replayed(self, tmp_path: Path) -> None:
        cache = CachingProvider(
            FakeProvider(prompt_tokens=321, completion_tokens=21), tmp_path / "c.sqlite"
        )
        cache.complete("q")
        hit = cache.complete("q")
        assert (hit.prompt_tokens, hit.completion_tokens) == (321, 21)

    @pytest.mark.parametrize(
        ("kwargs_a", "kwargs_b"),
        [
            ({"system": "a"}, {"system": "b"}),
            ({"max_tokens": 100}, {"max_tokens": 200}),
        ],
    )
    def test_different_parameters_miss(
        self, tmp_path: Path, kwargs_a: dict, kwargs_b: dict
    ) -> None:
        """An ablation must never read another configuration's answer."""
        inner = FakeProvider()
        cache = CachingProvider(inner, tmp_path / "c.sqlite")
        cache.complete("q", **kwargs_a)
        cache.complete("q", **kwargs_b)
        assert inner.call_count == 2

    def test_different_prompt_misses(self, tmp_path: Path) -> None:
        inner = FakeProvider()
        cache = CachingProvider(inner, tmp_path / "c.sqlite")
        cache.complete("one")
        cache.complete("two")
        assert inner.call_count == 2

    def test_nondeterministic_requests_are_not_cached(self, tmp_path: Path) -> None:
        """At temperature > 0 the caller wants variety; replaying one sample
        would misrepresent the system."""
        inner = FakeProvider()
        cache = CachingProvider(inner, tmp_path / "c.sqlite")
        cache.complete("q", temperature=0.7)
        cache.complete("q", temperature=0.7)
        assert inner.call_count == 2

    def test_cache_persists_across_instances(self, tmp_path: Path) -> None:
        path = tmp_path / "c.sqlite"
        CachingProvider(FakeProvider("SELECT 1"), path).complete("q")
        inner = FakeProvider("SELECT 2")
        second = CachingProvider(inner, path)
        assert second.complete("q").text == "SELECT 1"
        assert inner.call_count == 0

    def test_disabled_cache_always_calls_through(self, tmp_path: Path) -> None:
        inner = FakeProvider()
        cache = CachingProvider(inner, tmp_path / "c.sqlite", enabled=False)
        cache.complete("q")
        cache.complete("q")
        assert inner.call_count == 2


class TestRegistry:
    def test_builds_fake(self) -> None:
        assert build_provider("fake/SELECT 9").complete("x").text == "SELECT 9"

    def test_unknown_backend(self) -> None:
        with pytest.raises(ProviderError, match="unknown provider backend"):
            build_provider("nope/model")

    def test_splits_on_first_slash_only(self) -> None:
        """Model names contain colons and slashes."""
        p = build_provider("fake/library/model:7b")
        assert p.complete("x").text == "library/model:7b"

    def test_wraps_in_cache_when_path_given(self, tmp_path: Path) -> None:
        p = build_provider("fake", cache_path=tmp_path / "c.sqlite")
        assert isinstance(p, CachingProvider)
