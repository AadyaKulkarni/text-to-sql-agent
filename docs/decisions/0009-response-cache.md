# 0009 - Caching model responses without corrupting the latency metric

**Status:** accepted, Phase 2
**Code:** `src/t2sql/providers/cache.py`
**Tests:** `tests/test_providers.py::TestCaching`

## Why did you do it that way?

On a zero budget, re-running an evaluation has to be free, or there is a
financial incentive not to re-measure after fixing a bug in the harness - which
is precisely when re-measuring matters most. The cache removes that incentive.

## The trap

A naive cache returns a hit immediately and reports it as taking roughly zero
seconds. Re-run an evaluation and the p50/p95 latency columns collapse towards
zero. Latency is a **reported metric** in this project, so the table would then
describe a system nobody has ever run.

The cache therefore stores the latency of the original call and replays it.
A cached run reports the latency the real call took when it was made.

Three further consequences, all deliberate:

- `LLMResponse.cached` marks replayed responses, and the CLI prints the cache
  hit rate at the end of any run that used it. A run served largely from cache
  is replaying earlier measurements, and the person reading the number should
  know that.
- **Token counts are replayed unchanged.** The tokens were genuinely consumed on
  the first call, and the token cost of a configuration is a property of that
  configuration, not of whether this particular run happened to hit a cache.
- **Nothing generated at `temperature > 0` is cached.** Above zero the caller is
  asking for variety; replaying one sample as though it were a fresh draw would
  misrepresent the system. Pinned by
  `test_nondeterministic_requests_are_not_cached`.

## Cache key

SHA-256 of provider, model, prompt, system prompt, `max_tokens` and
`temperature`. All six, because an ablation differing in any of them must miss
the cache - otherwise one configuration would silently read another's answer,
which is the worst failure this cache could have. Four tests cover the misses.

## Storage

SQLite, in `runs/.cache/`, gitignored. One file, no server, survives restarts,
and concurrent readers are already handled. This is a plain writable connection
and has nothing to do with the read-only connections used for benchmark
databases - a distinction worth stating, since "the project uses a read-only
SQLite connection" is true of the data path and not of the cache.
