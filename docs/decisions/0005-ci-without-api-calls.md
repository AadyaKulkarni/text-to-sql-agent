# 0005 - CI that proves the harness without calling a model

**Status:** accepted, Phase 1
**Code:** `.github/workflows/ci.yml`, `src/t2sql/synthetic.py`

## Why did you do it that way?

CI must not call an LLM API. Two reasons, and the second is the real one:

1. **Cost.** A paid call on every push to a portfolio repo is a standing bill
   for no benefit.
2. **Determinism.** A test whose result depends on a model's output is not a
   test - it fails for reasons unrelated to the commit, and a flaky CI badge is
   worse than none.

But "don't call the API" cannot mean "don't test the harness", because the
harness is the part that decides every number.

The resolution is `src/t2sql/synthetic.py`: a small benchmark - two databases,
15 questions - in the **real BIRD on-disk layout**. Because it matches the real
layout, CI exercises the actual loader rather than a mock, which is where a
whole class of bugs would otherwise hide until the first real run.

The questions are chosen to cover each comparison rule from decision 0001 at
least once: `ORDER BY`, duplicate rows, `DISTINCT`, NULL handling, float
aggregates (`AVG` over a column containing NULL), multi-column output, joins,
`GROUP BY`, and a query whose correct answer is the empty set.

CI then runs `scripts/verify_harness.py`, which asserts two properties:

- feeding the gold SQL back as the prediction scores **100%**;
- known-wrong predictions score **0%** *and* land in the right failure bucket.

The second is the one that is easy to forget. A harness that scores gold SQL at
100% but also scores wrong answers as correct is worse than no harness, because
it produces confident wrong numbers. Wrong tables, wrong aggregates, reversed
`ORDER BY`, attempted writes, statement batches and predictor crashes are each
asserted to produce their specific outcome.

## What this does not prove

It does not prove the gold SQL in the real BIRD split runs cleanly under these
comparison rules. Published splits do contain gold queries that fail or that do
not reproduce their own result under strict comparison. That check needs the
real data and is run by `scripts/prepare_dataset.py`, which executes every gold
query in the downloaded split and reports any that do not score as correct.

Those two checks answer different questions - "is the comparison logic right?"
and "is this particular download clean?" - and the second cannot run in CI
because CI has no dataset. Any gold query that must be excluded has to be
recorded as an explicit, counted exclusion, never silently dropped and never
left to count as a model failure.
