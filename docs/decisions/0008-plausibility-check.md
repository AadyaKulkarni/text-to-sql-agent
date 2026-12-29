# 0008 - The result plausibility check, and why it may not help

**Status:** accepted with reservations, Phase 3
**Code:** `src/t2sql/plausibility.py`
**Tests:** `tests/test_plausibility.py`

## Why did you do it that way?

This is the weakest of the four improvements and the write-up says so plainly.
It is a set of heuristics over a result set, with no access to the right
answer. Every one of them can fire on a correct query.

The clearest case is the empty result. "Which singers are over 100 years old"
may correctly return nothing. An empty result is weak evidence of a mistake,
not proof of one.

So the retry prompt is phrased to let the model keep its answer:

> If the query is correct and the result is genuinely right, output the same
> SQL again unchanged.

A prompt that demanded a different query would push the model off correct
answers, and the ablation would then measure the damage done by the prompt
rather than the value of the check.

## What is flagged

| Concern | Reasoning |
|---|---|
| `truncated` | More rows than the result cap almost always means a missing join condition. The most reliable signal here. |
| `empty_result` | No rows at all. Often a wrong filter; sometimes the right answer. |
| `null_aggregate` | A lone NULL. `COUNT` would return 0, so NULL usually means an aggregate over zero matching rows. |
| `zero_aggregate` | A lone 0. Legitimately the answer often enough that it is only a hint. |

Only the first matching concern is returned. A retry prompt can act on one
specific doubt far better than on a list of four.

## Retries are capped at one

Separately from the self-correction cap. A plausibility retry is speculative -
the query already ran - so spending several model calls chasing a result that
may well be correct is poor value, especially when the whole point of the
ablation is accuracy against token cost.

## Protecting a working query

If the plausibility retry returns SQL that fails to execute while the original
ran cleanly, the pipeline returns the original. The agent verifies candidates
by executing them; handing back one it has just watched fail would be throwing
away its own evidence. Pinned by
`test_a_broken_retry_does_not_lose_a_working_query`.

## The prediction

This step will probably show little gain and may show a regression. **That
result gets recorded either way.** An ablation table where every row improves on
the one above it is either luck or dishonesty, and a row that says "this did
not work, here is the number" is more credible than four rows that all help.
