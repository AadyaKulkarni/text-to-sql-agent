# 0010 - The README's numbers are generated, not written

**Status:** accepted, Phase 5
**Code:** `src/t2sql/report.py`, `scripts/build_report.py`
**Tests:** `tests/test_report.py`

## Why did you do it that way?

The project's first honesty rule is "never invent or estimate a benchmark
number". A rule that depends on remembering to follow it will eventually be
broken - most likely at the worst moment, when a number is needed for a
deadline and a run has not finished.

So the rule is enforced mechanically. The ablation table and the "where it
fails" section live between generated markers in the README:

```
<!-- BEGIN GENERATED: ablation -->
<!-- END GENERATED: ablation -->
```

`scripts/build_report.py` regenerates them from `runs/*/report.json` and
`runs/*/results.jsonl`. `scripts/build_report.py --check` regenerates and exits
non-zero if the README differs, and **CI runs the check**. A figure typed into
the README by hand fails the build.

This also means the two tables cannot drift apart from each other or from the
runs, and that deleting a run's directory removes its row rather than leaving a
number with nothing behind it.

## Consequences that fell out of it

- **Rows are ordered by build order, not by score.** The table documents a
  sequence of changes, and sorting by accuracy would hide which change caused
  what. Pinned by `test_rows_follow_build_order_not_score`.
- **Regressions render normally.** There is no code path that drops or softens a
  row whose delta is negative; `test_regression_is_shown_not_hidden` asserts a
  `-5.0 pp` delta appears. Honesty about failed improvements is a property of
  the generator rather than of the author's discipline.
- **Scope is printed on every row.** Subset and full-split numbers are never
  confusable, which was one of the project's explicit requirements.
- **Harness faults surface as a warning in the table itself**, not only in the
  run summary, so a table built from runs with `gold_failed` or `provider_error`
  questions says so where the numbers are read.
- **With no runs, the table says "not yet measured"** rather than showing
  plausible placeholder figures. That is the state this repository is in now.

## The one thing it cannot do

It cannot tell whether the runs themselves are sound - whether the right model
ran, or whether the gold SQL was clean. That is what
`scripts/verify_harness.py` and the gold check in `scripts/prepare_dataset.py`
are for. This decision only guarantees that what the README claims matches what
the runs recorded.
