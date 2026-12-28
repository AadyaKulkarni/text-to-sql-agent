# 0006 - The fixed 200-question subset

**Status:** accepted, Phase 1
**Code:** `src/t2sql/subset.py`
**Tests:** `tests/test_subset.py`

## Why did you do it that way?

Every Phase 3 ablation is measured on the **same** questions. Measuring
schema linking on one sample and few-shot retrieval on another makes the two
numbers incomparable, and the whole point of the ablation table is comparison.

**Size 200, seed 20261228, both recorded in the manifest.** 200 of BIRD
Mini-Dev's 500 is enough to see an ablation's effect while keeping a run cheap
enough to repeat perhaps a dozen times on no budget. The full split is reserved
for one final run, so the subset number and the full-split number are never
conflated - the README must label every figure with which it came from.

### Stratified by difficulty

BIRD labels each question `simple`, `moderate` or `challenging`. The subset is
sampled **within each stratum**, in proportion to the full split, using
largest-remainder allocation so the parts sum to exactly 200.

An unstratified random 200 can easily draw too few challenging questions, and
since that tier is where accuracy differences concentrate, the subset accuracy
would then be a biased estimate of the full-split number - biased by an amount
that changes from seed to seed. Stratifying removes that particular source of
variance for free. Spider has no difficulty labels, so selection falls back to
uniform sampling there.

### Sorted before sampling

Questions are sorted by `question_id` before the sample is drawn, so the subset
does not depend on the order the loader happened to return. Pinned by
`test_independent_of_input_order`, which samples from a reversed list and
asserts the same selection.

### Fingerprints

The manifest stores a SHA-256 fingerprint of `(question_id, gold_sql)` pairs for
both the full split and the subset. If the benchmark is re-downloaded and any
gold query has changed, the fingerprint moves - which is the warning you want
*before* comparing a new number against an older one. `apply_manifest` fails
loudly if a recorded question ID is missing from the loaded dataset, rather
than silently evaluating a smaller set.

## What is committed

The manifest holds question **IDs**, counts and fingerprints - not question text
and not SQL. See decision 0004 for the CC BY-SA share-alike reasoning.
