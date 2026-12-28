# 0001 - How two result sets are compared

**Status:** accepted, Phase 1
**Code:** `src/t2sql/compare.py`, tests in `tests/test_compare.py`

## Why did you do it that way?

Execution accuracy is "did the predicted SQL return the same thing as the gold
SQL". Five sub-decisions hide inside "the same thing", and each one moves the
headline number. Reporting an accuracy figure without stating them is close to
meaningless, so they are stated here, enforced in one module, and recorded in
every run's `report.json` under `config.comparison`.

### 1. Row order - significant only when the gold query has `ORDER BY`

A question like "list the singers" has no correct order, so requiring one would
fail correct answers. A question like "list singers from oldest to youngest"
has the order as part of the answer, so ignoring it would pass wrong answers.

Order sensitivity is therefore derived per question from the gold SQL, by
checking for a **top-level** `ORDER BY` (`safety.has_order_by`). An `ORDER BY`
inside a CTE or subquery does not count: SQL does not guarantee that an inner
sort survives into the outer result, so a query whose outer block has no
`ORDER BY` has an unordered result regardless of what its subqueries did.

### 2. Duplicate rows - significant

Compared as multisets, not sets. `SELECT title` and `SELECT DISTINCT title` are
different questions with different answers, and a set comparison scores them as
identical. Implemented by sorting both sides on a canonical key and comparing
position by position, which preserves duplicate counts.

This is stricter than some published evaluators that compare `set(rows)`. The
difference matters: a set comparison inflates accuracy on every question where
the model forgot or wrongly added `DISTINCT`.

### 3. Column names ignored, column order significant by default

Column *names* are arbitrary - `COUNT(*)`, `total`, `n` are all reasonable
labels for the same value - so names are never compared.

Column *order* is compared positionally by default. This matches BIRD's
official evaluator. Spider's official evaluator is more permissive: it searches
column permutations for a match, so `SELECT name, age` and `SELECT age, name`
both pass.

Both behaviours are available. `ComparisonConfig.allow_column_permutation`
turns on permutation matching, bounded at 7 columns and 1000 rows because the
search is factorial in column count. It is **off** by default, so the default
numbers are a lower bound rather than a flattering one. Whichever setting a run
used is recorded with that run, and any comparison between our number and a
published leaderboard number must state the setting.

### 4. NULL equals NULL

SQL's own three-valued logic says `NULL = NULL` is unknown. That rule is about
evaluating predicates inside a query, not about comparing two result sets after
the fact. Two queries that both return a NULL in the same cell have returned
the same thing, so here `NULL == NULL` and `NULL != 0` and `NULL != ''`.

### 5. Floats compared with a relative tolerance of 1e-9

Tolerance exists for one reason: two *equivalent* computations can differ in
their last bits. `AVG(x)` and `SUM(x)/COUNT(x)` are the same quantity and
differ by a few ULPs, around 1e-16 relative. A tolerance of 1e-9 absorbs that
with eleven orders of magnitude to spare.

It was originally 1e-6, and a test caught the problem: at 1e-6 relative, a
monetary value of 1,250,000 treats anything within +/-1.25 as equal, so two
genuinely different sales figures score as a match. That is a silent accuracy
inflation of exactly the kind this project is supposed to avoid. The test
`test_real_difference_is_not_equal` now pins the tighter value.

Integers and floats of the same value compare equal (`3 == 3.0`), because
SQLite's dynamic typing makes the distinction an artefact of how the query was
written. Numeric strings do **not** equal numbers (`'3' != 3`): a query that
returns text where the gold returns a number has returned a different thing.
`NaN == NaN`, since both mean "not a number" and failing them against each
other would be noise.

## The honest limitation

The failure bucket `scalar_mismatch` is labelled "likely wrong aggregate" and
that label is a **heuristic, not a proof**. A wrong aggregate cannot be
detected from a database error, because a wrong aggregate is valid SQL that
runs fine. What is actually observable is "both sides returned exactly one
number and the numbers differ", which is usually a wrong aggregate or a wrong
filter, and occasionally something else. The README and any write-up must
describe this bucket that way rather than claiming aggregate detection.
