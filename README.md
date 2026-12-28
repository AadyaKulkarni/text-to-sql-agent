# text-to-sql-agent

A text-to-SQL agent with execution verification, built to be **measured** rather
than demonstrated: every figure in this README comes from a run that can be
reproduced with a command printed next to it.

> **Status: Phase 1 complete (evaluation harness). No accuracy numbers yet.**
> The harness, the safety layer and the comparison logic are built, tested and
> self-verifying. No model has been evaluated, so there is no accuracy figure to
> report and none is printed below. See [Status](#status) for exactly what is
> and is not done.

## Why the harness came first

Any agent can be made to look good by choosing how its output is judged. The
comparison rules decide every number this project reports, so they were built,
documented and tested before a single line of agent code - and before any
number existed that there might be a temptation to protect.

The harness is verified by feeding the gold SQL back in as the prediction: it
must score 100%. It is *also* verified against deliberately wrong predictions,
which must score 0% and land in the correct failure bucket. A harness that only
passes the first check can still produce confident wrong numbers.

```
$ python scripts/verify_harness.py
CHECK 1: gold SQL as prediction
execution accuracy: 100.0%  (15/15)
  PASS: gold SQL scores 100%

CHECK 2: known-wrong predictions are caught
  PASS: wrong table        accuracy  0.0%  outcomes=['no_such_table']
  PASS: wrong aggregate    accuracy  0.0%  outcomes=['result_mismatch', 'scalar_mismatch', 'shape_mismatch']
  PASS: write attempt      accuracy  0.0%  outcomes=['rejected_not_select']
  PASS: statement batch    accuracy  0.0%  outcomes=['rejected_not_select']
  PASS: predictor crash    accuracy  0.0%  outcomes=['provider_error']
  PASS: reversed ORDER BY       accuracy  0.0%  (2 ordered question(s))

HARNESS VERIFICATION PASSED
```

Those percentages are from the **synthetic** benchmark in
`src/t2sql/synthetic.py` (15 questions, 2 databases, real BIRD on-disk layout),
not from BIRD or Spider. They say the comparison logic is correct. They say
nothing about any model's accuracy.

## The agent cannot write to the database

Not "is instructed not to" - cannot. Three independent mechanisms sit between
model output and the data:

1. **Read-only connection.** `file:...?mode=ro` URI; SQLite refuses writes at
   the VFS level.
2. **SELECT-only parser.** Every statement is parsed; anything whose root is not
   a read, anything containing a write node anywhere in the tree including
   inside a CTE, and any input with more than one statement is rejected. Fails
   closed: unparseable input is refused, not passed through.
3. **`PRAGMA query_only = ON`.** Statement-level refusal even if the file were
   writable.

**Why a prompt instruction is not acceptable here:** telling a model "only
generate SELECT" is a request, not a control. It fails in three ordinary,
non-adversarial ways - the model misreads an ambiguous question; a
self-correction loop feeds an error back and the model "fixes" the query into
something destructive; or a future prompt edit silently drops the line. In a
self-correcting agent the model's own output is fed back to the model, so one
bad generation is enough. A control that depends on the component it is
protecting against is not a control. Full reasoning in
[decision 0002](docs/decisions/0002-read-only-enforcement.md).

This is proven, not asserted:
`tests/test_db.py::test_writes_fail_even_bypassing_the_parser` disables the
parser and fires `INSERT`/`UPDATE`/`DELETE`/`DROP`/`CREATE` straight at the
connection, and `test_database_is_unchanged_after_write_attempts` reopens the
file afterwards to confirm the data survived.

Queries also run under a 30-second timeout
([decision 0003](docs/decisions/0003-query-timeout.md)), so a cross join or a
runaway recursive CTE cannot stall an evaluation.

## How a result set is judged correct

Five rules, each of which moves the headline number. Stated here, enforced in
one module, and recorded in every run's `report.json`:

| Rule | Choice |
|---|---|
| Row order | Significant **only** when the gold query has a top-level `ORDER BY` |
| Duplicate rows | Significant - multiset comparison, not set |
| Column names | Ignored entirely |
| Column order | Positional by default (BIRD-style); permutation matching available via a flag (Spider-style) |
| NULL | `NULL == NULL`; `NULL != 0`; `NULL != ''` |
| Floats | Relative tolerance 1e-9; `3 == 3.0`; `'3' != 3`; `NaN == NaN` |

Two of these are deliberately **stricter** than some published evaluators, so
the numbers this project reports are a lower bound rather than a flattering
one. Duplicates are compared as multisets, where a set comparison would score
`SELECT title` and `SELECT DISTINCT title` as identical. Column order is
positional by default rather than permutation-matched.

The float tolerance started at 1e-6 and a test caught the problem: at 1e-6
relative, a value of 1,250,000 treats anything within ±1.25 as equal, so two
genuinely different figures would score as a match. Reasoning and the full
set of edge cases in
[decision 0001](docs/decisions/0001-result-comparison-rules.md).

## Failure taxonomy

The runner reports *why* each question failed, not just how many did. The
buckets separate three things that are easy to conflate:

| Kind | Outcomes |
|---|---|
| Safety refusal (never executed) | `rejected_not_select` |
| Could not run | `syntax_error`, `no_such_table`, `no_such_column`, `timeout`, `execution_error` |
| Ran, wrong answer | `shape_mismatch`, `scalar_mismatch`, `empty_result_mismatch`, `result_mismatch` |
| **Our fault, not the model's** | `gold_failed`, `provider_error` |

The last row matters: a question whose *own gold SQL* fails is a harness or
dataset problem. Those are counted separately and the run summary prints a
warning, so they can never be quietly absorbed into the model's error rate.

**One honest caveat on `scalar_mismatch`:** it is labelled "likely wrong
aggregate" and that is a heuristic, not a detection. A wrong aggregate is valid
SQL that runs fine, so it cannot be identified from a database error. What is
actually observable is "both sides returned one number and they differ", which
is usually a wrong aggregate or a wrong filter and occasionally something else.

## Ablation table

Empty by design. It is filled in only from real runs, one row per measured
configuration, each citing the command that produced it.

| Configuration | Execution accuracy | Mean tokens/q | p50 / p95 latency | Scope |
|---|---|---|---|---|
| Baseline (single call, full schema) | not yet measured | — | — | — |
| + schema linking | not yet measured | — | — | — |
| + few-shot retrieval (k=?) | not yet measured | — | — | — |
| + self-correction loop | not yet measured | — | — | — |
| + result plausibility check | not yet measured | — | — | — |

Every row will state whether it is the **200-question subset** or the **full
split**; the two are never mixed. Results worse than the baseline stay in the
table - an improvement that did not work is a finding.

## Running it

```bash
uv venv && uv pip install -e ".[dev,api]"

uv run pytest -q                        # 129 tests
uv run ruff check . && uv run mypy      # lint + strict types
uv run python scripts/verify_harness.py # prove the harness, no data needed
```

With a downloaded benchmark:

```bash
python scripts/prepare_dataset.py --where
# download and extract by hand, then:
python scripts/prepare_dataset.py --root data/bird_mini_dev --benchmark bird
#   -> validates the layout, runs EVERY gold query, writes subsets/bird_200.json

uv run t2sql-eval --root data/bird_mini_dev --subset subsets/bird_200.json \
    --predictor gold --output-dir runs/gold-check
```

CI runs lint, format, strict types, the test suite and the harness
verification on every push and pull request. **CI never calls an LLM API** -
see [decision 0005](docs/decisions/0005-ci-without-api-calls.md).

## Status

**Done (Phase 1)**

- Read-only enforcement, SELECT-only parser, per-query timeout, row cap
- Result comparison with all five rules documented and individually tested
- Failure taxonomy separating safety refusals, execution errors, semantic
  failures, and harness faults
- Runner producing execution accuracy, failure breakdown, mean prompt and
  completion tokens, and p50/p95/mean latency; runs persisted as
  `report.json` + `results.jsonl` + `summary.txt`
- Loaders for BIRD Mini-Dev and Spider dev that fail loudly, naming what they
  searched for, rather than silently finding the wrong file
- Deterministic difficulty-stratified subset selection with a committed
  manifest and dataset fingerprints
- Synthetic benchmark in the real BIRD layout, so the harness is verified on
  every commit without a download or an API key
- 129 tests, ruff clean, mypy strict clean
- Six decision records

**Not done, and deliberately not faked**

- *Phase 1 step 1 is incomplete.* The dataset download URL and licence text
  were **not** verified against the official pages: network egress to
  `bird-bench.github.io` and `huggingface.co` was blocked in the environment
  this was built in. No URL is hardcoded anywhere as a result; confirm at
  download time.
- No benchmark has been downloaded, so the gold-SQL check has **not** been run
  against real BIRD or Spider data. Published splits do contain gold queries
  that fail under strict comparison; `scripts/prepare_dataset.py` finds them
  and they must be recorded as explicit, counted exclusions.
- **No model has been evaluated. There is no baseline and no accuracy number.**
- The `evidence` field policy is still open and must be decided before the
  baseline is measured - see
  [decision 0004](docs/decisions/0004-benchmark-and-evidence.md). Changing it
  later invalidates every earlier number.
- Phases 2-4 (baseline, ablations, FastAPI endpoint, "where it fails") not
  started.

## Design decisions

1. [Result comparison rules](docs/decisions/0001-result-comparison-rules.md)
2. [Why prompt instructions are not an acceptable safety control](docs/decisions/0002-read-only-enforcement.md)
3. [Per-query timeout](docs/decisions/0003-query-timeout.md)
4. [Benchmark choice and the `evidence` field](docs/decisions/0004-benchmark-and-evidence.md)
5. [CI that proves the harness without calling a model](docs/decisions/0005-ci-without-api-calls.md)
6. [The fixed 200-question subset](docs/decisions/0006-evaluation-subset.md)

## Benchmark attribution

Benchmark data is **not** redistributed in this repository. Both BIRD and
Spider are published under CC BY-SA 4.0; `subsets/*.json` contains question IDs
and fingerprints only, never question text or SQL.

- **BIRD** - Li et al., *Can LLM Already Serve as A Database Interface? A BIg
  Bench for Large-Scale Database Grounded Text-to-SQLs*, NeurIPS 2023.
  <https://bird-bench.github.io/>
- **Spider** - Yu et al., *Spider: A Large-Scale Human-Labeled Dataset for
  Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task*, EMNLP 2018.
  <https://yale-lily.github.io/spider>
