# Runbook: producing the numbers

Everything in this repository is built and tested. Nothing has been **measured**.
This is the sequence that turns it into an ablation table, and what to do when a
step misbehaves.

Expect the whole thing to take a few hours of wall clock on a laptop, almost all
of it model inference. Nothing here costs money.

---

## 0. Check the build is sound

```bash
uv venv
uv pip install -e ".[dev,api]"
uv run pytest -q                          # 333 tests
uv run python scripts/verify_harness.py   # must print HARNESS VERIFICATION PASSED
```

If `verify_harness.py` fails, **stop**. Every number the project would produce
comes through that code, and a number from a broken harness is worse than no
number.

---

## 1. Get the dataset

```bash
python scripts/prepare_dataset.py --where
```

Download by hand from the pages it prints. Hugging Face is the canonical source
and carries corrections the zip does not:

- Questions: <https://huggingface.co/datasets/birdsql/bird_mini_dev>
- Databases: the "Complete Package" link in <https://github.com/bird-bench/mini_dev>

Extract so the layout is exactly:

```
data/bird_mini_dev/mini_dev_sqlite.json
data/bird_mini_dev/dev_databases/<db_id>/<db_id>.sqlite
```

Then validate and build the fixed subset:

```bash
python scripts/prepare_dataset.py --root data/bird_mini_dev --benchmark bird
```

This runs **every** gold query against its own database. It is Phase 1 step 4 on
real data, and the first time it has been done.

### If it reports the layout is wrong

The error names what it searched for and what it found. Usually the archive has
one extra wrapper directory — move the contents up a level.

### If some gold queries fail

Published splits do contain gold SQL that fails or does not reproduce its own
result under strict comparison. This is expected in small numbers.

**Do not ignore them and do not let them count as model failures.** Record each
excluded question ID and the reason in a new decision record, and state the
exclusion count next to every number in the README. A silent exclusion is the
difference between a credible table and a fabricated one.

If a *large* fraction fails, suspect the comparison rules rather than the
dataset, and re-read `docs/decisions/0001-result-comparison-rules.md`.

---

## 2. Decide the `evidence` policy — before measuring anything

BIRD ships an `evidence` hint with each question.
`docs/decisions/0004-benchmark-and-evidence.md` lays out both options.
Recommendation: include it for the headline number, and run the final
configuration once with `include_evidence=False` as a reported side-experiment.

**Settle this first.** Changing it later invalidates every number measured before
the change, and you will not want to re-run them.

---

## 3. Get a model

```bash
ollama pull qwen2.5-coder:7b
ollama list                       # confirm it is there
curl -s localhost:11434/api/tags  # confirm the server is up
```

On a 4 GB GPU a 7B model at Q4 fits but leaves little room. If it is slow or
fails to load, `qwen2.5-coder:3b` is the fallback — record which model produced
the numbers, since the ablation is meaningless across a model change.

---

## 4. Smoke test before committing hours

```bash
uv run t2sql-eval --root data/bird_mini_dev --config baseline \
    --provider ollama/qwen2.5-coder:7b --limit 10
```

Ten questions. What to look for, in order of importance:

1. **The SQL looks like SQL.** If `predicted_sql` is empty or prose across most
   questions, the extractor and the prompt disagree with this model's output
   style. Fix that before anything else — it would otherwise register as a model
   failure and understate the baseline.
2. **Token counts are non-zero.** Zero means Ollama did not report them and the
   token column will be unusable.
3. **No `gold_failed` or `provider_error`.** Those are our bugs.
4. **Latency per question.** Multiply by 200 and by the eight configurations in
   the plan to estimate the full run. If that is more than a night, drop to the
   3B model or reduce the subset.

---

## 4b. Check the schema-linking ceiling

```bash
python scripts/diagnose_linking.py --root data/bird_mini_dev \
    --subset subsets/bird_200.json --sweep 3 4 6 8 10
```

No model, about thirty seconds. It reports, for each `max_tables`, the fraction
of questions where linking kept every table the gold SQL needs. That fraction is
a hard ceiling: below it, questions cannot be answered at all, because the table
is not in the prompt.

Pick the smallest `max_tables` whose ceiling leaves the model room — tokens saved
below that point are bought with questions that become impossible. If the ceiling
is low even at a generous budget, the lexical linker is mismatching this schema's
vocabulary, and that is a finding worth writing up rather than a knob to turn.

Keep the output: after the ablations it tells you whether a weak schema-linking
row was the linker's fault or the model's.

---

## 5. Run the ablations

```bash
python scripts/run_ablations.py --root data/bird_mini_dev \
    --subset subsets/bird_200.json --provider ollama/qwen2.5-coder:7b
```

Eight runs in build order: the gold check, the baseline, then one improvement at
a time, with the k sweep reported separately. Each writes `runs/<name>/` and the
script regenerates the README tables at the end.

Responses are cached in `runs/.cache/`, so an interrupted run resumes cheaply and
a re-run after a harness fix costs nothing. `--continue-on-error` keeps going past
a failing configuration.

### Reading the result

- A configuration **worse** than the baseline is a finding, not a bug. Keep it.
  The plausibility check in particular may well not help — that prediction is on
  record in `docs/decisions/0008-plausibility-check.md`.
- If every row is identical, suspect the config flags are not reaching the
  prompt. `tests/test_pipeline.py` asserts each flag changes the prompt; run it.
- If accuracy is suspiciously high, check for leakage first:
  `example_pool_size` in the report should be the split size minus the subset
  size, and `TfIdfExamplePool.from_split` should have excluded exactly the
  evaluation questions.

---

## 6. Final full-split run

Once the configuration is settled, run the best one against the **whole** split
exactly once:

```bash
uv run t2sql-eval --root data/bird_mini_dev --config plausibility \
    --provider ollama/qwen2.5-coder:7b --run-name bird-final-full
python scripts/build_report.py
```

The generated table prints each row's scope, so the full-split number and the
subset numbers cannot be confused. Do not go back and tune after this run — a
configuration chosen by its full-split score has used the full split as a
validation set, and its number stops being a held-out result.

---

## 7. Commit the results

```bash
git add runs/ subsets/ README.md
git commit -m "Measure the ablation sequence on BIRD Mini-Dev"
```

`runs/` is gitignored by default to keep the repository small. Commit the
`report.json` and `summary.txt` files at least — they are the evidence behind
every figure, and `scripts/build_report.py --check` in CI needs them to verify
the README. Force-add them if needed:

```bash
git add -f runs/*/report.json runs/*/summary.txt
```

Do **not** commit `runs/.cache/` (model responses, large) or anything under
`data/` (CC BY-SA share-alike, gigabytes).

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `could not reach http://localhost:11434` | Ollama not running | `ollama serve` |
| `unexpected Ollama response shape ... ollama pull` | model not pulled | `ollama pull <model>` |
| Every question `no_sql_returned` | model ignoring the format instruction | check a raw response; consider an instruct-tuned model |
| Every question `rejected_not_select` | model emitting writes | verify the system prompt is being sent |
| Many `timeout` | missing join conditions producing cross joins | expected; schema linking should reduce it |
| `gold_failed` on many questions | wrong database for the question, or comparison bug | re-run `prepare_dataset.py`, check decision 0001 |
| Accuracy identical across configurations | flags not reaching the prompt | `uv run pytest tests/test_pipeline.py` |
| CI fails on "README numbers match run artifacts" | a figure was hand-edited, or runs changed | `python scripts/build_report.py` |
| Second run much faster, latency unchanged | cache hits replaying original latencies | expected; the hit rate is printed |
