# 0004 - Benchmark choice, and what to do with BIRD's `evidence` field

**Status:** benchmark accepted; evidence policy OPEN, must be decided in Phase 2
**Code:** `src/t2sql/datasets/loader.py`, `src/t2sql/types.py::Question`

## Why BIRD Mini-Dev?

Chosen over Spider dev and full BIRD dev. The trade-offs, stated plainly
because this one is genuinely arguable:

| | Spider dev | BIRD Mini-Dev | BIRD full dev |
|---|---|---|---|
| Questions | 1034 | 500 | ~1534 |
| Database download | small | large (shares BIRD dev databases) | large |
| Comparable published numbers | many | very few | many |
| Difficulty | easier, largely saturated | hard | hard |

Mini-Dev is harder and more current than Spider, and small enough to evaluate
repeatedly on a zero budget. Its real cost is **comparability**: almost nobody
publishes Mini-Dev numbers, so there is no leaderboard context for the final
figure. For a project whose stated goal is "objective accuracy numbers on a
public benchmark", that is a genuine weakness and the README says so rather
than hiding it.

Mitigation: the loader supports Spider dev too, through the same `Question`
type and the same harness. A Spider run is therefore one flag, not a rewrite,
and remains available as a cross-check if the Mini-Dev number proves hard to
situate.

## The licence

Both benchmarks are published under **CC BY-SA 4.0**. Two consequences for this
repo:

1. **Attribution** is required - see the README's citation section.
2. **Share-alike** applies to derivative works. A committed file of benchmark
   questions would be a derivative and would have to carry CC BY-SA 4.0.

So the data is **not committed**. `subsets/*.json` holds question *IDs* and
fingerprints, not question text or SQL, and `data/` is gitignored. This keeps
the repo's own licence uncomplicated while leaving every number reproducible,
since a manifest of IDs plus a download reconstructs the exact subset.

The download URLs could not be verified from the environment this repo was
built in - network egress to `bird-bench.github.io` and `huggingface.co` was
blocked - so no URL is hardcoded anywhere. `scripts/prepare_dataset.py --where`
prints the official pages instead. **Phase 1 step 1 is therefore incomplete:
the URL and licence text must be confirmed against the official page at
download time.**

## OPEN: the `evidence` field

BIRD ships an `evidence` string with each question - external knowledge the
annotators judged necessary, e.g. a definition of a domain term or which column
encodes a concept. Spider has no equivalent. The spec that drove this project
does not mention it at all, which is a real gap: it is a first-order design
decision, not a detail.

- **Include it.** This is what BIRD intends and what leaderboard submissions
  do. Numbers are comparable to published BIRD results.
- **Exclude it.** Harder and arguably more realistic, since a deployed system
  has no annotator supplying a hint per question. Numbers are then **not**
  comparable to anything published.

`Question.evidence` is loaded and carried either way, so the decision is a
prompt-construction choice in Phase 2 rather than a loader change.

**Recommendation:** include it for the headline number, so the figure can be
read against published BIRD results, and run the final configuration once with
it excluded as a reported side-experiment. The gap between the two is itself a
genuinely interesting result and costs one extra run. Decide and record the
outcome here before Phase 2's baseline is measured, because changing this
afterwards invalidates every earlier number.
