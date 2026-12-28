#!/usr/bin/env python3
"""Validate a downloaded benchmark, build the fixed subset, verify the gold SQL.

This does NOT download anything. The download URLs could not be verified from
the environment this repo was built in (network egress was restricted), and
hardcoding an unverified URL is exactly the kind of guess this project avoids.
Download by hand from the official pages printed by --where, extract, then
point this script at the extracted directory.

Usage:
    python scripts/prepare_dataset.py --where
    python scripts/prepare_dataset.py --root data/bird_mini_dev --benchmark bird
    python scripts/prepare_dataset.py --root data/bird_mini_dev --benchmark bird --size 200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from t2sql import predictors  # noqa: E402
from t2sql.datasets import DatasetError, load_dataset  # noqa: E402
from t2sql.runner import run_eval  # noqa: E402
from t2sql.subset import (  # noqa: E402
    DEFAULT_SEED,
    DEFAULT_SUBSET_SIZE,
    build_manifest,
    select_subset,
    write_manifest,
)

SOURCES = """
Official sources - check the licence text on the page before downloading.
Both benchmarks are published under CC BY-SA 4.0 (share-alike), which is why
this repo commits a manifest of question IDs rather than the data itself.

  BIRD (incl. Mini-Dev)   https://bird-bench.github.io/
                          https://github.com/bird-bench/mini_dev
  Spider                  https://yale-lily.github.io/spider
                          https://github.com/taoyds/spider

After extracting, the directory should look like:

  BIRD Mini-Dev:
    <root>/mini_dev_sqlite.json
    <root>/dev_databases/<db_id>/<db_id>.sqlite

  Spider dev:
    <root>/dev.json
    <root>/database/<db_id>/<db_id>.sqlite

Then run this script with --root <root> to validate and build the subset.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--where", action="store_true", help="print official sources and exit")
    parser.add_argument("--root", type=Path, help="directory the archive was extracted into")
    parser.add_argument("--benchmark", choices=["bird", "spider"], default="bird")
    parser.add_argument("--size", type=int, default=DEFAULT_SUBSET_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="where to write the subset manifest (default: subsets/<benchmark>_<size>.json)",
    )
    parser.add_argument(
        "--skip-gold-check",
        action="store_true",
        help="skip running every gold query (not recommended)",
    )
    args = parser.parse_args()

    if args.where or args.root is None:
        print(SOURCES)
        return 0 if args.where else 1

    try:
        questions = load_dataset(args.root, benchmark=args.benchmark)
    except DatasetError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        print("\nRun with --where to see the expected layout.", file=sys.stderr)
        return 1

    print(f"loaded {len(questions)} questions from {args.root}")
    by_db: dict[str, int] = {}
    for q in questions:
        by_db[q.db_id] = by_db.get(q.db_id, 0) + 1
    print(f"databases: {len(by_db)}")
    difficulties: dict[str, int] = {}
    for q in questions:
        difficulties[q.difficulty or "unlabelled"] = (
            difficulties.get(q.difficulty or "unlabelled", 0) + 1
        )
    print(f"difficulty mix: {dict(sorted(difficulties.items()))}")
    print(f"questions with evidence: {sum(1 for q in questions if q.evidence)}")

    # Phase 1 step 4, on the real data this time.
    if not args.skip_gold_check:
        print("\nrunning every gold query against its own database ...")
        report, results = run_eval(
            questions,
            predictors.gold_echo,
            run_name=f"gold-check-{args.benchmark}-full",
            progress=True,
        )
        print(report.format_table())
        if report.execution_accuracy < 1.0:
            print(
                f"\nWARNING: gold SQL scored {report.execution_accuracy:.2%}, not 100%.",
                file=sys.stderr,
            )
            print(
                "Some gold queries do not reproduce their own result under the "
                "current comparison rules. Investigate these before trusting any "
                "accuracy number:",
                file=sys.stderr,
            )
            for r in results:
                if not r.outcome.is_success:
                    print(f"  {r.question_id} [{r.outcome.value}] {r.error}", file=sys.stderr)
                    print(f"    {r.gold_sql}", file=sys.stderr)
            print(
                "\nKnown benign causes: gold queries that are themselves invalid "
                "in the shipped split. Exclude them explicitly and record the "
                "exclusion, rather than letting them count as model failures.",
                file=sys.stderr,
            )

    subset = select_subset(questions, size=args.size, seed=args.seed)
    manifest = build_manifest(questions, subset, benchmark=args.benchmark, seed=args.seed)
    manifest_path = args.manifest or (REPO_ROOT / "subsets" / f"{args.benchmark}_{args.size}.json")
    write_manifest(manifest_path, manifest)

    print(f"\nsubset: {len(subset)} questions, seed {args.seed}")
    print(f"difficulty mix: {manifest['difficulty_mix']}")
    print(f"fingerprint: {manifest['subset_fingerprint']}")
    print(f"written to: {manifest_path.relative_to(REPO_ROOT)}")
    print("\nCommit that manifest. Every Phase 3 number must cite it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
