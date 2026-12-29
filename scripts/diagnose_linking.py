#!/usr/bin/env python3
"""Measure the accuracy ceiling that schema linking imposes. No model needed.

If linking drops a table the gold query requires, that question cannot be
answered correctly however good the model is. Recall over the question set is
therefore a hard ceiling on every schema-linked configuration's accuracy.

Running this BEFORE the ablations is worth the thirty seconds: it tells you
whether max_tables is set sensibly, and afterwards it tells you whether a
disappointing schema-linking row was the linker's fault or the model's.

    python scripts/diagnose_linking.py --root data/bird_mini_dev \
        --subset subsets/bird_200.json --sweep 3 4 6 8 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from t2sql.datasets import DatasetError, load_dataset  # noqa: E402
from t2sql.diagnostics import diagnose_schema_linking  # noqa: E402
from t2sql.subset import apply_manifest  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--benchmark", choices=["bird", "spider"], default="bird")
    parser.add_argument("--subset", type=Path, default=None)
    parser.add_argument(
        "--sweep",
        type=int,
        nargs="*",
        default=[3, 4, 6, 8, 10],
        help="max_tables values to evaluate",
    )
    parser.add_argument("--no-foreign-keys", action="store_true")
    parser.add_argument("--output", type=Path, default=None, help="write JSON here")
    args = parser.parse_args(argv)

    try:
        questions = load_dataset(args.root, benchmark=args.benchmark)
    except DatasetError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    if args.subset:
        questions = apply_manifest(questions, json.loads(args.subset.read_text(encoding="utf-8")))

    print(f"{len(questions)} questions\n")
    results = []
    for max_tables in args.sweep:
        diagnostic = diagnose_schema_linking(
            questions,
            max_tables=max_tables,
            expand_foreign_keys=not args.no_foreign_keys,
        )
        print(diagnostic.format_summary())
        print()
        results.append(diagnostic.to_dict())

    print("=" * 60)
    print(f"{'max_tables':>12} {'ceiling':>9} {'schema kept':>13} {'misses':>8}")
    for row in results:
        print(
            f"{row['max_tables']:>12} {row['recall']:>8.1%} "
            f"{row['mean_fraction_of_schema_kept']:>12.1%} {row['n_misses']:>8}"
        )
    print()
    print(
        "Pick the smallest max_tables whose ceiling is high enough to leave the\n"
        "model room: tokens saved below that point are bought with questions that\n"
        "can no longer be answered at all."
    )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nwritten to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
