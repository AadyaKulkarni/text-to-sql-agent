"""Command line entry point for running an evaluation.

Phase 1 ships the gold-echo predictor only. Agent predictors are registered
here as they are built, so that every configuration is run through the same
command and therefore the same harness.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from t2sql import predictors
from t2sql.compare import ComparisonConfig
from t2sql.datasets import DatasetError, load_dataset
from t2sql.runner import Predictor, run_eval
from t2sql.subset import apply_manifest

# Predictors available to --predictor. Phase 2+ adds its agents here.
PREDICTORS: dict[str, Callable[[], Predictor]] = {
    "gold": lambda: predictors.gold_echo,
    "broken": lambda: predictors.broken,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="t2sql-eval", description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="extracted benchmark directory")
    parser.add_argument("--benchmark", choices=["bird", "spider"], default="bird")
    parser.add_argument(
        "--predictor",
        choices=sorted(PREDICTORS),
        default="gold",
        help="which question->SQL function to evaluate",
    )
    parser.add_argument(
        "--subset",
        type=Path,
        default=None,
        help="subset manifest to restrict to (omit to run the full split)",
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument(
        "--allow-column-permutation",
        action="store_true",
        help="accept any column ordering (Spider-style); default is strict positional",
    )
    args = parser.parse_args(argv)

    try:
        questions = load_dataset(args.root, benchmark=args.benchmark)
    except DatasetError as e:
        print(f"ERROR: {e}")
        return 1

    scope = "full split"
    if args.subset is not None:
        manifest = json.loads(args.subset.read_text(encoding="utf-8"))
        questions = apply_manifest(questions, manifest)
        scope = f"subset {args.subset.name} (seed {manifest['seed']})"

    run_name = args.run_name or f"{args.benchmark}-{args.predictor}"
    print(f"evaluating '{args.predictor}' on {len(questions)} questions [{scope}]")

    report, _ = run_eval(
        questions,
        PREDICTORS[args.predictor](),
        run_name=run_name,
        comparison=ComparisonConfig(allow_column_permutation=args.allow_column_permutation),
        timeout_seconds=args.timeout,
        output_dir=args.output_dir,
        extra_config={"benchmark": args.benchmark, "scope": scope, "predictor": args.predictor},
        progress=True,
    )
    print()
    print(report.format_table())
    if args.output_dir:
        print(f"\nwritten to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
