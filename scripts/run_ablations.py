#!/usr/bin/env python3
"""Run the whole ablation sequence in build order, one configuration at a time.

Each step adds exactly one thing to the step before it, which is what makes the
differences between rows attributable to that one change. Every run writes its
own directory under runs/, and results that are worse than the baseline are
kept - an improvement that did not work is a finding.

    python scripts/run_ablations.py --root data/bird_mini_dev \
        --subset subsets/bird_200.json --provider ollama/qwen2.5-coder:7b

Add --dry-run to print the plan without calling a model.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from t2sql.agent.config import ABLATION_SEQUENCE, few_shot_sweep  # noqa: E402

# Build order: gold check first (the harness must be sound before any number
# from it means anything), then baseline, then one improvement at a time, with
# the k sweep reported separately.
DEFAULT_PLAN: tuple[str, ...] = (
    "gold",
    "baseline",
    "schema-linking",
    "few-shot-k1",
    "few-shot-k3",
    "few-shot-k5",
    "self-correction",
    "plausibility",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--benchmark", choices=["bird", "spider"], default="bird")
    parser.add_argument("--subset", type=Path, default=None)
    parser.add_argument("--provider", default="ollama/qwen2.5-coder:7b")
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="run only these configurations instead of the full plan",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="keep going if one configuration fails",
    )
    args = parser.parse_args(argv)

    plan = tuple(args.only) if args.only else DEFAULT_PLAN
    known = {"gold", *(c.name for c in ABLATION_SEQUENCE), *(c.name for c in few_shot_sweep())}
    unknown = [c for c in plan if c not in known]
    if unknown:
        print(f"unknown configuration(s): {', '.join(unknown)}", file=sys.stderr)
        print(f"available: {', '.join(sorted(known))}", file=sys.stderr)
        return 1

    print(f"plan ({len(plan)} runs): {' -> '.join(plan)}")
    print(f"provider: {args.provider}")
    print(f"benchmark: {args.benchmark} at {args.root}")
    print(f"subset: {args.subset or 'full split'}")
    print()

    failures: list[str] = []
    for index, config in enumerate(plan, start=1):
        run_name = f"{args.benchmark}-{config}"
        command = [
            sys.executable,
            "-m",
            "t2sql.cli",
            "--root",
            str(args.root),
            "--benchmark",
            args.benchmark,
            "--config",
            config,
            "--provider",
            args.provider,
            "--run-name",
            run_name,
            "--output-dir",
            str(args.runs_dir / run_name),
        ]
        if args.subset:
            command += ["--subset", str(args.subset)]
        if args.limit:
            command += ["--limit", str(args.limit)]

        print(f"=== [{index}/{len(plan)}] {config} " + "=" * 40)
        if args.dry_run:
            print("  " + " ".join(command))
            continue

        env_src = str(REPO_ROOT / "src")
        # Fixed argv, no shell: nothing here is interpolated from input.
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            env={**_env(), "PYTHONPATH": env_src},
            check=False,
        )
        if result.returncode != 0:
            failures.append(config)
            print(f"  FAILED: {config} exited {result.returncode}", file=sys.stderr)
            if not args.continue_on_error:
                return result.returncode
        print()

    if not args.dry_run:
        print("regenerating README tables from runs/ ...")
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "build_report.py")],
            cwd=REPO_ROOT,
            check=False,
        )

    if failures:
        print(f"\n{len(failures)} configuration(s) failed: {', '.join(failures)}", file=sys.stderr)
        return 1
    return 0


def _env() -> dict[str, str]:
    import os

    return dict(os.environ)


if __name__ == "__main__":
    raise SystemExit(main())
