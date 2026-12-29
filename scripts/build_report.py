#!/usr/bin/env python3
"""Regenerate the README's results sections from run artifacts.

    python scripts/build_report.py            # rewrite the sections
    python scripts/build_report.py --check    # fail if out of date (used by CI)

The --check mode is the point: CI regenerates the tables and fails if the
README differs, so a number cannot be typed into the README and survive. This
is the mechanism behind the project's "never invent a benchmark number" rule -
it is enforced rather than promised.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from t2sql.report import load_runs, render_readme  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--readme", type=Path, default=REPO_ROOT / "README.md")
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero if the README is not what the runs imply",
    )
    args = parser.parse_args(argv)

    current = args.readme.read_text(encoding="utf-8")
    runs = load_runs(args.runs)
    updated = render_readme(current, runs)

    if args.check:
        if current != updated:
            print(
                "README results sections are out of date with runs/.\n"
                "Run: python scripts/build_report.py",
                file=sys.stderr,
            )
            return 1
        print(f"README is in sync with {len(runs)} run(s).")
        return 0

    if current == updated:
        print(f"README already in sync with {len(runs)} run(s); nothing to do.")
        return 0

    args.readme.write_text(updated, encoding="utf-8")
    print(f"README results sections regenerated from {len(runs)} run(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
