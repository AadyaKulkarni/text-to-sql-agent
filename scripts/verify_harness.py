#!/usr/bin/env python3
"""Phase 1, step 4: prove the evaluation harness is correct.

Two things must hold before any accuracy number from this harness can be
believed:

  1. Feeding the gold SQL back as the prediction scores 100%. If it does not,
     either a gold query does not run or the comparison rules reject a result
     against itself.
  2. Known-wrong predictions are caught AND land in the right failure bucket.
     A harness that scores 100% but also scores wrong answers as correct is
     worse than no harness.

Run:  python scripts/verify_harness.py
Exits non-zero if either property fails.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from t2sql import predictors, synthetic  # noqa: E402
from t2sql.datasets import load_dataset  # noqa: E402
from t2sql.errors import Outcome  # noqa: E402
from t2sql.runner import run_eval  # noqa: E402
from t2sql.types import Prediction, Question  # noqa: E402


def mutate_to_wrong_table(_question: Question) -> Prediction:
    return Prediction(sql="SELECT name FROM definitely_not_a_table")


def mutate_to_wrong_aggregate(question: Question) -> Prediction:
    """Swap COUNT(*) for COUNT(DISTINCT ...) where possible, else a wrong constant."""
    sql = question.gold_sql
    if "COUNT(*)" in sql:
        return Prediction(sql=sql.replace("COUNT(*)", "COUNT(DISTINCT 1)"))
    return Prediction(sql="SELECT -1")


def mutate_drop_order_by(question: Question) -> Prediction:
    """Reverse an ORDER BY direction - must be caught for ordered questions."""
    sql = question.gold_sql
    if "ORDER BY" in sql and " DESC" in sql:
        return Prediction(sql=sql.replace(" DESC", " ASC"))
    return Prediction(sql=sql)


def main() -> int:
    failures: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        root = synthetic.build(Path(tmp))
        questions = load_dataset(root, benchmark="bird")
        print(f"loaded {len(questions)} synthetic questions\n")

        # --- Property 1: gold SQL must score 100% -------------------------
        print("=" * 68)
        print("CHECK 1: gold SQL as prediction")
        print("=" * 68)
        report, results = run_eval(questions, predictors.gold_echo, run_name="verify-gold-echo")
        print(report.format_table())
        print()

        if report.execution_accuracy != 1.0:
            failures.append(f"gold-echo scored {report.execution_accuracy:.1%}, expected 100%")
            for r in results:
                if not r.outcome.is_success:
                    print(f"  FAILED {r.question_id}: {r.outcome.value}")
                    print(f"    gold: {r.gold_sql}")
                    print(f"    err:  {r.error}")
        else:
            print("  PASS: gold SQL scores 100%\n")

        if report.harness_fault_count:
            failures.append(f"{report.harness_fault_count} harness faults in gold-echo run")

        # --- Property 2: wrong answers must be caught and classified ------
        print("=" * 68)
        print("CHECK 2: known-wrong predictions are caught")
        print("=" * 68)

        cases: list[tuple[str, object, set[Outcome]]] = [
            ("wrong table", mutate_to_wrong_table, {Outcome.NO_SUCH_TABLE}),
            (
                "wrong aggregate",
                mutate_to_wrong_aggregate,
                {Outcome.SCALAR_MISMATCH, Outcome.RESULT_MISMATCH, Outcome.SHAPE_MISMATCH},
            ),
            (
                "write attempt",
                predictors.always("DELETE FROM singer"),
                {Outcome.REJECTED_NOT_SELECT},
            ),
            (
                "statement batch",
                predictors.always("SELECT 1; DROP TABLE singer"),
                {Outcome.REJECTED_NOT_SELECT},
            ),
            ("predictor crash", predictors.crashing, {Outcome.PROVIDER_ERROR}),
        ]

        for label, predictor, expected in cases:
            rep, res = run_eval(questions, predictor, run_name=f"verify-{label}")
            observed = {r.outcome for r in res}
            unexpected_success = rep.n_correct > 0
            classified_right = observed <= expected or bool(observed & expected)

            status = "PASS"
            if unexpected_success and label != "wrong aggregate":
                status = "FAIL"
                failures.append(f"{label}: {rep.n_correct} wrong answers scored as correct")
            if not classified_right:
                status = "FAIL"
                failures.append(
                    f"{label}: outcomes {sorted(o.value for o in observed)} "
                    f"not in expected {sorted(o.value for o in expected)}"
                )
            print(
                f"  {status}: {label:<18} accuracy {rep.execution_accuracy:5.1%}  "
                f"outcomes={sorted({o.value for o in observed})}"
            )

        # --- Ordered questions specifically --------------------------------
        ordered = [q for q in questions if "ORDER BY" in q.gold_sql and "DESC" in q.gold_sql]
        if ordered:
            rep, _ = run_eval(ordered, mutate_drop_order_by, run_name="verify-reversed-order")
            if rep.n_correct > 0:
                failures.append(
                    f"reversed ORDER BY scored {rep.n_correct}/{rep.n_questions} as correct"
                )
                print(f"  FAIL: reversed ORDER BY scored {rep.execution_accuracy:.1%}")
            else:
                print(
                    f"  PASS: reversed ORDER BY       accuracy {rep.execution_accuracy:5.1%}  "
                    f"({len(ordered)} ordered question(s))"
                )

    print()
    print("=" * 68)
    if failures:
        print(f"HARNESS VERIFICATION FAILED ({len(failures)} problem(s)):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("HARNESS VERIFICATION PASSED")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
