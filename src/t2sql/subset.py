"""Fixed evaluation subset selection.

Every ablation in Phase 3 is measured on the same questions, or the numbers are
not comparable. The subset is chosen once from a documented seed and written to
a manifest of question IDs, which is committed. The benchmark data itself is
not committed: it is CC BY-SA 4.0 (share-alike) and large.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from t2sql.types import Question

DEFAULT_SEED = 20261228
DEFAULT_SUBSET_SIZE = 200


def _fingerprint(questions: Sequence[Question]) -> str:
    """Hash of (id, gold SQL) pairs, so a changed dataset is detected.

    If the benchmark is re-downloaded and a gold query has changed, the
    fingerprint moves and the manifest no longer matches - which is a warning
    worth having before comparing a new number to an old one.
    """
    digest = hashlib.sha256()
    for q in sorted(questions, key=lambda q: q.question_id):
        digest.update(q.question_id.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(q.gold_sql.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()[:16]


def select_subset(
    questions: Sequence[Question],
    *,
    size: int = DEFAULT_SUBSET_SIZE,
    seed: int = DEFAULT_SEED,
    stratify_by_difficulty: bool = True,
) -> list[Question]:
    """Deterministically choose `size` questions.

    When the benchmark labels difficulty (BIRD does; Spider does not), the
    sample is stratified so the subset's difficulty mix matches the full split.
    An unstratified random 200 from BIRD can easily over- or under-represent
    the challenging tier, which would make the subset accuracy a biased
    estimate of the full-split number.

    Sorting by question_id before sampling makes the result independent of the
    order the loader happened to return.
    """
    if size >= len(questions):
        return sorted(questions, key=lambda q: q.question_id)

    ordered = sorted(questions, key=lambda q: q.question_id)
    rng = random.Random(seed)

    labels = {q.difficulty for q in ordered}
    if not stratify_by_difficulty or labels == {None}:
        return sorted(rng.sample(ordered, size), key=lambda q: q.question_id)

    groups: dict[str, list[Question]] = defaultdict(list)
    for q in ordered:
        groups[q.difficulty or "unlabelled"].append(q)

    # Largest-remainder allocation, so the strata sizes sum to exactly `size`.
    total = len(ordered)
    exact = {name: len(items) * size / total for name, items in groups.items()}
    allocation = {name: int(value) for name, value in exact.items()}
    remaining = size - sum(allocation.values())
    for name, _ in sorted(exact.items(), key=lambda kv: (-(kv[1] - int(kv[1])), kv[0]))[:remaining]:
        allocation[name] += 1

    chosen: list[Question] = []
    for name in sorted(groups):
        take = min(allocation.get(name, 0), len(groups[name]))
        chosen.extend(rng.sample(groups[name], take))

    return sorted(chosen, key=lambda q: q.question_id)


def build_manifest(
    all_questions: Sequence[Question],
    subset: Sequence[Question],
    *,
    benchmark: str,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """The committed record of which questions the subset contains."""
    difficulty_mix: dict[str, int] = defaultdict(int)
    for q in subset:
        difficulty_mix[q.difficulty or "unlabelled"] += 1
    return {
        "benchmark": benchmark,
        "seed": seed,
        "subset_size": len(subset),
        "full_split_size": len(all_questions),
        "full_split_fingerprint": _fingerprint(all_questions),
        "subset_fingerprint": _fingerprint(subset),
        "difficulty_mix": dict(sorted(difficulty_mix.items())),
        "created_at": datetime.now(UTC).isoformat(),
        "question_ids": [q.question_id for q in subset],
    }


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def apply_manifest(questions: Sequence[Question], manifest: dict[str, Any]) -> list[Question]:
    """Re-select the exact subset recorded in a manifest.

    Raises:
        KeyError: if a recorded question ID is absent from `questions`, which
            means the dataset on disk is not the one the manifest was built
            from.
    """
    by_id = {q.question_id: q for q in questions}
    missing = [qid for qid in manifest["question_ids"] if qid not in by_id]
    if missing:
        raise KeyError(
            f"{len(missing)} question(s) from the manifest are not in the loaded "
            f"dataset (first few: {missing[:5]}). The dataset on disk differs "
            "from the one the subset was built from."
        )
    return [by_id[qid] for qid in manifest["question_ids"]]
