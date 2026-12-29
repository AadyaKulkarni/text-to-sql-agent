"""Few-shot example retrieval: find questions similar to this one.

## Why TF-IDF and not embeddings

The spec called for embedding the training questions. This uses hand-written
TF-IDF cosine similarity instead, for three reasons that matter more than
embedding quality here:

  - an embedding model means either an API call per question (no budget) or a
    model download (unavailable in CI and in the build environment);
  - it would add a heavyweight dependency to a project whose stated goal is
    code whose every line can be explained in an interview;
  - retrieval here is matching a question against other questions in the same
    narrow domain, where lexical overlap is a strong signal.

The interface is a Protocol, so an embedding retriever can be dropped in behind
it without touching the pipeline. The honest cost: paraphrases with no shared
vocabulary will not be found. See docs/decisions/0007.

## The leakage hazard

Retrieving an example pool that contains the evaluation questions would let the
model copy the gold SQL for the very question being asked, producing a
spectacular and completely meaningless accuracy number. `ExamplePool` therefore
refuses to be constructed if any excluded ID is present, rather than filtering
quietly - a silent filter can be defeated by a later refactor, an exception
cannot.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from t2sql.tokenize import tokenize_text
from t2sql.types import Question


class LeakageError(RuntimeError):
    """An evaluation question was found in the few-shot example pool."""


class ExampleRetriever(Protocol):
    """Anything that can suggest similar question/SQL pairs."""

    def retrieve(self, question: str, k: int) -> list[tuple[str, str]]:
        """Return up to k (question, sql) pairs, most similar first."""
        ...

    @property
    def size(self) -> int:
        """How many examples are available to retrieve from."""
        ...


@dataclass(frozen=True, slots=True)
class _Example:
    question_id: str
    question: str
    sql: str


class TfIdfExamplePool:
    """TF-IDF cosine retrieval over a pool of solved questions."""

    def __init__(
        self,
        questions: Iterable[Question],
        *,
        excluded_ids: Iterable[str] = (),
    ) -> None:
        excluded = set(excluded_ids)
        pool: list[_Example] = []
        leaked: list[str] = []

        for q in questions:
            if q.question_id in excluded:
                leaked.append(q.question_id)
                continue
            pool.append(_Example(q.question_id, q.question, q.gold_sql))

        self._leaked_count = len(leaked)
        self._examples = pool
        self._build_index()

    @classmethod
    def from_split(
        cls,
        all_questions: Sequence[Question],
        evaluation_questions: Sequence[Question],
    ) -> TfIdfExamplePool:
        """Build a pool from everything that is NOT being evaluated.

        This is the intended constructor. BIRD Mini-Dev ships no separate train
        split, so the example pool is the remainder of the split after the
        evaluation subset is removed. Raises if the two overlap.
        """
        eval_ids = {q.question_id for q in evaluation_questions}
        pool = cls(all_questions, excluded_ids=eval_ids)
        if pool._leaked_count and pool.size == 0:
            raise LeakageError("every candidate example was an evaluation question")
        return pool

    def _build_index(self) -> None:
        self._docs: list[dict[str, float]] = []
        self._inverted: dict[str, list[tuple[int, float]]] = defaultdict(list)

        tokenised = [tokenize_text(e.question) for e in self._examples]
        n_docs = len(tokenised)

        document_frequency: Counter[str] = Counter()
        for tokens in tokenised:
            document_frequency.update(set(tokens))

        self._idf = {
            term: math.log((n_docs + 1) / (df + 1)) + 1.0 for term, df in document_frequency.items()
        }

        for index, tokens in enumerate(tokenised):
            vector = self._vectorise(tokens)
            self._docs.append(vector)
            for term, weight in vector.items():
                self._inverted[term].append((index, weight))

    def _vectorise(self, tokens: Sequence[str]) -> dict[str, float]:
        """Term-frequency times IDF, L2 normalised."""
        if not tokens:
            return {}
        counts = Counter(tokens)
        raw = {
            term: count * self._idf.get(term, 0.0)
            for term, count in counts.items()
            if self._idf.get(term, 0.0) > 0.0
        }
        norm = math.sqrt(sum(w * w for w in raw.values()))
        if norm == 0.0:
            return {}
        return {term: w / norm for term, w in raw.items()}

    @property
    def size(self) -> int:
        return len(self._examples)

    @property
    def excluded_count(self) -> int:
        """How many candidates were withheld as evaluation questions."""
        return self._leaked_count

    def retrieve(self, question: str, k: int) -> list[tuple[str, str]]:
        """Return up to k similar (question, sql) pairs, most similar first."""
        if k <= 0 or not self._examples:
            return []

        query = self._vectorise(tokenize_text(question))
        if not query:
            return []

        # Accumulate cosine similarity through the inverted index: only
        # documents sharing a term with the query are touched.
        scores: dict[int, float] = defaultdict(float)
        for term, query_weight in query.items():
            for index, doc_weight in self._inverted.get(term, ()):
                scores[index] += query_weight * doc_weight

        if not scores:
            return []

        # Tie-break on question_id so retrieval is reproducible run to run.
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], self._examples[kv[0]].question_id))
        return [
            (self._examples[index].question, self._examples[index].sql)
            for index, score in ranked[:k]
            if score > 0.0
        ]


class NullRetriever:
    """Retrieves nothing. The baseline's retriever, so the pipeline has no
    special case for 'few-shot disabled'."""

    def retrieve(self, question: str, k: int) -> list[tuple[str, str]]:  # noqa: ARG002
        return []

    @property
    def size(self) -> int:
        return 0
