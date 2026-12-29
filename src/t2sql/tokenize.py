"""Identifier and text tokenisation shared by schema linking and retrieval.

Database identifiers carry their meaning in their shape: `singerId`,
`singer_id` and `SINGER_ID` all mean the same thing, and all have to match the
word "singer" in a question.

Questions are also written in the plural where schemas are written in the
singular - "how many singers" against a `singer` table, "titles of songs"
against `song.title`. Without folding those together, lexical matching scores
zero on most real questions, so a light suffix stemmer is applied to both
sides. It is deliberately crude: over-stemming costs a little precision, while
under-stemming made schema linking a no-op.
"""

from __future__ import annotations

import re

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_NON_WORD = re.compile(r"[^A-Za-z0-9]+")

# Words carrying no signal for matching a question to a table.
STOPWORDS = frozenset(
    (
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "from",
        "by",
        "with",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "how",
        "many",
        "much",
        "list",
        "show",
        "give",
        "find",
        "tell",
        "me",
        "please",
        "all",
        "any",
        "each",
        "every",
        "some",
        "there",
        "that",
        "this",
        "these",
        "those",
        "do",
        "does",
        "did",
        "can",
        "could",
        "return",
        "more",
        "less",
        "than",
        "then",
        "also",
        "if",
        "it",
        "its",
        "their",
        "his",
        "her",
        "as",
    )
)

# Irregulars worth handling; the long tail is not worth the complexity.
_IRREGULAR = {
    "people": "person",
    "children": "child",
    "men": "man",
    "women": "woman",
    "countries": "country",
    "companies": "company",
    "categories": "category",
    "cities": "city",
    "data": "datum",
}


def stem(token: str) -> str:
    """Fold a token towards a singular stem.

    Only touches plural-looking suffixes, and never shortens a token below
    three characters, which protects identifiers like `os` and `is`.
    """
    if token in _IRREGULAR:
        return _IRREGULAR[token]
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ses") or token.endswith("xes") or token.endswith("zes"):
        return token[:-2]
    if token.endswith("es") and len(token) > 4 and not token.endswith("ees"):
        # "names" -> "name" reads better than "nam", so only drop "es" when the
        # stem would not end in a consonant cluster that needs the e.
        trimmed = token[:-1]
        return trimmed if trimmed.endswith("e") else token[:-2]
    if token.endswith("s") and not token.endswith("ss") and not token.endswith("us"):
        return token[:-1]
    return token


def split_identifier(identifier: str, *, apply_stem: bool = True) -> list[str]:
    """Split a database identifier into lowercase word parts."""
    spaced = _CAMEL_BOUNDARY.sub(" ", identifier)
    parts = _NON_WORD.sub(" ", spaced).split()
    tokens = [p.lower() for p in parts if p]
    return [stem(t) for t in tokens] if apply_stem else tokens


def tokenize_text(text: str, *, drop_stopwords: bool = True, apply_stem: bool = True) -> list[str]:
    """Split free text into lowercase tokens."""
    parts = _NON_WORD.sub(" ", text).split()
    tokens = [p.lower() for p in parts if p]
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [stem(t) for t in tokens] if apply_stem else tokens
