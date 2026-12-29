"""Schema linking: does it keep the right tables and drop the rest?"""

from __future__ import annotations

import pytest

from t2sql.schema_linking import foreign_key_neighbours, link_schema
from t2sql.tokenize import split_identifier, stem, tokenize_text

DDL = {
    "singer": (
        "CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, country TEXT, age INTEGER)"
    ),
    "song": (
        "CREATE TABLE song (song_id INTEGER PRIMARY KEY, "
        "singer_id INTEGER REFERENCES singer(singer_id), title TEXT)"
    ),
    "stadium": (
        "CREATE TABLE stadium (stadium_id INTEGER PRIMARY KEY, location TEXT, capacity INTEGER)"
    ),
    "concert": (
        "CREATE TABLE concert (concert_id INTEGER PRIMARY KEY, "
        "stadium_id INTEGER REFERENCES stadium(stadium_id), year INTEGER)"
    ),
    "award": "CREATE TABLE award (award_id INTEGER PRIMARY KEY, prize TEXT)",
}


class TestStemming:
    """Questions are plural, schemas are singular. Without folding these
    together, lexical linking scores zero on most real questions."""

    @pytest.mark.parametrize(
        ("word", "expected"),
        [
            ("songs", "song"),
            ("singers", "singer"),
            ("titles", "title"),
            ("countries", "country"),
            ("people", "person"),
            ("boxes", "box"),
            ("address", "address"),
            ("status", "status"),
            ("os", "os"),
        ],
    )
    def test_stem(self, word: str, expected: str) -> None:
        assert stem(word) == expected

    def test_camel_case_identifier(self) -> None:
        assert split_identifier("singerId") == ["singer", "id"]

    def test_snake_case_identifier(self) -> None:
        assert split_identifier("net_worth") == ["net", "worth"]

    def test_stopwords_dropped(self) -> None:
        assert "the" not in tokenize_text("what are the names")


class TestTableSelection:
    def test_picks_the_relevant_tables(self) -> None:
        linked = link_schema(DDL, "What are the titles of songs by singers?", max_tables=2)
        assert set(linked.tables) == {"singer", "song"}

    def test_drops_irrelevant_tables(self) -> None:
        linked = link_schema(DDL, "What are the titles of songs by singers?", max_tables=2)
        assert "award" not in linked.tables
        assert linked.kept_fraction < 1.0

    def test_no_lexical_match_falls_back_to_full_schema(self) -> None:
        """A wrong subset guarantees failure; the full schema only costs tokens."""
        linked = link_schema(DDL, "qqq zzz nonsense", max_tables=2)
        assert linked.tables == sorted(DDL)

    def test_budget_larger_than_schema_keeps_everything(self) -> None:
        linked = link_schema(DDL, "songs", max_tables=99)
        assert linked.tables == sorted(DDL)

    def test_empty_schema(self) -> None:
        linked = link_schema({}, "anything")
        assert linked.tables == []

    def test_deterministic(self) -> None:
        a = link_schema(DDL, "singers and songs", max_tables=3)
        b = link_schema(DDL, "singers and songs", max_tables=3)
        assert a.tables == b.tables

    def test_evidence_contributes(self) -> None:
        with_evidence = link_schema(
            DDL, "How many prizes?", evidence="prize refers to award", max_tables=1
        )
        assert "award" in with_evidence.tables


class TestForeignKeyExpansion:
    def test_forward_reference(self) -> None:
        assert "singer" in foreign_key_neighbours(DDL, {"song"})

    def test_reverse_reference(self) -> None:
        """A table pointing AT the selected one is just as relevant to a join."""
        assert "song" in foreign_key_neighbours(DDL, {"singer"})

    def test_unrelated_table_is_not_a_neighbour(self) -> None:
        assert "award" not in foreign_key_neighbours(DDL, {"singer"})

    def test_expansion_pulls_in_the_join_target(self) -> None:
        linked = link_schema(DDL, "How many concerts?", max_tables=2)
        assert "concert" in linked.tables
        assert "stadium" in linked.tables
        assert "stadium" in linked.expanded_by_foreign_key

    def test_expansion_can_be_disabled(self) -> None:
        linked = link_schema(DDL, "How many concerts?", max_tables=1, expand_foreign_keys=False)
        assert linked.expanded_by_foreign_key == []
