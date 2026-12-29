"""Result plausibility heuristics."""

from __future__ import annotations

from t2sql.plausibility import check_result


class TestConcerns:
    def test_empty_result_is_flagged(self) -> None:
        concern = check_result([])
        assert concern is not None and concern.code == "empty_result"

    def test_null_aggregate_is_flagged(self) -> None:
        concern = check_result([(None,)])
        assert concern is not None and concern.code == "null_aggregate"

    def test_zero_aggregate_is_flagged(self) -> None:
        concern = check_result([(0,)])
        assert concern is not None and concern.code == "zero_aggregate"

    def test_truncation_is_flagged_first(self) -> None:
        """Truncation usually means a missing join condition, which is a more
        specific diagnosis than anything else here."""
        concern = check_result([(1,)], truncated=True)
        assert concern is not None and concern.code == "truncated"


class TestNoConcern:
    def test_ordinary_rows_pass(self) -> None:
        assert check_result([("Ava",), ("Ben",)]) is None

    def test_nonzero_aggregate_passes(self) -> None:
        assert check_result([(42,)]) is None

    def test_multi_column_single_row_passes(self) -> None:
        assert check_result([("Ava", 34)]) is None

    def test_row_containing_a_null_passes(self) -> None:
        """Only a lone NULL aggregate is suspicious, not any NULL anywhere."""
        assert check_result([("Ava", None), ("Ben", 3)]) is None
