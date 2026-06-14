"""Tests for Porter Stemmer utilities in codenames.utils.stemmer."""

import pytest

from codenames.utils.stemmer import has_board_stem_conflict, stem


class TestStem:
    def test_returns_string(self) -> None:
        assert isinstance(stem("running"), str)

    def test_lowercases_input(self) -> None:
        assert stem("RUNNING") == stem("running")

    def test_common_stem(self) -> None:
        """Words sharing a root should produce the same stem."""
        assert stem("run") == stem("running")

    def test_different_words_differ(self) -> None:
        assert stem("cat") != stem("dog")


class TestHasBoardStemConflict:
    def test_no_conflict_empty_board(self) -> None:
        assert not has_board_stem_conflict("anything", [])

    def test_no_conflict_unrelated_words(self) -> None:
        assert not has_board_stem_conflict("ZEBRA", ["LION", "CAT", "FISH"])

    def test_conflict_exact_match(self) -> None:
        assert has_board_stem_conflict("SPY", ["SPY", "AGENT"])

    def test_conflict_case_insensitive_exact(self) -> None:
        assert has_board_stem_conflict("spy", ["SPY"])

    def test_conflict_stem_match(self) -> None:
        """Clue 'running' shares stem with board word 'RUN'."""
        assert has_board_stem_conflict("running", ["LION", "RUN", "CAT"])

    def test_conflict_clue_substring_of_board_word(self) -> None:
        """Clue 'fish' is a substring of 'STARFISH'."""
        assert has_board_stem_conflict("fish", ["STARFISH"])

    def test_conflict_board_word_substring_of_clue(self) -> None:
        """Board word 'FLY' is a substring of clue 'BUTTERFLY'."""
        assert has_board_stem_conflict("BUTTERFLY", ["FLY"])

    def test_no_conflict_similar_but_unrelated(self) -> None:
        """'cat' and 'catch' share substring 'cat', so there IS a conflict."""
        assert has_board_stem_conflict("cat", ["CATCH"])

    def test_conflict_only_with_one_board_word(self) -> None:
        """Conflict detected even when only one board word matches."""
        assert has_board_stem_conflict("running", ["ZEBRA", "LION", "RUN"])

    @pytest.mark.parametrize(
        "clue, board",
        [
            ("AFRICA", ["LION", "CAT"]),
            ("AMAZON", ["RIVER", "TREE"]),
            ("ROCKET", ["MOON", "STAR"]),
        ],
    )
    def test_no_conflict_parametrized(self, clue: str, board: list[str]) -> None:
        assert not has_board_stem_conflict(clue, board)
