"""Tests for LLM response parsing."""

import pytest

from codenames.agents.llm.parser import LLMParseError, parse_clue, parse_guess


class TestParseClue:
    def test_simple(self) -> None:
        assert parse_clue("ANIMAL 3") == ("ANIMAL", 3)

    def test_lowercase_uppercased(self) -> None:
        assert parse_clue("animal 3") == ("ANIMAL", 3)

    def test_bold_markdown(self) -> None:
        assert parse_clue("**ANIMAL** 3") == ("ANIMAL", 3)

    def test_colon_prefix(self) -> None:
        assert parse_clue("Clue: ANIMAL 3") == ("ANIMAL", 3)

    def test_parentheses_around_number(self) -> None:
        assert parse_clue("ANIMAL (3)") == ("ANIMAL", 3)

    def test_comma_separator(self) -> None:
        assert parse_clue("ANIMAL, 3") == ("ANIMAL", 3)

    def test_trailing_punctuation(self) -> None:
        assert parse_clue("ANIMAL 3.") == ("ANIMAL", 3)

    def test_code_fence(self) -> None:
        assert parse_clue("```\nANIMAL 3\n```") == ("ANIMAL", 3)

    def test_multiline_picks_last(self) -> None:
        assert parse_clue("Reasoning goes here.\nANIMAL 3") == ("ANIMAL", 3)

    def test_hyphenated_word(self) -> None:
        assert parse_clue("TWO-HEADED 2") == ("TWO-HEADED", 2)

    def test_raises_on_missing_number(self) -> None:
        with pytest.raises(LLMParseError):
            parse_clue("ANIMAL")

    def test_raises_on_zero_count(self) -> None:
        with pytest.raises(LLMParseError):
            parse_clue("ANIMAL 0")

    def test_raises_on_nonsense(self) -> None:
        with pytest.raises(LLMParseError):
            parse_clue("no clue here")


class TestParseGuess:
    def test_simple(self) -> None:
        assert parse_guess("LION") == "LION"

    def test_lowercase_uppercased(self) -> None:
        assert parse_guess("lion") == "LION"

    def test_quoted(self) -> None:
        assert parse_guess('"LION"') == "LION"

    def test_bold(self) -> None:
        assert parse_guess("**LION**") == "LION"

    def test_pass(self) -> None:
        assert parse_guess("PASS") is None

    def test_pass_lowercase(self) -> None:
        assert parse_guess("pass") is None

    def test_multiline_picks_last_word(self) -> None:
        assert parse_guess("I think the answer is LION") == "LION"

    def test_raises_on_empty(self) -> None:
        with pytest.raises(LLMParseError):
            parse_guess("")
