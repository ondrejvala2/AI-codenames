"""Tests for terminal board rendering."""

import re

from codenames.ui.terminal import render_operative_view, render_spymaster_view

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _strip(text: str) -> str:
    return _ANSI.sub("", text)


def test_spymaster_view_contains_all_board_words() -> None:
    board = [f"W{i}" for i in range(25)]
    rendered = _strip(
        render_spymaster_view(
            board,
            team="red",
            team_words={"W0", "W1"},
            opponent_words={"W2"},
            assassins={"W3"},
        )
    )
    for word in board:
        assert word in rendered


def test_spymaster_view_has_header_with_team() -> None:
    rendered = _strip(
        render_spymaster_view(
            ["A", "B"], team="blue", team_words=set(), opponent_words=set(), assassins=set()
        )
    )
    assert "SPYMASTER VIEW" in rendered
    assert "BLUE" in rendered


def test_operative_view_shows_clue_and_guesses() -> None:
    rendered = _strip(
        render_operative_view(
            ["LION", "MOON"], team="red", clue="ANIMAL", count=2, guesses_so_far=["TIGER"]
        )
    )
    assert "ANIMAL" in rendered
    assert "2" in rendered
    assert "TIGER" in rendered
    assert "LION" in rendered


def test_operative_view_handles_no_guesses() -> None:
    rendered = _strip(
        render_operative_view(["LION"], team="red", clue="ANIMAL", count=1, guesses_so_far=[])
    )
    assert "none" in rendered.lower()
