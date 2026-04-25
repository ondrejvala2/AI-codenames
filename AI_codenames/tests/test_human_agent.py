"""Tests for the human terminal-driven agent."""

from typing import Iterator

import pytest

from codenames.agents.human_agent import HumanAgent


def _feed(monkeypatch: pytest.MonkeyPatch, inputs: list[str]) -> None:
    it: Iterator[str] = iter(inputs)
    monkeypatch.setattr("builtins.input", lambda *_a, **_k: next(it))


class TestGiveClue:
    def test_happy_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _feed(monkeypatch, ["animal", "3"])
        agent = HumanAgent("red")
        clue, count = agent.give_clue(["LION", "MOON"], {"LION"}, {"MOON"}, set())
        assert clue == "ANIMAL"
        assert count == 3

    def test_reprompts_on_stem_conflict(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _feed(monkeypatch, ["lions", "animal", "2"])
        agent = HumanAgent("red")
        clue, count = agent.give_clue(["LION"], {"LION"}, set(), set())
        assert clue == "ANIMAL"
        assert count == 2

    def test_reprompts_on_non_alpha(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _feed(monkeypatch, ["123", "animal", "1"])
        agent = HumanAgent("red")
        clue, _ = agent.give_clue(["LION"], {"LION"}, set(), set())
        assert clue == "ANIMAL"

    def test_reprompts_on_bad_count(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _feed(monkeypatch, ["animal", "zero", "animal", "2"])
        agent = HumanAgent("red")
        clue, count = agent.give_clue(["LION"], {"LION"}, set(), set())
        assert clue == "ANIMAL"
        assert count == 2

    def test_reprompts_on_used_clue(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _feed(monkeypatch, ["animal", "zebra", "1"])
        agent = HumanAgent("red")
        clue, _ = agent.give_clue(["LION"], {"LION"}, set(), set(), used_clues={"animal"})
        assert clue == "ZEBRA"


class TestMakeGuess:
    def test_happy_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _feed(monkeypatch, ["lion"])
        agent = HumanAgent("red")
        assert agent.make_guess(["LION", "MOON"], "ANIMAL", 2, []) == "LION"

    def test_blank_passes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _feed(monkeypatch, [""])
        agent = HumanAgent("red")
        assert agent.make_guess(["LION"], "ANIMAL", 1, []) is None

    def test_reprompts_on_word_not_on_board(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _feed(monkeypatch, ["elephant", "lion"])
        agent = HumanAgent("red")
        assert agent.make_guess(["LION", "MOON"], "ANIMAL", 2, []) == "LION"
