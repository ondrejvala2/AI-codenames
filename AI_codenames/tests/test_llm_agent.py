"""Tests for the LLM-backed agent using a fake client (no network)."""

import pytest

from codenames.agents.llm_agent import LLMAgent
from codenames.agents.llm_config import LLMConfig
from codenames.models.exceptions import InvalidClueError


class FakeClient:
    """LLMClient stub that returns canned responses in order."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, str]] = []

    def complete(self, system: str, user: str, model: str, temperature: float | None) -> str:
        self.calls.append({"system": system, "user": user, "model": model})
        if not self.responses:
            raise AssertionError("FakeClient ran out of responses")
        return self.responses.pop(0)


def _config(max_retries: int = 3) -> LLMConfig:
    return LLMConfig(
        spymaster_model="gpt-test",
        operative_model="gpt-test",
        max_retries=max_retries,
    )


class TestGiveClue:
    def test_happy_path(self) -> None:
        client = FakeClient(["ANIMAL 3"])
        agent = LLMAgent("red", _config(), client)
        board = ["LION", "TIGER", "MOON", "SHIP", "APPLE"]
        clue, count = agent.give_clue(board, {"LION", "TIGER"}, {"MOON"}, {"APPLE"})
        assert clue == "ANIMAL"
        assert count == 3

    def test_retries_on_stem_conflict(self) -> None:
        """First response shares a stem with a board word; second is valid."""
        client = FakeClient(["LIONS 2", "ANIMAL 2"])
        agent = LLMAgent("red", _config(), client)
        board = ["LION", "TIGER", "MOON"]
        clue, count = agent.give_clue(board, {"LION"}, {"MOON"}, {"TIGER"})
        assert clue == "ANIMAL"
        assert count == 2
        assert len(client.calls) == 2
        # Retry prompt explains the conflict to the model.
        assert "LIONS" in client.calls[1]["user"]
        assert "LION" in client.calls[1]["user"]

    def test_retries_on_unparseable(self) -> None:
        client = FakeClient(["nonsense response", "ANIMAL 1"])
        agent = LLMAgent("red", _config(), client)
        clue, count = agent.give_clue(["LION"], {"LION"}, set(), set())
        assert clue == "ANIMAL"
        assert count == 1

    def test_three_strikes_raises(self) -> None:
        client = FakeClient(["LIONS 2", "LIONESS 2", "LIONHEART 2"])
        agent = LLMAgent("red", _config(max_retries=3), client)
        with pytest.raises(InvalidClueError):
            agent.give_clue(["LION"], {"LION"}, set(), set())

    def test_clue_counters_happy_path(self) -> None:
        client = FakeClient(["ANIMAL 2"])
        agent = LLMAgent("red", _config(), client)
        agent.give_clue(["LION", "MOON"], {"LION"}, {"MOON"}, set())
        assert agent.clue_attempts == 1
        assert agent.clue_invalid == 0

    def test_clue_counters_count_each_kind_of_invalid(self) -> None:
        # parse failure → stem conflict → used clue → success
        client = FakeClient(["nonsense", "LIONS 2", "ZEBRA 2", "ANIMAL 2"])
        agent = LLMAgent("red", _config(max_retries=5), client)
        agent.give_clue(
            ["LION", "MOON"],
            {"LION"},
            {"MOON"},
            set(),
            used_clues={"zebra"},
        )
        assert agent.clue_attempts == 4
        assert agent.clue_invalid == 3

    def test_clue_counters_on_retry_exhaustion(self) -> None:
        client = FakeClient(["LIONS 2", "LIONESS 2", "LIONHEART 2"])
        agent = LLMAgent("red", _config(max_retries=3), client)
        with pytest.raises(InvalidClueError):
            agent.give_clue(["LION"], {"LION"}, set(), set())
        assert agent.clue_attempts == 3
        assert agent.clue_invalid == 3

    def test_reset_stats(self) -> None:
        client = FakeClient(["LIONS 2", "ANIMAL 2"])
        agent = LLMAgent("red", _config(), client)
        agent.give_clue(["LION"], {"LION"}, set(), set())
        assert agent.clue_attempts == 2
        assert agent.clue_invalid == 1
        agent.reset_stats()
        assert agent.clue_attempts == 0
        assert agent.clue_invalid == 0

    def test_show_reasoning_prints_response(self, capsys: pytest.CaptureFixture[str]) -> None:
        client = FakeClient(["I'll target LION with the ANIMAL concept.\nANIMAL 1"])
        cfg = LLMConfig(spymaster_model="x", operative_model="x", show_reasoning=True)
        agent = LLMAgent("red", cfg, client)
        clue, _ = agent.give_clue(["LION", "MOON"], {"LION"}, set(), set())
        assert clue == "ANIMAL"
        captured = capsys.readouterr().out
        assert "RED spymaster reasoning" in captured
        assert "ANIMAL concept" in captured


class TestMakeGuess:
    def test_happy_path(self) -> None:
        client = FakeClient(["LION"])
        agent = LLMAgent("red", _config(), client)
        guess = agent.make_guess(["LION", "MOON"], "ANIMAL", 2, [])
        assert guess == "LION"

    def test_stop(self) -> None:
        client = FakeClient(["STOP"])
        agent = LLMAgent("red", _config(), client)
        assert agent.make_guess(["LION"], "ANIMAL", 1, []) is None

    def test_retries_when_word_not_on_board(self) -> None:
        client = FakeClient(["ELEPHANT", "LION"])
        agent = LLMAgent("red", _config(), client)
        guess = agent.make_guess(["LION", "MOON"], "ANIMAL", 2, [])
        assert guess == "LION"
        assert "ELEPHANT" in client.calls[1]["user"]

    def test_returns_none_after_exhausting_retries(self) -> None:
        client = FakeClient(["ZEBRA", "ELEPHANT", "GIRAFFE"])
        agent = LLMAgent("red", _config(max_retries=3), client)
        assert agent.make_guess(["LION", "MOON"], "ANIMAL", 2, []) is None
