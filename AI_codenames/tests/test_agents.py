"""Tests for DumbAgent and the make_agent factory."""

import random

from codenames.agents import AgentType, make_agent
from codenames.agents.dumb_agent import DumbAgent
from codenames.utils.stemmer import has_board_stem_conflict


class TestDumbAgentGiveClue:
    def _board(self) -> list[str]:
        return ["AFRICA", "AGENT", "AIR", "ALIEN", "ALPS", "AMAZON", "AMBULANCE"]

    def test_clue_not_on_board(self) -> None:
        random.seed(0)
        agent = DumbAgent("red")
        board = self._board()
        clue, _ = agent.give_clue(board, {"AFRICA"}, {"AGENT"}, {"AIR"})
        assert clue not in board

    def test_clue_has_no_stem_conflict(self) -> None:
        random.seed(0)
        agent = DumbAgent("red")
        board = self._board()
        clue, _ = agent.give_clue(board, {"AFRICA"}, {"AGENT"}, {"AIR"})
        assert not has_board_stem_conflict(clue, board)

    def test_count_at_least_one(self) -> None:
        random.seed(0)
        agent = DumbAgent("red")
        board = self._board()
        _, count = agent.give_clue(board, {"AFRICA", "AGENT"}, {"AIR"}, {"ALIEN"})
        assert count >= 1

    def test_count_at_most_three(self) -> None:
        random.seed(0)
        agent = DumbAgent("red")
        board = self._board()
        _, count = agent.give_clue(board, {"AFRICA", "AGENT"}, {"AIR"}, {"ALIEN"})
        assert count <= 3

    def test_count_bounded_by_remaining_team_words(self) -> None:
        """Count must not exceed the number of team words still on the board."""
        random.seed(0)
        agent = DumbAgent("red")
        board = self._board()
        team_words = {"AFRICA"}  # only 1 team word on board
        _, count = agent.give_clue(board, team_words, {"AGENT"}, {"AIR"})
        assert count <= len(team_words & set(board))


class TestDumbAgentMakeGuess:
    def test_returns_board_word_or_none(self) -> None:
        random.seed(0)
        agent = DumbAgent("red")
        board = ["AFRICA", "AGENT", "AIR"]
        guess = agent.make_guess(board, "CLUE", 1, [])
        assert guess is None or guess in board

    def test_empty_board_returns_none(self) -> None:
        agent = DumbAgent("red")
        result = agent.make_guess([], "CLUE", 1, [])
        assert result is None

    def test_single_word_board_returns_it_or_none(self) -> None:
        random.seed(7)
        agent = DumbAgent("red")
        results = {agent.make_guess(["AFRICA"], "X", 1, []) for _ in range(20)}
        # Should return "AFRICA" at least once (80% probability per call)
        assert "AFRICA" in results


class TestMakeAgentFactory:
    def test_dumb_type_returns_dumb_agent(self) -> None:
        agent = make_agent(AgentType.dumb, "red")
        assert isinstance(agent, DumbAgent)

    def test_agent_has_correct_team(self) -> None:
        agent = make_agent(AgentType.dumb, "blue")
        assert agent.team == "blue"
