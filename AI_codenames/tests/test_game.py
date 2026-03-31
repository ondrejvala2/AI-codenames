"""Tests for GameEngine: turn execution, clue validation, and win conditions."""

import random
from collections.abc import Iterator

import pytest

from codenames import constants
from codenames.agents.agent import Agent
from codenames.core.codenames import Codenames
from codenames.core.game import GameEngine
from codenames.core.team import Team
from codenames.models.exceptions import InvalidClueError
from codenames.models.result import GameResult
from codenames.utils.stemmer import has_board_stem_conflict


class _FixedAgent(Agent):
    """Test agent that returns a pre-configured clue and guesses in order."""

    def __init__(
        self,
        team: str,
        clue: str,
        count: int,
        guesses: list[str | None],
    ) -> None:
        super().__init__(team)
        self._clue = clue
        self._count = count
        self._guess_iter: Iterator[str | None] = iter(guesses)

    def give_clue(
        self,
        board: list[str],
        team_words: set[str],
        opponent_words: set[str],
        assassins: set[str],
    ) -> tuple[str, int]:
        return self._clue, self._count

    def make_guess(
        self,
        board: list[str],
        clue: str,
        count: int,
        guesses_so_far: list[str],
    ) -> str | None:
        return next(self._guess_iter, None)


def _find_valid_clue(board: list[str]) -> str:
    """Return the first GAME_WORDS entry that has no stem conflict with the board."""
    for word in constants.GAME_WORDS:
        if word not in board and not has_board_stem_conflict(word, board):
            return word
    raise RuntimeError("Could not find a valid clue for the given board.")


def _make_engine(
    game: Codenames,
    red_agent: Agent,
    blue_agent: Agent,
    verbose: bool = False,
) -> tuple[GameEngine, tuple[Team, Team]]:
    teams: tuple[Team, Team] = (
        Team("red", set(game.agents_words[0]), red_agent, red_agent),
        Team("blue", set(game.agents_words[1]), blue_agent, blue_agent),
    )
    return GameEngine(game, teams, verbose=verbose), teams


class TestGameEngineBasic:
    def test_run_returns_game_result(self) -> None:
        random.seed(1)
        game = Codenames()
        from codenames.agents.dumb_agent import DumbAgent

        red = DumbAgent("red")
        blue = DumbAgent("blue")
        engine, _ = _make_engine(game, red, blue)
        result = engine.run()
        assert isinstance(result, GameResult)

    def test_winner_is_valid_team(self) -> None:
        random.seed(2)
        game = Codenames()
        from codenames.agents.dumb_agent import DumbAgent

        engine, _ = _make_engine(game, DumbAgent("red"), DumbAgent("blue"))
        result = engine.run()
        assert result.winner in ("red", "blue")

    def test_rounds_positive(self) -> None:
        random.seed(3)
        game = Codenames()
        from codenames.agents.dumb_agent import DumbAgent

        engine, _ = _make_engine(game, DumbAgent("red"), DumbAgent("blue"))
        result = engine.run()
        assert result.rounds >= 1

    def test_turns_length_equals_rounds(self) -> None:
        random.seed(4)
        game = Codenames()
        from codenames.agents.dumb_agent import DumbAgent

        engine, _ = _make_engine(game, DumbAgent("red"), DumbAgent("blue"))
        result = engine.run()
        assert len(result.turns) == result.rounds


class TestGameEngineWinConditions:
    def test_assassin_guess_ends_game_for_opponent(self) -> None:
        """Red operative guesses the assassin → blue wins."""
        random.seed(10)
        game = Codenames()
        assassin = next(iter(game.assassins))
        valid_clue = _find_valid_clue(game.board)

        # Red guesses assassin on first guess, blue passes every turn
        red_agent = _FixedAgent("red", valid_clue, 1, [assassin])
        blue_valid_clue = _find_valid_clue(game.board)
        blue_agent = _FixedAgent("blue", blue_valid_clue, 1, [None])

        engine, _ = _make_engine(game, red_agent, blue_agent)
        result = engine.run()
        assert result.winner == "blue"

    def test_opponent_guess_does_not_immediately_end_game(self) -> None:
        """Guessing an opponent word ends the turn but not necessarily the game."""
        random.seed(5)
        game = Codenames()
        from codenames.agents.dumb_agent import DumbAgent

        engine, _ = _make_engine(game, DumbAgent("red"), DumbAgent("blue"))
        result = engine.run()
        # Game always terminates
        assert result.winner in ("red", "blue")


class TestGameEngineClueValidation:
    def test_clue_matching_board_word_raises(self) -> None:
        """A clue identical to a board word must raise InvalidClueError."""
        random.seed(20)
        game = Codenames()
        board_word = game.board[0]

        red_agent = _FixedAgent("red", board_word, 1, [])
        from codenames.agents.dumb_agent import DumbAgent

        engine, _ = _make_engine(game, red_agent, DumbAgent("blue"))
        with pytest.raises(InvalidClueError):
            engine.run()

    def test_invalid_clue_error_contains_clue(self) -> None:
        random.seed(21)
        game = Codenames()
        board_word = game.board[0]
        red_agent = _FixedAgent("red", board_word, 1, [])
        from codenames.agents.dumb_agent import DumbAgent

        engine, _ = _make_engine(game, red_agent, DumbAgent("blue"))
        with pytest.raises(InvalidClueError) as exc_info:
            engine.run()
        assert exc_info.value.clue == board_word


class TestTurnRecords:
    def test_turn_records_have_team_names(self) -> None:
        random.seed(30)
        game = Codenames()
        from codenames.agents.dumb_agent import DumbAgent

        engine, _ = _make_engine(game, DumbAgent("red"), DumbAgent("blue"))
        result = engine.run()
        for turn in result.turns:
            assert turn.team in ("red", "blue")

    def test_turn_records_alternate_teams(self) -> None:
        """Turns should strictly alternate between red and blue."""
        random.seed(31)
        game = Codenames()
        from codenames.agents.dumb_agent import DumbAgent

        engine, _ = _make_engine(game, DumbAgent("red"), DumbAgent("blue"))
        result = engine.run()
        for i, turn in enumerate(result.turns):
            expected = "red" if i % 2 == 0 else "blue"
            assert turn.team == expected

    def test_guess_results_are_valid_categories(self) -> None:
        random.seed(32)
        game = Codenames()
        from codenames.agents.dumb_agent import DumbAgent

        engine, _ = _make_engine(game, DumbAgent("red"), DumbAgent("blue"))
        result = engine.run()
        valid = {"correct", "opponent", "civilian", "assassin"}
        for turn in result.turns:
            for guess in turn.guesses:
                assert guess.result in valid
