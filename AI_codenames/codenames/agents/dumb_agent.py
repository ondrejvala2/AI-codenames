import random

from codenames import constants
from codenames.agents.agent import Agent


class DumbAgent(Agent):
    """A random agent that gives random clues and makes random guesses."""

    def give_clue(
        self,
        board: list[str],
        team_words: set[str],
        opponent_words: set[str],
        assassins: set[str],
        used_clues: set[str] | None = None,
    ) -> tuple[str, int]:
        """Give a random clue word (not on the board) and a random count."""
        candidates = [w for w in constants.GAME_WORDS if self._is_valid_clue(w, board)]
        clue = random.choice(candidates) if candidates else "UNKNOWN"
        remaining_team_words = team_words & set(board)
        count = random.randint(1, max(1, min(3, len(remaining_team_words))))
        return clue, count

    def make_guess(
        self,
        board: list[str],
        clue: str,
        count: int,
        guesses_so_far: list[str],
    ) -> str | None:
        """Guess a random word from the board, or pass with 20% probability."""
        if not board or random.random() < 0.2:
            return None
        return random.choice(board)
