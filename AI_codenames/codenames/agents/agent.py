from abc import ABC, abstractmethod

from codenames.utils.stemmer import has_board_stem_conflict


class Agent(ABC):
    """Abstract base class for Codenames agents."""

    def __init__(self, team: str) -> None:
        self.team = team

    def _is_valid_clue(
        self, clue: str, board: list[str], used_clues: set[str] | None = None
    ) -> bool:
        """Return True if the clue has no stem conflict with any board word and hasn't been used."""
        if used_clues and clue.lower() in used_clues:
            return False
        return not has_board_stem_conflict(clue, board)

    @abstractmethod
    def give_clue(
        self,
        board: list[str],
        team_words: set[str],
        opponent_words: set[str],
        assassins: set[str],
        used_clues: set[str] | None = None,
    ) -> tuple[str, int]:
        """Generate a clue word and count for the spymaster role.

        Args:
            board: All visible words on the board.
            team_words: Words belonging to this agent's team.
            opponent_words: Words belonging to the opposing team.
            assassins: Words that immediately lose the game if guessed.

        Returns:
            A tuple of (clue_word, count).
        """

    @abstractmethod
    def make_guess(
        self,
        board: list[str],
        clue: str,
        count: int,
        guesses_so_far: list[str],
    ) -> str | None:
        """Select a word from the board based on the spymaster's clue.

        Called once per guess attempt within a turn. Return None to pass
        (stop guessing early).

        Args:
            board: All visible words remaining on the board.
            clue: The clue word given by the spymaster.
            count: The number of words the clue relates to.
            guesses_so_far: Words already guessed this turn.

        Returns:
            The guessed word from the board, or None to end the turn.
        """
