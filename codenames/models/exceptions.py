class InvalidClueError(Exception):
    """Raised when a spymaster gives a clue that shares a stem with a board word."""

    def __init__(self, clue: str, conflicting_word: str) -> None:
        self.clue = clue
        self.conflicting_word = conflicting_word
        super().__init__(
            f"Invalid clue '{clue}': shares a stem with board word '{conflicting_word}'"
        )


class GameStalledError(Exception):
    """Raised when a game exceeds its max-turn budget without anyone winning.

    Typically means both teams kept passing (operative says STOP, no words
    removed from board) and the game would otherwise loop forever.
    """

    def __init__(self, max_turns: int) -> None:
        self.max_turns = max_turns
        super().__init__(f"Game stalled after {max_turns} turns without a winner")
