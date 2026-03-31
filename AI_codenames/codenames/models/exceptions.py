class InvalidClueError(Exception):
    """Raised when a spymaster gives a clue that shares a stem with a board word."""

    def __init__(self, clue: str, conflicting_word: str) -> None:
        self.clue = clue
        self.conflicting_word = conflicting_word
        super().__init__(
            f"Invalid clue '{clue}': shares a stem with board word '{conflicting_word}'"
        )
