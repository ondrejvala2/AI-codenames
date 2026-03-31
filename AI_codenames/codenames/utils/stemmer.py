from nltk.stem import PorterStemmer  # type: ignore[import-untyped]

_stemmer = PorterStemmer()


def stem(word: str) -> str:
    """Return the Porter stem of a word (lowercased)."""
    return str(_stemmer.stem(word.lower()))


def has_board_stem_conflict(clue: str, board: list[str]) -> bool:
    """Return True if the clue shares a stem with any word currently on the board.

    Also catches exact substring matches in either direction (e.g. clue "fish"
    conflicts with board word "STARFISH").
    """
    clue_lower = clue.lower()
    clue_stem = stem(clue)
    for word in board:
        word_lower = word.lower()
        if clue_lower == word_lower:
            return True
        if clue_lower in word_lower or word_lower in clue_lower:
            return True
        if stem(word) == clue_stem:
            return True
    return False
