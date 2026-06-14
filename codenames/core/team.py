from codenames.agents.agent import Agent


class Team:
    """Represents a Codenames team with a spymaster and an operative."""

    def __init__(
        self,
        name: str,
        words: set[str],
        spymaster: Agent,
        operative: Agent,
    ) -> None:
        self.name = name
        self.words = words
        self.spymaster = spymaster
        self.operative = operative

    def play_turn(
        self,
        board: list[str],
        opponent_words: set[str],
        assassins: set[str],
    ) -> tuple[str, int, list[str]]:
        """Execute a full turn: generate a clue then collect guesses.

        The operative guesses up to count + 1 times and can stop early by
        returning None from make_guess.

        Args:
            board: All visible words currently on the board.
            opponent_words: Words belonging to the opposing team.
            assassins: Words that immediately lose the game if guessed.

        Returns:
            A tuple of (clue, count, guesses) to be processed by the game engine.
        """
        clue, count = self.spymaster.give_clue(board, self.words, opponent_words, assassins)

        guesses: list[str] = []
        remaining = list(board)

        for _ in range(count + 1):
            guess = self.operative.make_guess(remaining, clue, count, guesses)
            if guess is None:
                break
            guesses.append(guess)
            remaining = [w for w in remaining if w != guess]

        return clue, count, guesses
