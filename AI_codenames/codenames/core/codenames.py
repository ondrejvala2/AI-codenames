import random

from codenames import constants


class Codenames:
    """A class representing the Codenames game."""

    def __init__(self) -> None:
        words = random.sample(constants.GAME_WORDS, len(constants.GAME_WORDS))
        self.board = words[: constants.BOARD_SIZE]

        # Cumulative slice boundaries derived from config
        team0_end = constants.AGENTS + constants.PLUS_STARTING_AGENTS
        team1_end = team0_end + constants.AGENTS
        civilians_end = team1_end + constants.CIVILIANS

        self.agents_words = (
            set(self.board[:team0_end]),
            set(self.board[team0_end:team1_end]),
        )
        self.civilians = set(self.board[team1_end:civilians_end])
        self.assassins = set(self.board[civilians_end:])

    def display_board(self) -> None:
        print(f"Agents1: {self.agents_words[0]}")
        print(f"Agents2: {self.agents_words[1]}")
        print(f"Civilians: {self.civilians}")
        print(f"Assassins: {self.assassins}")
