"""Human-in-the-loop agent driven by terminal I/O.

The board is rendered before each decision; the user types the clue or guess
at a prompt. Invalid input re-prompts with a clear explanation.
"""

from typing import Any

from codenames.agents.agent import Agent
from codenames.ui.terminal import render_operative_view, render_spymaster_view
from codenames.utils.stemmer import has_board_stem_conflict


class HumanAgent(Agent):
    """Agent that delegates clues and guesses to the human at the terminal."""

    def give_clue(
        self,
        board: list[str],
        team_words: set[str],
        opponent_words: set[str],
        assassins: set[str],
        used_clues: set[str] | None = None,
    ) -> tuple[str, int]:
        print()
        print(render_spymaster_view(board, self.team, team_words, opponent_words, assassins))
        print()
        while True:
            clue_raw = input(f"[{self.team.upper()} spymaster] Clue word: ").strip()
            if not clue_raw or not clue_raw.replace("-", "").replace("'", "").isalpha():
                print("  Clue must be a single word (letters only). Try again.")
                continue
            clue = clue_raw.upper()
            if used_clues and clue.lower() in used_clues:
                print(f"  The clue '{clue}' has already been used. Try again.")
                continue
            if has_board_stem_conflict(clue, board):
                print(f"  The clue '{clue}' conflicts with a word on the board. Try again.")
                continue

            count_raw = input(f"[{self.team.upper()} spymaster] Count: ").strip()
            if not count_raw.isdigit() or int(count_raw) < 1:
                print("  Count must be a positive integer. Try again.")
                continue
            return clue, int(count_raw)

    def make_guess(
        self,
        board: list[str],
        clue: str,
        count: int,
        guesses_so_far: list[str],
    ) -> str | None:
        print()
        print(render_operative_view(board, self.team, clue, count, guesses_so_far))
        print()
        while True:
            raw = input(f"[{self.team.upper()} operative] Guess (blank to pass): ").strip()
            if not raw:
                return None
            guess = raw.upper()
            if guess not in board:
                print(f"  '{guess}' is not on the board. Try again.")
                continue
            return guess


def make_human_agent(team: str, agent_config: dict[str, Any]) -> HumanAgent:
    """Factory used by :func:`codenames.agents.make_agent`."""
    del agent_config  # human agent has no configuration
    return HumanAgent(team)
