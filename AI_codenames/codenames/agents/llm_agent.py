"""LLM-backed Codenames agent.

The agent delegates to an :class:`LLMClient` for both spymaster (clue-giving)
and operative (guessing) roles. On invalid output (unparseable response, stem
conflict, word not on board) it retries up to ``max_retries`` times, feeding a
corrective message back to the model each time.
"""

from typing import Any

from codenames.agents.agent import Agent
from codenames.agents.llm import prompts
from codenames.agents.llm.client import LLMClient
from codenames.agents.llm.openai_client import OpenAIClient
from codenames.agents.llm.parser import LLMParseError, parse_clue, parse_guess
from codenames.agents.llm_config import LLMConfig, llm_config_from_dict
from codenames.constants import STOP_WORD
from codenames.models.exceptions import InvalidClueError
from codenames.utils.stemmer import has_board_stem_conflict, stem


class LLMAgent(Agent):
    """Agent whose clues and guesses come from a language model."""

    def __init__(self, team: str, config: LLMConfig, client: LLMClient) -> None:
        super().__init__(team)
        self.config = config
        self.client = client
        self.clue_attempts = 0
        self.clue_invalid = 0

    def reset_stats(self) -> None:
        self.clue_attempts = 0
        self.clue_invalid = 0

    def give_clue(
        self,
        board: list[str],
        team_words: set[str],
        opponent_words: set[str],
        assassins: set[str],
        used_clues: set[str] | None = None,
    ) -> tuple[str, int]:
        system = self.config.spymaster_prompt or (
            prompts.SPYMASTER_SYSTEM_REASONING
            if self.config.show_reasoning
            else prompts.SPYMASTER_SYSTEM
        )
        user = prompts.SPYMASTER_USER.format(
            board=", ".join(board),
            team_words=", ".join(sorted(team_words)),
            opponent_words=", ".join(sorted(opponent_words)),
            assassins=", ".join(sorted(assassins)),
        )

        last_error = ""
        for attempt in range(self.config.max_retries):
            prompt = user if attempt == 0 else f"{user}\n\n{last_error}"
            response = self.client.complete(
                system=system,
                user=prompt,
                model=self.config.spymaster_model,
                temperature=self.config.temperature,
            )
            self.clue_attempts += 1
            if self.config.show_reasoning:
                print(f"\n[{self.team.upper()} spymaster reasoning]\n{response}\n")
            try:
                clue, count = parse_clue(response)
            except LLMParseError as exc:
                self.clue_invalid += 1
                last_error = (
                    f"Your previous response could not be parsed: {exc} "
                    "Respond with exactly one word and a positive integer, "
                    "for example: ANIMAL 3"
                )
                continue

            if used_clues and clue.lower() in used_clues:
                self.clue_invalid += 1
                last_error = (
                    f"Your previous clue '{clue}' has already been used this game. "
                    "Please pick a different word."
                )
                continue

            conflict = _find_stem_conflict(clue, board)
            if conflict is not None:
                self.clue_invalid += 1
                last_error = (
                    f"Your previous clue '{clue}' shares a stem (or is a substring match) "
                    f"with the board word '{conflict}'. Return a different word whose stem "
                    "does not match any word on the board."
                )
                continue

            return clue, count

        raise InvalidClueError(
            clue if "clue" in locals() else "<unparseable>",
            conflict if "conflict" in locals() and conflict else "<retry-exhausted>",
        )

    def make_guess(
        self,
        board: list[str],
        clue: str,
        count: int,
        guesses_so_far: list[str],
    ) -> str | None:
        system = self.config.operative_prompt or (
            prompts.OPERATIVE_SYSTEM_REASONING
            if self.config.show_reasoning
            else prompts.OPERATIVE_SYSTEM
        )
        user = prompts.OPERATIVE_USER.format(
            board=", ".join(board),
            clue=clue,
            count=count,
            guesses_so_far=", ".join(guesses_so_far) if guesses_so_far else "(none)",
        )

        last_error = ""
        for attempt in range(self.config.max_retries):
            prompt = user if attempt == 0 else f"{user}\n\n{last_error}"
            response = self.client.complete(
                system=system,
                user=prompt,
                model=self.config.operative_model,
                temperature=self.config.temperature,
            )
            if self.config.show_reasoning:
                print(f"\n[{self.team.upper()} operative reasoning]\n{response}\n")
            try:
                guess = parse_guess(response)
            except LLMParseError as exc:
                last_error = (
                    f"Your previous response could not be parsed: {exc} "
                    f"Respond with a single word from the board, or {STOP_WORD}."
                )
                continue

            if guess is None:
                return None

            if guess not in board:
                last_error = (
                    f"Your previous guess '{guess}' is not on the board. "
                    f"Pick a word from this list: {', '.join(board)}."
                )
                continue

            return guess

        return None


def _find_stem_conflict(clue: str, board: list[str]) -> str | None:
    """Return the first board word that conflicts with *clue*, or None."""
    if not has_board_stem_conflict(clue, board):
        return None
    clue_lower = clue.lower()
    clue_stem = stem(clue)
    for word in board:
        word_lower = word.lower()
        if clue_lower == word_lower:
            return word
        if clue_lower in word_lower or word_lower in clue_lower:
            return word
        if stem(word) == clue_stem:
            return word
    return None


def make_llm_agent(team: str, agent_config: dict[str, Any]) -> LLMAgent:
    """Factory used by :func:`codenames.agents.make_agent`."""
    cfg = llm_config_from_dict(agent_config)
    client: LLMClient = OpenAIClient(
        base_url=cfg.base_url,
        api_key_env=cfg.api_key_env,
    )
    return LLMAgent(team, cfg, client)
