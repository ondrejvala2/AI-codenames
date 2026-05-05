"""Helpers for running Codenames games programmatically in batch experiments."""

from __future__ import annotations

import random

from codenames.agents.agent import Agent
from codenames.core.codenames import Codenames
from codenames.core.game import GameEngine
from codenames.core.team import Team
from codenames.models.result import GameResult


def run_one_game(
    red_agent: Agent,
    blue_agent: Agent,
    seed: int | None = None,
    verbose: bool = False,
    max_turns: int | None = None,
) -> GameResult:
    """Run a single Codenames game and return its result."""
    if seed is not None:
        random.seed(seed)

    codenames = Codenames()
    teams: tuple[Team, Team] = (
        Team("red", set(codenames.agents_words[0]), red_agent, red_agent),
        Team("blue", set(codenames.agents_words[1]), blue_agent, blue_agent),
    )
    engine = GameEngine(codenames, teams, verbose=verbose, max_turns=max_turns)
    return engine.run()
