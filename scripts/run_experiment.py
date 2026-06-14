"""Batch experiment: run N games per agent type and print a summary table.

Edit the constants at the top of this file to change the number of games or
agent-specific parameters.

When a new agent type is added to AgentType / make_agent(), add its entry to
AGENT_CONFIGS below so it is included automatically in future experiments.

Usage:
    uv run python scripts/run_experiment.py
"""

from __future__ import annotations

import random
from typing import Any

from codenames.agents import AgentType, make_agent
from codenames.core.codenames import Codenames
from codenames.core.game import GameEngine
from codenames.core.team import Team
from codenames.models.result import GameResult

# ──────────────────────────────────────────────────────────────────────────────
# Experiment constants — edit these to change experiment parameters.
# ──────────────────────────────────────────────────────────────────────────────

N_GAMES: int = 50  # number of games to run per agent configuration

# Map agent-type name → kwargs forwarded to make_agent().
# When adding a new agent, add its configuration entry here.
# NOTE: Keep in sync with AgentType in codenames/agents/__init__.py.
AGENT_CONFIGS: dict[str, dict[str, Any]] = {
    # "word2vec": {
    #     "model_path": "word2vec-google-news-300",
    #     "center_method": "mean",
    #     "similarity_metric": "cosine",
    #     "use_faiss": False,
    #     "top_k_candidates": 100,
    #     "max_clue_count": 20,
    #     "max_clue_words": 500_000,
    # },
    "math": {},
    # "llm": {
    #     "provider": "openai",
    #     "spymaster_model": "gpt-4o",
    #     "operative_model": "gpt-4o-mini",
    #     "temperature": 0.7,
    #     "max_retries": 3,
    # },
    # "human": {},  # not meaningful in batch experiments — requires terminal I/O
    # "new_agent": {},  ← added here when a new AgentType is registered
}

# ──────────────────────────────────────────────────────────────────────────────


def run_games(agent_name: str, agent_cfg: dict[str, Any], n_games: int) -> list[GameResult]:
    """Run *n_games* games with both teams using *agent_name*.

    Agents are created once and reused across games to avoid reloading expensive
    resources (e.g. word2vec model) on every iteration.
    """
    agent_type = AgentType(agent_name)

    print(f"  Loading '{agent_name}' agents…")
    red_agent = make_agent(agent_type, "red", agent_cfg)
    blue_agent = make_agent(agent_type, "blue", agent_cfg)

    results: list[GameResult] = []
    for i in range(n_games):
        seed = random.randint(0, 2**32 - 1)
        random.seed(seed)

        codenames = Codenames()
        teams: tuple[Team, Team] = (
            Team("red", set(codenames.agents_words[0]), red_agent, red_agent),
            Team("blue", set(codenames.agents_words[1]), blue_agent, blue_agent),
        )

        engine = GameEngine(codenames, teams, verbose=False)
        result = engine.run()
        results.append(result)

        suffix = "s" if result.rounds != 1 else ""
        print(
            f"  Game {i + 1:>{len(str(n_games))}}/{n_games}: "
            f"{result.winner.upper()} wins in {result.rounds} round{suffix}"
        )

    return results


def print_table(summaries: list[dict[str, Any]]) -> None:
    """Render a fixed-width summary table to stdout."""
    col_agent = max(len(str(s["agent"])) for s in summaries)
    col_agent = max(col_agent, 5)  # minimum width for "Agent" header

    header = (
        f"{'Agent':<{col_agent}}  {'Games':>5}  {'Red Wins':>8}"
        f"  {'Blue Wins':>9}  {'Mean Rounds':>11}"
    )
    sep = "-" * len(header)

    print()
    print(sep)
    print(header)
    print(sep)
    for row in summaries:
        print(
            f"{row['agent']:<{col_agent}}  {row['games']:>5}  {row['red_wins']:>8}"
            f"  {row['blue_wins']:>9}  {row['mean_rounds']:>11.2f}"
        )
    print(sep)


def main() -> None:
    """Run the experiment for every entry in AGENT_CONFIGS and print results."""
    summaries: list[dict[str, Any]] = []

    for agent_name, agent_cfg in AGENT_CONFIGS.items():
        print(f"\n=== {agent_name.upper()} agent ({N_GAMES} games) ===")
        results = run_games(agent_name, agent_cfg, N_GAMES)

        red_wins = sum(1 for r in results if r.winner == "red")
        blue_wins = sum(1 for r in results if r.winner == "blue")
        mean_rounds = sum(r.rounds for r in results) / len(results)

        summaries.append(
            {
                "agent": agent_name,
                "games": N_GAMES,
                "red_wins": red_wins,
                "blue_wins": blue_wins,
                "mean_rounds": mean_rounds,
            }
        )

    print_table(summaries)


if __name__ == "__main__":
    main()
