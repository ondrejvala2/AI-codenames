"""Sweep Codenames self-play games across every chat-capable e-Infra model.

For each model in EINFRA_CHAT_MODELS, run N self-play games where both teams
use the same model as spymaster and operative, then print a summary table
comparing win/round statistics across models.

Requires the EINFRA_API_KEY environment variable.

Usage:
    uv run python scripts/run_einfra_sweep.py
"""

from __future__ import annotations

import os
import random
import traceback
from typing import Any

from codenames.agents import AgentType, make_agent
from codenames.core.codenames import Codenames
from codenames.core.game import GameEngine
from codenames.core.team import Team
from codenames.models.result import GameResult

# ──────────────────────────────────────────────────────────────────────────────
# Sweep constants — edit these to change which models / how many games.
# ──────────────────────────────────────────────────────────────────────────────

N_GAMES: int = 20

EINFRA_BASE_URL = "https://llm.ai.e-infra.cz/v1"
EINFRA_API_KEY_ENV = "EINFRA_API_KEY"

# Chat-capable models on the e-Infra endpoint. Comment out lines to skip a
# model. Embedding/reranker models are intentionally omitted (not chat).
EINFRA_CHAT_MODELS: list[str] = [
    "mini",
    "coder",
    "glm-5",
    "agentic",
    "glm-4.7",
    "thinker",
    "kimi-k2.5",
    "qwen3-coder",
    "qwen3-coder-30b",
    "qwen3-coder-next",
    "llama-4-scout-17b-16e-instruct",
    "gemma4",
    "deepseek-v3.2",
    "mistral-small-4",
    "redhatai-scout",
    "deepseek-v3.2-thinking",
    "gpt-oss-120b",
    "glm-5.1",
    "qwen3.5-122b",
    "qwen3.5",
    "kimi-k2.6",
]

# Run bigger models first, so we get results for them even if we run out of budget.
EINFRA_CHAT_MODELS.reverse()
TEMPERATURE: float | None = 0.7
MAX_RETRIES: int = 3

# ──────────────────────────────────────────────────────────────────────────────


def llm_config_for(model: str) -> dict[str, Any]:
    return {
        "provider": "openai",
        "base_url": EINFRA_BASE_URL,
        "api_key_env": EINFRA_API_KEY_ENV,
        "spymaster_model": model,
        "operative_model": model,
        "temperature": TEMPERATURE,
        "max_retries": MAX_RETRIES,
    }


def run_games_for_model(model: str, n_games: int) -> list[GameResult]:
    print(f"  Loading agents for '{model}'…")
    cfg = llm_config_for(model)
    red_agent = make_agent(AgentType.llm, "red", cfg)
    blue_agent = make_agent(AgentType.llm, "blue", cfg)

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
    col_model = max((len(str(s["model"])) for s in summaries), default=5)
    col_model = max(col_model, 5)

    header = (
        f"{'Model':<{col_model}}  {'Games':>5}  {'Red':>5}  {'Blue':>5}"
        f"  {'Mean Rounds':>11}  {'Errors':>6}"
    )
    sep = "-" * len(header)

    print()
    print(sep)
    print(header)
    print(sep)
    for row in summaries:
        if row.get("error"):
            print(f"{row['model']:<{col_model}}  FAILED: {row['error']}")
            continue
        print(
            f"{row['model']:<{col_model}}  {row['games']:>5}  "
            f"{row['red_wins']:>5}  {row['blue_wins']:>5}  "
            f"{row['mean_rounds']:>11.2f}  {row['errors']:>6}"
        )
    print(sep)


def main() -> None:
    if not os.environ.get(EINFRA_API_KEY_ENV):
        raise SystemExit(f"{EINFRA_API_KEY_ENV} is not set. Export it before running this sweep.")

    summaries: list[dict[str, Any]] = []

    for model in EINFRA_CHAT_MODELS:
        print(f"\n=== {model} ({N_GAMES} games, self-play) ===")
        try:
            results = run_games_for_model(model, N_GAMES)
        except Exception as exc:  # noqa: BLE001
            print(f"  Model '{model}' failed: {exc}")
            traceback.print_exc()
            summaries.append({"model": model, "error": str(exc)})
            continue

        red_wins = sum(1 for r in results if r.winner == "red")
        blue_wins = sum(1 for r in results if r.winner == "blue")
        mean_rounds = sum(r.rounds for r in results) / len(results)

        summaries.append(
            {
                "model": model,
                "games": N_GAMES,
                "red_wins": red_wins,
                "blue_wins": blue_wins,
                "mean_rounds": mean_rounds,
                "errors": 0,
            }
        )

    print_table(summaries)


if __name__ == "__main__":
    main()
