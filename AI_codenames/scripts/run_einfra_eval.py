"""Evaluate every chat-capable e-Infra model on Codenames self-play.

For each model, run N games where all four roles (red spymaster, red operative,
blue spymaster, blue operative) use the same model, and report:

  - mean rounds per game
  - correct guesses per clue
  - assassin-pick rate (fraction of games that ended on an assassin guess)
  - invalid-clue rate (fraction of LLM clue responses rejected by the retry loop)
  - crashed games (game aborted mid-play, typically retry-exhausted invalid clue)

Games for a single model run in parallel (ThreadPoolExecutor); models are
iterated sequentially to keep logs and rate-limit pressure manageable.

Requires the EINFRA_API_KEY environment variable.

Usage:
    uv run python scripts/run_einfra_eval.py
"""

from __future__ import annotations

import json
import math
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from codenames.agents import AgentType, make_agent
from codenames.agents.llm_agent import LLMAgent
from codenames.experiment.runner import run_one_game
from codenames.models.exceptions import GameStalledError
from codenames.models.result import GameResult

# ──────────────────────────────────────────────────────────────────────────────
# Sweep constants — edit these to change the scope.
# ──────────────────────────────────────────────────────────────────────────────

N_GAMES: int = 10
# e-Infra caps each API key at 4 parallel requests; in practice 3+ workers
# still trip 429 because of brief request overlaps and other concurrent users
# on the same key. 2 workers is the safe sweet spot. The OpenAI client also
# parses the server-supplied "resets at" timestamp from 429s and waits for
# the window to clear, so transient bursts no longer crash games.
MAX_WORKERS: int = 2

EINFRA_BASE_URL = "https://llm.ai.e-infra.cz/v1"
EINFRA_API_KEY_ENV = "EINFRA_API_KEY"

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
    "mistral-medium-3.5",
    "redhatai-scout",
    "deepseek-v3.2-thinking",
    "gpt-oss-120b",
    "glm-5.1",
    "qwen3.5-122b",
    "qwen3.5",
    "kimi-k2.6",
]

TEMPERATURE: float | None = 0.7
MAX_RETRIES: int = 3

# Hard cap on game length. A normal Codenames self-play finishes in ~10-25
# turns; anything beyond ~60 means both teams are stalling (e.g. operatives
# repeatedly returning STOP) and the game would otherwise run forever.
MAX_TURNS: int = 60

RESULTS_DIR = Path("results")

# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class GameOutcome:
    result: GameResult | None
    clue_attempts: int
    clue_invalid: int
    crashed: bool
    error: str | None


def describe_ending(result: GameResult) -> str:
    """One-line description of *how* the game ended."""
    last_turn = result.turns[-1]
    last_guess = last_turn.guesses[-1] if last_turn.guesses else None
    if last_guess is None:
        return "ended without a guess"
    if last_guess.result == "assassin":
        return f"{last_turn.team.upper()} picked the assassin '{last_guess.word}'"
    if last_guess.result == "correct":
        return f"{result.winner.upper()} cleared the board"
    if last_guess.result == "opponent":
        return (
            f"{last_turn.team.upper()} accidentally finished "
            f"{result.winner.upper()}'s board (guessed '{last_guess.word}')"
        )
    return f"ended on {last_guess.result} guess '{last_guess.word}'"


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


def play_single_game(model: str, game_index: int, n_games: int) -> GameOutcome:
    """Build fresh agents and run one game; counters are per-game by construction."""
    cfg = llm_config_for(model)
    red_agent = make_agent(AgentType.llm, "red", cfg)
    blue_agent = make_agent(AgentType.llm, "blue", cfg)
    assert isinstance(red_agent, LLMAgent)
    assert isinstance(blue_agent, LLMAgent)

    width = len(str(n_games))
    try:
        result = run_one_game(red_agent, blue_agent, seed=None, verbose=False, max_turns=MAX_TURNS)
    except Exception as exc:  # noqa: BLE001
        clue_attempts = red_agent.clue_attempts + blue_agent.clue_attempts
        clue_invalid = red_agent.clue_invalid + blue_agent.clue_invalid
        kind = "STALLED" if isinstance(exc, GameStalledError) else "CRASHED"
        print(
            f"  Game {game_index + 1:>{width}}/{n_games} [{model}]: "
            f"{kind} — {type(exc).__name__}: {exc}"
        )
        return GameOutcome(
            result=None,
            clue_attempts=clue_attempts,
            clue_invalid=clue_invalid,
            crashed=True,
            error=f"{type(exc).__name__}: {exc}",
        )

    rounds_full = (result.rounds + 1) // 2
    suffix = "s" if rounds_full != 1 else ""
    print(
        f"  Game {game_index + 1:>{width}}/{n_games} [{model}]: "
        f"{result.winner.upper()} wins in {rounds_full} round{suffix} "
        f"({result.rounds} turns) — {describe_ending(result)}"
    )
    return GameOutcome(
        result=result,
        clue_attempts=red_agent.clue_attempts + blue_agent.clue_attempts,
        clue_invalid=red_agent.clue_invalid + blue_agent.clue_invalid,
        crashed=False,
        error=None,
    )


def run_games_for_model(model: str, n_games: int, max_workers: int) -> list[GameOutcome]:
    outcomes: list[GameOutcome | None] = [None] * n_games
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(play_single_game, model, i, n_games): i for i in range(n_games)}
        for future in as_completed(futures):
            i = futures[future]
            outcomes[i] = future.result()
    return [o for o in outcomes if o is not None]


def _ended_on_assassin(o: GameOutcome) -> bool:
    return o.result is not None and any(
        g.result == "assassin" for t in o.result.turns for g in t.guesses
    )


def _won_by_clearing_board(o: GameOutcome) -> bool:
    """True only if the winner finished their own board via a 'correct' guess
    (i.e. no assassin pick, no own-goal where the opponent finished your board)."""
    if o.result is None or not o.result.turns:
        return False
    last_turn = o.result.turns[-1]
    if not last_turn.guesses:
        return False
    last_guess = last_turn.guesses[-1]
    return last_guess.result == "correct" and last_turn.team == o.result.winner


def _ended_on_own_goal(o: GameOutcome) -> bool:
    if o.result is None or not o.result.turns:
        return False
    last_turn = o.result.turns[-1]
    last_guess = last_turn.guesses[-1] if last_turn.guesses else None
    return last_guess is not None and last_guess.result == "opponent"


def aggregate(outcomes: list[GameOutcome]) -> dict[str, Any]:
    finished_results: list[GameResult] = [
        o.result for o in outcomes if not o.crashed and o.result is not None
    ]
    clean_results: list[GameResult] = [
        o.result for o in outcomes if _won_by_clearing_board(o) and o.result is not None
    ]
    assassin_ended = sum(1 for o in outcomes if _ended_on_assassin(o))
    own_goal_ended = sum(1 for o in outcomes if _ended_on_own_goal(o))
    stalled = sum(1 for o in outcomes if o.crashed and o.error and "GameStalledError" in o.error)
    n_games = len(outcomes)

    def _mean_turns(group: list[GameResult]) -> float:
        return sum(r.rounds for r in group) / len(group) if group else math.nan

    def _mean_rounds(group: list[GameResult]) -> float:
        # GameResult.rounds counts team-turns; one round = red turn + blue turn.
        return sum((r.rounds + 1) // 2 for r in group) / len(group) if group else math.nan

    if finished_results:
        total_clues = sum(len(r.turns) for r in finished_results)
        correct_guesses = sum(
            1 for r in finished_results for t in r.turns for g in t.guesses if g.result == "correct"
        )
        correct_per_clue = correct_guesses / total_clues if total_clues else math.nan
        assassin_rate = assassin_ended / n_games
    else:
        correct_per_clue = math.nan
        assassin_rate = math.nan

    total_attempts = sum(o.clue_attempts for o in outcomes)
    total_invalid = sum(o.clue_invalid for o in outcomes)
    invalid_rate = total_invalid / total_attempts if total_attempts else math.nan

    red_wins = sum(1 for r in finished_results if r.winner == "red")
    blue_wins = sum(1 for r in finished_results if r.winner == "blue")

    return {
        "games": n_games,
        "finished": len(finished_results),
        "finished_clean": len(clean_results),
        "crashed": sum(1 for o in outcomes if o.crashed),
        "red_wins": red_wins,
        "blue_wins": blue_wins,
        "endings": {
            "board_cleared": len(clean_results),
            "assassin": assassin_ended,
            "own_goal": own_goal_ended,
            "stalled": stalled,
        },
        "mean_rounds": _mean_rounds(finished_results),
        "mean_turns": _mean_turns(finished_results),
        "mean_rounds_clean": _mean_rounds(clean_results),
        "mean_turns_clean": _mean_turns(clean_results),
        "correct_per_clue": correct_per_clue,
        "assassin_rate": assassin_rate,
        "invalid_clue_rate": invalid_rate,
        "clue_attempts_total": total_attempts,
        "clue_invalid_total": total_invalid,
    }


def fmt(x: float) -> str:
    return "  n/a" if isinstance(x, float) and math.isnan(x) else f"{x:.3f}"


def print_table(summaries: list[dict[str, Any]]) -> None:
    col_model = max((len(str(s["model"])) for s in summaries), default=5)
    col_model = max(col_model, 5)

    header = (
        f"{'Model':<{col_model}}  {'Games':>5}  {'Crash':>5}  "
        f"{'MeanRnd':>7}  {'MeanTurn':>8}  "
        f"{'RndClean':>8}  {'TurnClean':>9}  "
        f"{'Corr/Clue':>9}  {'AssRate':>7}  {'InvClue':>7}"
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
            f"{row['model']:<{col_model}}  "
            f"{row['games']:>5}  {row['crashed']:>5}  "
            f"{fmt(row['mean_rounds']):>7}  "
            f"{fmt(row['mean_turns']):>8}  "
            f"{fmt(row['mean_rounds_clean']):>8}  "
            f"{fmt(row['mean_turns_clean']):>9}  "
            f"{fmt(row['correct_per_clue']):>9}  "
            f"{fmt(row['assassin_rate']):>7}  "
            f"{fmt(row['invalid_clue_rate']):>7}"
        )
    print(sep)


def _ending_label(o: GameOutcome) -> str:
    if o.crashed:
        if o.error and "GameStalledError" in o.error:
            return "stalled"
        return "crashed"
    if _won_by_clearing_board(o):
        return "board_cleared"
    if _ended_on_assassin(o):
        return "assassin"
    if _ended_on_own_goal(o):
        return "own_goal"
    return "unknown"


def outcomes_to_json(
    model: str, outcomes: list[GameOutcome], metrics: dict[str, Any]
) -> dict[str, Any]:
    return {
        "model": model,
        "metrics": metrics,
        "games": [
            {
                "winner": o.result.winner if o.result is not None else None,
                "rounds": (o.result.rounds + 1) // 2 if o.result is not None else None,
                "turns": o.result.rounds if o.result is not None else None,
                "ending": _ending_label(o),
                "clue_attempts": o.clue_attempts,
                "clue_invalid": o.clue_invalid,
                "crashed": o.crashed,
                "error": o.error,
            }
            for o in outcomes
        ],
    }


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv  # noqa: PLC0415
    except ImportError:
        return
    load_dotenv()


def main() -> None:
    _load_dotenv_if_available()
    if not os.environ.get(EINFRA_API_KEY_ENV):
        raise SystemExit(
            f"{EINFRA_API_KEY_ENV} is not set. Add it to .env or export it "
            "before running this sweep."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    json_path = RESULTS_DIR / f"einfra_eval_{timestamp}.json"

    config_block = {
        "n_games": N_GAMES,
        "max_workers": MAX_WORKERS,
        "temperature": TEMPERATURE,
        "max_retries": MAX_RETRIES,
        "base_url": EINFRA_BASE_URL,
        "models": list(EINFRA_CHAT_MODELS),
        "timestamp": timestamp,
    }

    summaries: list[dict[str, Any]] = []
    per_model: list[dict[str, Any]] = []

    def persist() -> None:
        json_path.write_text(
            json.dumps(
                {
                    "config": config_block,
                    "summary": summaries,
                    "per_model": per_model,
                },
                indent=2,
            )
        )

    for model in EINFRA_CHAT_MODELS:
        print(f"\n=== {model} ({N_GAMES} games, self-play, {MAX_WORKERS} workers) ===")
        try:
            outcomes = run_games_for_model(model, N_GAMES, MAX_WORKERS)
        except Exception as exc:  # noqa: BLE001
            print(f"  Model '{model}' failed entirely: {exc}")
            traceback.print_exc()
            summaries.append({"model": model, "error": str(exc)})
            per_model.append({"model": model, "error": str(exc), "games": []})
            persist()
            continue

        agg = aggregate(outcomes)
        summaries.append({"model": model, **agg})
        per_model.append(outcomes_to_json(model, outcomes, agg))

        # Persist incrementally so a partial run is never lost.
        persist()

    print_table(summaries)
    print(f"\nFull results written to {json_path}")
    print("  - top-level 'summary' has all metrics per model (use this for the report)")
    print("  - top-level 'per_model[*].games[*]' has full per-game traces")


if __name__ == "__main__":
    main()
