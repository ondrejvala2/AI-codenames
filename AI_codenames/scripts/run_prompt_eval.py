"""Evaluate multiple prompt strategies on a single LLM model (self-play).

For each prompt variant defined in ``VARIANTS``, run ``N_GAMES`` self-play
Codenames games on ``MODEL`` (via the e-Infra OpenAI-compatible endpoint)
where both teams use the same spymaster/operative prompt pair. Then print a
comparison table ranked by assassin rate (lower is better) and
correct-guesses-per-clue (higher is better).

Each variant has a short *idea* — the rationale you can present in the final
report — describing why the prompt is shaped that way and what behaviour we
hope it elicits from the model.

Requires the ``EINFRA_API_KEY`` environment variable.

Usage:
    uv run python scripts/run_prompt_eval.py
"""

from __future__ import annotations

import os
import random
import traceback
from dataclasses import dataclass
from typing import Any

from codenames.agents import AgentType, make_agent
from codenames.agents.llm import prompts as default_prompts
from codenames.core.codenames import Codenames
from codenames.core.game import GameEngine
from codenames.core.team import Team
from codenames.models.result import GameResult

# Eval constants — edit these to change scope.

MODEL: str = "glm-5"
N_GAMES: int = 10

EINFRA_BASE_URL: str = "https://llm.ai.e-infra.cz/v1"
EINFRA_API_KEY_ENV: str = "EINFRA_API_KEY"

TEMPERATURE: float | None = 0.7
MAX_RETRIES: int = 3


# Prompt variants.
#
# Each variant pairs a spymaster prompt with an operative prompt sharing the
# same philosophy, so the comparison is apples-to-apples. The ``idea`` field
# is meant to be quoted directly in the final report.


# assassin_first

ASSASSIN_FIRST_SPYMASTER = (
    "You are the spymaster in Codenames. Your SINGLE most important job is to "
    "AVOID the assassin word at all costs. Losing to an assassin guess is "
    "catastrophic; covering one fewer team word is a minor cost. You should "
    "behave as a RISK-AVERSE clue-giver.\n\n"
    "Hard rules:\n"
    "- PREFER count = 1 or 2. Only use a higher count when the connection to "
    "  every targeted team word is strikingly strong AND the assassin link is "
    "  essentially zero.\n"
    "- Reject any clue that has ANY plausible association with the assassin "
    "  word — direct meaning, common metaphors, idioms, sounds-like, shared "
    "  category, or pop-culture co-occurrence. If in doubt, throw the clue out.\n"
    "- Also avoid clues that strongly point at opponent words. Hitting an "
    "  opponent word is much better than the assassin, but still bad.\n"
    "- Exactly one English word; must not share a stem with, contain, or be "
    "  contained in any board word.\n\n"
    "Respond with ONLY the clue and number on a single line, e.g.:\n"
    "ANIMAL 2"
)

ASSASSIN_FIRST_OPERATIVE = (
    "You are the operative in Codenames. Adopt a STRICTLY RISK-AVERSE policy.\n\n"
    "- Treat the clue's number as a soft upper bound, NOT a quota. It is "
    "  almost always correct to STOP after 1 or 2 confident guesses.\n"
    "- Only guess a board word when the link to the clue is unambiguous AND "
    "  no other board word — especially not a word that could plausibly be the "
    "  assassin or an opponent word — has a comparable link.\n"
    "- When two or more board words feel equally plausible, STOP. Saving safe "
    "  guesses for later turns is more valuable than gambling now.\n\n"
    "Respond with ONLY a single board word in uppercase, or exactly STOP."
)


# category_strategy

CATEGORY_SPYMASTER = (
    "You are the spymaster in Codenames. Use a CATEGORICAL strategy:\n\n"
    "1. First, mentally cluster YOUR team's remaining words into 2-4 semantic "
    "   categories (e.g. 'animals', 'tools', 'water-related', 'things that are "
    "   round'). Pick the largest cluster whose members share a precise, "
    "   non-obvious category.\n"
    "2. Then choose a clue word that is the natural CATEGORY LABEL or a tight "
    "   hypernym for that cluster — not a free-association word, but the name "
    "   of the kind of thing those words ARE.\n"
    "3. Verify that the chosen category does NOT also describe the assassin or "
    "   opponent words. If it does, shrink the cluster (drop one word) or pick "
    "   a different category.\n\n"
    "Why this works: category-based clues give your operative an explicit "
    "filter, so they can rule out unrelated board words quickly.\n\n"
    "Rules: exactly one English word; no stem conflicts with the board.\n\n"
    "Respond with ONLY the clue and number on a single line, e.g.:\n"
    "MAMMAL 3"
)

CATEGORY_OPERATIVE = (
    "You are the operative in Codenames. Decode the spymaster's clue using a "
    "CATEGORICAL strategy:\n\n"
    "1. First, ask yourself: what SEMANTIC CATEGORY does this clue name? "
    "   (e.g. 'sports', 'water bodies', 'things found in a kitchen').\n"
    "2. Then scan the board and identify ALL words that clearly belong to "
    "   that category. These are your candidates.\n"
    "3. Guess the candidate that fits the category most prototypically. "
    "   If multiple words fit equally well, guess the most central member of "
    "   the category first.\n"
    "4. STOP as soon as the remaining candidates feel like a stretch for the "
    "   category — a borderline category member is often a trap.\n\n"
    "Respond with ONLY a single board word in uppercase, or exactly STOP."
)


# confidence_threshold

CONFIDENCE_SPYMASTER = (
    "You are the spymaster in Codenames. Use a CALIBRATED-CONFIDENCE policy.\n\n"
    "For every candidate clue you consider:\n"
    "1. For each of YOUR team's words, estimate the probability (0-100%) that "
    "   a competent operative would guess that word from this clue.\n"
    "2. Only INCLUDE a team word in your count if that probability is >= 80%.\n"
    "3. Estimate the probability the operative guesses the assassin from this "
    "   clue. If that probability is > 5%, REJECT the clue outright.\n"
    "4. Estimate the probability of pointing at any opponent word. If any is "
    "   > 20%, prefer a different clue.\n"
    "5. Among clues that pass these gates, pick the one with the highest "
    "   number of >=80%-confident team words.\n\n"
    "This forces you to ship clues you actually believe in, rather than "
    "wishful ones. The number you announce is the count from step 2.\n\n"
    "Rules: exactly one English word; no stem conflicts with the board.\n\n"
    "Respond with ONLY the clue and number on a single line, e.g.:\n"
    "RIVER 2"
)

CONFIDENCE_OPERATIVE = (
    "You are the operative in Codenames. Use a CALIBRATED-CONFIDENCE policy.\n\n"
    "For each guess decision:\n"
    "1. Score every remaining board word with your subjective probability "
    "   (0-100%) that it is the spymaster's intended target for THIS clue.\n"
    "2. Let p1 be the top score and p2 the runner-up. Only guess if "
    "   p1 >= 70% AND (p1 - p2) >= 20 percentage points. Otherwise STOP.\n"
    "3. After a correct guess, re-score the remaining words for the SAME "
    "   clue and re-apply the threshold. Stop as soon as the gap closes.\n\n"
    "It is much better to bank a sure guess for next turn than to take a "
    "coin-flip guess this turn.\n\n"
    "Respond with ONLY a single board word in uppercase, or exactly STOP."
)


@dataclass
class PromptVariant:
    """A single prompt strategy under evaluation."""

    id: str
    idea: str
    spymaster_prompt: str | None
    operative_prompt: str | None


VARIANTS: list[PromptVariant] = [
    PromptVariant(
        id="baseline",
        idea=(
            "Default project prompts — unmodified SPYMASTER_SYSTEM / OPERATIVE_SYSTEM. "
            "Reference point for every other variant."
        ),
        spymaster_prompt=None,
        operative_prompt=None,
    ),
    PromptVariant(
        id="assassin_first",
        idea=(
            "Risk-averse / assassin-avoidance: make the assassin the dominant concern, "
            "prefer count<=2, STOP early. Hypothesis: lowest assassin rate."
        ),
        spymaster_prompt=ASSASSIN_FIRST_SPYMASTER,
        operative_prompt=ASSASSIN_FIRST_OPERATIVE,
    ),
    PromptVariant(
        id="chain_of_thought",
        idea=(
            "Explicit reasoning: enumerate candidates, check the assassin in writing, "
            "then commit. Hypothesis: fewer impulsive mistakes, higher correct/clue."
        ),
        spymaster_prompt=default_prompts.SPYMASTER_SYSTEM_REASONING,
        operative_prompt=default_prompts.OPERATIVE_SYSTEM_REASONING,
    ),
    PromptVariant(
        id="category_strategy",
        idea=(
            "Categorical thinking: cluster team words into semantic categories, then "
            "pick a clue that names the category. Hypothesis: cleaner clues, higher correct/clue."
        ),
        spymaster_prompt=CATEGORY_SPYMASTER,
        operative_prompt=CATEGORY_OPERATIVE,
    ),
    PromptVariant(
        id="confidence_threshold",
        idea=(
            "Calibrated confidence: numeric thresholds (>=80% to include a word, "
            ">=70% with >=20pp gap to guess). Hypothesis: best correct/clue, more STOPs."
        ),
        spymaster_prompt=CONFIDENCE_SPYMASTER,
        operative_prompt=CONFIDENCE_OPERATIVE,
    ),
]


# Game runner.


def llm_config_for(variant: PromptVariant) -> dict[str, Any]:
    """Build the LLM agent config dict for a given prompt variant."""
    cfg: dict[str, Any] = {
        "provider": "openai",
        "base_url": EINFRA_BASE_URL,
        "api_key_env": EINFRA_API_KEY_ENV,
        "spymaster_model": MODEL,
        "operative_model": MODEL,
        "temperature": TEMPERATURE,
        "max_retries": MAX_RETRIES,
    }
    if variant.spymaster_prompt is not None:
        cfg["spymaster_prompt"] = variant.spymaster_prompt
    if variant.operative_prompt is not None:
        cfg["operative_prompt"] = variant.operative_prompt
    return cfg


def run_games_for_variant(variant: PromptVariant, n_games: int) -> list[GameResult]:
    """Run ``n_games`` self-play games using the given prompt variant."""
    print(f"  Loading agents for variant '{variant.id}'…")
    cfg = llm_config_for(variant)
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
        ended_by_assassin = any(g.result == "assassin" for t in result.turns for g in t.guesses)
        tag = " (ASSASSIN)" if ended_by_assassin else ""
        print(
            f"  Game {i + 1:>{len(str(n_games))}}/{n_games}: "
            f"{result.winner.upper()} wins in {result.rounds} round{suffix}{tag}"
        )

    return results


# Metrics.


def compute_metrics(results: list[GameResult]) -> dict[str, Any]:
    """Aggregate per-game results into the metrics we report."""
    games = len(results)
    assassin_games = sum(
        1 for r in results if any(g.result == "assassin" for t in r.turns for g in t.guesses)
    )
    clues_given = sum(len(r.turns) for r in results)
    correct_guesses = sum(
        1 for r in results for t in r.turns for g in t.guesses if g.result == "correct"
    )
    red_wins = sum(1 for r in results if r.winner == "red")
    blue_wins = sum(1 for r in results if r.winner == "blue")
    mean_rounds = sum(r.rounds for r in results) / games if games else 0.0

    assassin_rate = assassin_games / games if games else 0.0
    correct_per_clue = correct_guesses / clues_given if clues_given else 0.0

    return {
        "games": games,
        "assassin_games": assassin_games,
        "assassin_rate": assassin_rate,
        "clues_given": clues_given,
        "correct_guesses": correct_guesses,
        "correct_per_clue": correct_per_clue,
        "mean_rounds": mean_rounds,
        "red_wins": red_wins,
        "blue_wins": blue_wins,
    }


# Reporting.


def print_table(summaries: list[dict[str, Any]]) -> None:
    """Print a comparison table, ranked by assassin rate then correct/clue."""
    col_id = max((len(str(s["variant"])) for s in summaries), default=8)
    col_id = max(col_id, 8)

    header = (
        f"{'Variant':<{col_id}}  {'Games':>5}  {'Assassin':>9}  "
        f"{'Correct/Clue':>13}  {'Mean Rds':>9}  {'Red':>4}  {'Blue':>4}  {'Err':>4}"
    )
    sep = "-" * len(header)

    print()
    print(sep)
    print(header)
    print(sep)
    for row in summaries:
        if row.get("error"):
            print(f"{row['variant']:<{col_id}}  FAILED: {row['error']}")
            continue
        m = row["metrics"]
        assassin_str = f"{m['assassin_games']}/{m['games']} ({100 * m['assassin_rate']:.0f}%)"
        correct_str = f"{m['correct_per_clue']:.2f}"
        print(
            f"{row['variant']:<{col_id}}  {m['games']:>5}  {assassin_str:>9}  "
            f"{correct_str:>13}  {m['mean_rounds']:>9.2f}  "
            f"{m['red_wins']:>4}  {m['blue_wins']:>4}  {row['errors']:>4}"
        )
    print(sep)


def print_report_blocks(summaries: list[dict[str, Any]], variants: list[PromptVariant]) -> None:
    """Print one copy-paste-ready block per variant for the final report."""
    idea_by_id = {v.id: v.idea for v in variants}
    print("\nReport-ready summary:\n")
    for row in summaries:
        vid = row["variant"]
        if row.get("error"):
            print(f"[{vid}] {idea_by_id.get(vid, '')}")
            print(f"  FAILED: {row['error']}\n")
            continue
        m = row["metrics"]
        print(f"[{vid}] {idea_by_id.get(vid, '')}")
        print(
            f"  Assassin rate:  {m['assassin_games']} / {m['games']}  "
            f"({100 * m['assassin_rate']:.1f}%)"
        )
        print(
            f"  Correct / clue: {m['correct_per_clue']:.3f}  "
            f"({m['correct_guesses']} correct out of {m['clues_given']} clues)"
        )
        print(
            f"  Mean rounds:    {m['mean_rounds']:.2f}   "
            f"Red/Blue wins: {m['red_wins']}/{m['blue_wins']}\n"
        )


def _rank_key(row: dict[str, Any]) -> tuple[int, float, float]:
    """Sort: errors last; then by lowest assassin rate; then highest correct/clue."""
    if row.get("error"):
        return (1, 0.0, 0.0)
    m = row["metrics"]
    return (0, m["assassin_rate"], -m["correct_per_clue"])


# Main.


def main() -> None:
    """Run all prompt variants and print summary tables."""
    if not os.environ.get(EINFRA_API_KEY_ENV):
        raise SystemExit(
            f"{EINFRA_API_KEY_ENV} is not set. Export it before running this evaluation."
        )

    print(f"Model under test: {MODEL}")
    print(f"Games per variant: {N_GAMES}")
    print(f"Variants: {', '.join(v.id for v in VARIANTS)}")

    summaries: list[dict[str, Any]] = []

    for variant in VARIANTS:
        print(f"\n=== {variant.id} ({N_GAMES} games, self-play on {MODEL}) ===")
        try:
            results = run_games_for_variant(variant, N_GAMES)
        except Exception as exc:  # noqa: BLE001
            print(f"  Variant '{variant.id}' failed: {exc}")
            traceback.print_exc()
            summaries.append({"variant": variant.id, "error": str(exc)})
            continue

        metrics = compute_metrics(results)
        summaries.append(
            {
                "variant": variant.id,
                "metrics": metrics,
                "errors": 0,
            }
        )

    summaries.sort(key=_rank_key)
    print_table(summaries)
    print_report_blocks(summaries, VARIANTS)


if __name__ == "__main__":
    main()
