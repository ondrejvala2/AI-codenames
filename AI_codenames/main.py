import json
import random
from pathlib import Path
from typing import Optional

import typer

from codenames.agents import make_agent
from codenames.config import GameConfig, load_config
from codenames.core.codenames import Codenames
from codenames.core.game import GameEngine
from codenames.core.team import Team

app = typer.Typer()


@app.command()
def play(
    config: Path = typer.Option(Path("configs/game.toml"), help="Path to TOML config file."),
    verbose: Optional[bool] = typer.Option(
        None, "--verbose", "-v", help="Override verbose setting from config."
    ),
    seed: Optional[int] = typer.Option(None, help="Override random seed from config."),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Write game result as JSON to this file."
    ),
) -> None:
    """Start an AI Codenames game."""

    cfg: GameConfig = load_config(config)

    effective_seed = seed if seed is not None else cfg.seed
    effective_verbose = verbose if verbose is not None else cfg.verbose

    if effective_seed is None:
        effective_seed = random.randint(0, 2**32 - 1)

    print(f"Random seed: {effective_seed}")
    random.seed(effective_seed)

    codenames = Codenames()

    red_agent = make_agent(cfg.red_agent, "red", cfg.red_agent_config)
    blue_agent = make_agent(cfg.blue_agent, "blue", cfg.blue_agent_config)

    teams: tuple[Team, Team] = (
        Team("red", set(codenames.agents_words[0]), red_agent, red_agent),
        Team("blue", set(codenames.agents_words[1]), blue_agent, blue_agent),
    )

    if effective_verbose:
        print(f"Red words ({len(teams[0].words)}): {teams[0].words}")
        print(f"Blue words ({len(teams[1].words)}): {teams[1].words}")
        print(f"Civilians: {codenames.civilians}")
        print(f"Assassins: {codenames.assassins}\n")

    engine = GameEngine(codenames, teams, verbose=effective_verbose)
    result = engine.run()
    suffix = "s" if result.rounds != 1 else ""
    print(f"\nGame over! Winner: {result.winner.upper()} in {result.rounds} round{suffix}.")

    if output is not None:
        result_dict = result.to_dict()
        result_dict["seed"] = effective_seed
        output.write_text(json.dumps(result_dict, indent=2))


if __name__ == "__main__":
    app()
