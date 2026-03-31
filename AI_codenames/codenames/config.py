import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from codenames.agents import AgentType


@dataclass
class GameConfig:
    """Game configuration loaded from a TOML file."""

    red_agent: AgentType
    blue_agent: AgentType
    seed: int | None = None
    verbose: bool = False
    red_agent_config: dict[str, Any] = field(default_factory=dict)
    blue_agent_config: dict[str, Any] = field(default_factory=dict)


def load_config(path: Path) -> GameConfig:
    """Load game configuration from a TOML file."""
    with path.open("rb") as f:
        data = tomllib.load(f)

    game = data.get("game", {})
    red = data.get("red", {})
    blue = data.get("blue", {})

    return GameConfig(
        red_agent=AgentType(red.get("agent", "dumb")),
        blue_agent=AgentType(blue.get("agent", "dumb")),
        seed=game.get("seed"),
        verbose=game.get("verbose", False),
        red_agent_config=dict(red),
        blue_agent_config=dict(blue),
    )
