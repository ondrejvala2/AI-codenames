import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from codenames.agents import AgentType


@dataclass
class GameConfig:
    """Game configuration loaded from a TOML file.

    Each team has two roles (spymaster and operative). By default both roles
    use the team-level ``agent`` and configuration, but either role can be
    overridden via a ``[<team>.spymaster]`` or ``[<team>.operative]`` section.
    """

    red_spymaster: AgentType
    red_operative: AgentType
    blue_spymaster: AgentType
    blue_operative: AgentType
    red_spymaster_config: dict[str, Any] = field(default_factory=dict)
    red_operative_config: dict[str, Any] = field(default_factory=dict)
    blue_spymaster_config: dict[str, Any] = field(default_factory=dict)
    blue_operative_config: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None
    verbose: bool = False


def _resolve_role(team_section: dict[str, Any], role: str) -> tuple[AgentType, dict[str, Any]]:
    """Resolve the (agent_type, config) for a given role within a team section.

    The team-level section provides defaults; a nested ``[<team>.<role>]``
    section shallow-overrides those keys.
    """
    role_override = team_section.get(role)
    merged: dict[str, Any] = {k: v for k, v in team_section.items() if not isinstance(v, dict)}
    if isinstance(role_override, dict):
        merged.update(role_override)

    agent_name = merged.get("agent", "dumb")
    return AgentType(agent_name), merged


def load_config(path: Path) -> GameConfig:
    """Load game configuration from a TOML file."""
    with path.open("rb") as f:
        data = tomllib.load(f)

    game = data.get("game", {})
    red = data.get("red", {})
    blue = data.get("blue", {})

    red_sm, red_sm_cfg = _resolve_role(red, "spymaster")
    red_op, red_op_cfg = _resolve_role(red, "operative")
    blue_sm, blue_sm_cfg = _resolve_role(blue, "spymaster")
    blue_op, blue_op_cfg = _resolve_role(blue, "operative")

    return GameConfig(
        red_spymaster=red_sm,
        red_operative=red_op,
        blue_spymaster=blue_sm,
        blue_operative=blue_op,
        red_spymaster_config=red_sm_cfg,
        red_operative_config=red_op_cfg,
        blue_spymaster_config=blue_sm_cfg,
        blue_operative_config=blue_op_cfg,
        seed=game.get("seed"),
        verbose=game.get("verbose", False),
    )
