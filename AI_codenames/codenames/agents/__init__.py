from enum import Enum
from typing import Any

from codenames.agents.agent import Agent
from codenames.agents.dumb_agent import DumbAgent


class AgentType(str, Enum):
    dumb = "dumb"
    word2vec = "word2vec"
    math = "math"


def make_agent(
    agent_type: AgentType,
    team: str,
    agent_config: dict[str, Any] | None = None,
) -> Agent:
    """Instantiate an agent by type.

    Args:
        agent_type: Which agent implementation to use.
        team: Team name ("red" or "blue").
        agent_config: Raw TOML section dict for agent-specific settings.
                      Required when agent_type is word2vec.
    """
    match agent_type:
        case AgentType.dumb:
            return DumbAgent(team)
        case AgentType.word2vec:
            from codenames.agents.word2vec_agent import make_word2vec_agent  # noqa: PLC0415

            return make_word2vec_agent(team, agent_config or {})
        case AgentType.math:
            from codenames.agents.math_agent import make_math_agent  # noqa: PLC0415

            return make_math_agent(team, agent_config or {})
