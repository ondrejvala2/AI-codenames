# CLAUDE.md

See [AGENTS.md](AGENTS.md) for the full project guide: architecture, tech stack, key commands, code conventions, and development workflow.

## Automation Rules

When a new agent type is added (new value in `AgentType` + branch in `make_agent()` in
`codenames/agents/__init__.py`), **automatically** add a corresponding entry to `AGENT_CONFIGS`
in `scripts/run_experiment.py` so the experiment script stays in sync.
