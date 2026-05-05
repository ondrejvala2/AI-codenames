# CLAUDE.md

See [AGENTS.md](AGENTS.md) for the full project guide: architecture, tech stack, key commands, code conventions, and development workflow.

## Automation Rules

When a new agent type is added (new value in `AgentType` + branch in `make_agent()` in
`codenames/agents/__init__.py`), **automatically** add a corresponding entry to `AGENT_CONFIGS`
in `scripts/run_experiment.py` so the experiment script stays in sync.

## e-Infra LLM endpoint

The `llm` agent supports OpenAI-compatible endpoints via two optional config
keys: `base_url` and `api_key_env`. To target the e-Infra service:

1. `export EINFRA_API_KEY=...` (or add it to `.env`).
2. In your TOML team section, set:
   - `provider = "openai"`
   - `base_url = "https://llm.ai.e-infra.cz/v1"`
   - `api_key_env = "EINFRA_API_KEY"`
   - `spymaster_model` / `operative_model` to one of the chat models below.

A ready example lives at [configs/einfra_vs_einfra.toml](configs/einfra_vs_einfra.toml).

### Chat-capable e-Infra models (usable as agents)

- General chat: `mini`, `gemma4`, `mistral-medium-3.5`, `gpt-oss-120b`,
  `llama-4-scout-17b-16e-instruct`, `redhatai-scout`, `agentic`
- Qwen family: `qwen3.5`, `qwen3.5-122b`, `qwen3-coder`, `qwen3-coder-30b`,
  `qwen3-coder-next`, `coder`
- GLM family: `glm-4.7`, `glm-5`, `glm-5.1`
- DeepSeek: `deepseek-v3.2`, `deepseek-v3.2-thinking`
- Kimi: `kimi-k2.5`, `kimi-k2.6`
- Reasoning-tagged: `thinker`, `deepseek-v3.2-thinking`

NOT usable as agents (embedding / reranker, no chat completion):
`qwen3-reranker-4b`, `qwen3-embedding-4b`, `mxbai-embed-large:latest`,
`multilingual-e5-large-instruct`, `nomic-embed-text-v2-moe`,
`nomic-embed-text-v1.5`.

To list the live catalog:

```bash
curl -H "Authorization: Bearer $EINFRA_API_KEY" \
  https://llm.ai.e-infra.cz/v1/models | jq .data[].id
```

### Running a model comparison

- Single match: `python main.py play --config configs/einfra_vs_einfra.toml`
  (edit `spymaster_model` / `operative_model` per team).
- Full sweep across every chat-capable model (self-play, N games each):
  `uv run python scripts/run_einfra_sweep.py`.
  Edit `EINFRA_CHAT_MODELS` and `N_GAMES` at the top of that script to control
  scope. The script prints a comparison table of red/blue wins and mean rounds
  per model, and skips any model that errors out without aborting the sweep.
