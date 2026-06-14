# AI Codenames

A Python 3.12 AI agent system for playing the [Codenames](https://en.wikipedia.org/wiki/Codenames_(board_game)) board game. Two teams of agents play against each other: a **spymaster** gives one-word clues linking multiple board words, and an **operative** guesses those words. The first team to reveal all their words wins (guessing the assassin word loses immediately).

Multiple agent strategies are implemented — from a random baseline to Word2Vec embeddings and LLM-based reasoning. You can also play as a human spymaster.

---

## Prerequisites

Developed and tested on **Ubuntu 24.04**.

- **Python 3.12** (strictly required — 3.11 and 3.13 are not supported)
- **[uv](https://docs.astral.sh/uv/getting-started/installation/)** — the package manager used by this project

  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

---

## Setup

**1. Install dependencies:**

```bash
uv sync --extra dev
```

**2. (Optional) Install pre-commit hooks:**

```bash
uv run pre-commit install
```

---

## Running

```bash
uv run python main.py [OPTIONS]
```

| Flag | Default | Description |
| --- | --- | --- |
| `--config` | `configs/game.toml` | Path to TOML config file |
| `--verbose`, `-v` | from config | Override verbose setting |
| `--seed` | from config | Override random seed (pins the board) |
| `--output`, `-o` | — | Write the game result as JSON |

```bash
uv run python main.py --verbose --seed 42                     # default Word2Vec game
uv run python main.py --config configs/llm_vs_llm.toml        # GPT-4o vs GPT-4o
uv run python main.py --config configs/einfra_vs_einfra.toml  # e-Infra models
uv run python main.py --config configs/human_vs_llm.toml      # you play the spymaster
```

The default config uses the `word2vec` agent, which downloads the Word2Vec model (~1.6 GB from Google) on the first run and caches it as `word2vec-google-news-300.kv` for later runs. The LLM configs need an API key in `.env` (see [LLM Agents](#llm-agents)). When playing as the human spymaster, enter a clue word and count when prompted, e.g. `ocean 3`.

---

## Agent Types

Five agent types are available. Configure them per team in `game.toml` via `agent = "<type>"`.

| Agent | Description | Requirements |
| --- | --- | --- |
| `dumb` | Random baseline — picks a random clue word and random guesses | None |
| `word2vec` | Semantic Word2Vec embeddings — scores clue candidates by vector similarity | Model auto-downloads on first run (~1.6 GB) |
| `math` | Combinatorial index — encodes the target words into the clue (no semantics) | None |
| `llm` | LLM reasoning via OpenAI-compatible API (OpenAI or e-Infra) | API key in `.env` |
| `human` | Interactive human spymaster — you type the clue in the terminal | None |

---

## Configuration

Games are configured with TOML files. Pass any config with `--config <path>`.

### Structure

```toml
[game]
# seed = 42   # uncomment for reproducible games
verbose = false

[red]
agent = "word2vec"          # agent type for the red team
model_path = "word2vec-google-news-300"
# ... agent-specific options

[blue]
agent = "dumb"              # blue team uses a different agent
```

Both `[red]` and `[blue]` sections are required. Each configures that team's spymaster and operative independently.

For the full list of configuration options see [docs/config-reference.md](docs/config-reference.md).

The project report (theory, implementation, evaluation results) is at
[docs/report.tex](docs/report.tex); build the PDF with `latexmk -pdf docs/report.tex`.

### Ready-to-use configs

| Config | Scenario | Requirements |
| --- | --- | --- |
| `configs/game.toml` | Word2Vec vs Word2Vec | None (model auto-downloads) |
| `configs/llm_vs_llm.toml` | GPT-4o vs GPT-4o (OpenAI) | `OPENAI_API_KEY` |
| `configs/einfra_vs_einfra.toml` | Qwen3.5 vs Kimi K2.6 (e-Infra) | `EINFRA_API_KEY` |
| `configs/human_vs_llm.toml` | Human spymaster vs GPT-4o | `OPENAI_API_KEY` |

---

## LLM Agents

LLM agents work with any OpenAI-compatible API endpoint. Copy `.env.example` to `.env` and set the keys you need (the file is git-ignored):

```dotenv
OPENAI_API_KEY=sk-...          # configs/llm_vs_llm.toml, human_vs_llm.toml
EINFRA_API_KEY=sk-...          # configs/einfra_vs_einfra.toml
```

To target the [e-Infra](https://llm.ai.e-infra.cz) Czech academic service, set `base_url` and `api_key_env` in the team's TOML section:

```toml
[red]
agent = "llm"
provider = "openai"
base_url = "https://llm.ai.e-infra.cz/v1"
api_key_env = "EINFRA_API_KEY"
spymaster_model = "qwen3.5-122b"
operative_model = "qwen3.5"
```

`configs/einfra_vs_einfra.toml` is a ready example. Available models include `qwen3.5`, `qwen3.5-122b`, `kimi-k2.6`, `deepseek-v3.2`, `glm-5`, and many others.

---

## Scripts & Experiments

### `scripts/run_experiment.py` — baseline comparison

Plays N games per agent type and prints a summary table:

```bash
uv run python scripts/run_experiment.py
```

Edit `N_GAMES` and `AGENT_CONFIGS` at the top of the script to control scope.

Example output:

```
------------------------------------------------------------------------
Agent    Games  Red Wins  Blue Wins  Mean Rounds
------------------------------------------------------------------------
word2vec    20        11          9        7.85
dumb        20         9         11       10.20
------------------------------------------------------------------------
```

### `scripts/run_einfra_sweep.py` — e-Infra model comparison

Runs self-play games across every chat-capable e-Infra model and prints a comparison table.

**Requires**: `EINFRA_API_KEY` in `.env`

```bash
uv run python scripts/run_einfra_sweep.py
```

Edit `EINFRA_CHAT_MODELS` and `N_GAMES` at the top of the script.

### `scripts/run_prompt_eval.py` — prompt strategy evaluation

Evaluates multiple LLM prompt strategies (e.g. different system prompts, response formats) on a single model and compares metrics: assassin rate, correct guesses per clue.

**Requires**: `EINFRA_API_KEY` in `.env`

```bash
uv run python scripts/run_prompt_eval.py
```

---

## Development

### Key commands

```bash
# Run tests
uv run pytest
uv run pytest -sv                            # verbose
uv run pytest tests/test_game.py -sv        # single file

# Type check
uv run mypy codenames/

# Lint & format
uv run ruff check --fix codenames/ tests/
uv run ruff format codenames/ tests/

# Run all pre-commit checks (mypy + pytest + ruff + standard checks)
uv run pre-commit run --all-files
```

### Pre-commit hooks

Hooks run automatically on every commit:

- **pytest** — full test suite runs on every commit
- **mypy** — strict type checking on the `codenames` package
- **ruff** — linting (E, F, I rules) and auto-formatting, line length 100
- **Standard checks** — trailing whitespace, end-of-file newline, valid Python AST, large file guard, merge conflict detection
- **Branch protection** — commits to `main` are blocked; branches must follow `feature/*`, `fix/*`, `hotfix/*`, `release/*`, or `refactor/*`
- **Commit message** — title must be ≤ 50 characters

### Adding a new agent

1. Subclass `Agent` in `codenames/agents/agent.py` and implement `give_clue()` and `make_guess()`
2. Add a value to `AgentType` in `codenames/agents/__init__.py`
3. Add a branch to `make_agent()` in the same file
4. Add an entry to `AGENT_CONFIGS` in `scripts/run_experiment.py`

### AI Tools & Libraries

| Library | Purpose | License |
| --- | --- | --- |
| [gensim](https://radimrehurek.com/gensim/) | Word2Vec embeddings for semantic clue generation and word selection | LGPL-2.1 |
| [NLTK](https://www.nltk.org/) | Porter Stemmer — validates clues don't share a stem with any board word | Apache-2.0 |
| [NumPy](https://numpy.org/) | Vector arithmetic for computing word similarity scores | BSD-3-Clause |
| [openai](https://github.com/openai/openai-python) | OpenAI-compatible API client for LLM agents | Apache-2.0 |
| [Typer](https://typer.tiangolo.com/) | CLI framework | MIT |
