# AI Codenames

An AI agent for playing the [Codenames](https://en.wikipedia.org/wiki/Codenames_(board_game)) board game. The agent can act as both a spymaster (giving clues) and a guesser (identifying words from clues).

---

## Setup

**1. Install dependencies (uv manages the venv automatically):**

```bash
uv sync --extra dev
```

**2. Install pre-commit hooks:**

```bash
uv run pre-commit install
```

---

## Running

```bash
uv run python main.py [OPTIONS]
```

**Options:**

| Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `--config` | path | `configs/game.toml` | Path to TOML config file |
| `--verbose`, `-v` | flag | from config | Override verbose setting from config |
| `--seed` | integer | from config | Override random seed from config |
| `--output`, `-o` | path | — | Write game result as JSON to this file |

**Examples:**

```bash
uv run python main.py --help
uv run python main.py                                                    # default config (configs/game.toml)
uv run python main.py --config configs/game.toml --verbose --seed 42
uv run python main.py --verbose --output result.json         # write JSON game record
```

---

## Scripts

### `scripts/run_experiment.py`

Runs a batch experiment: plays **N_GAMES** games for each configured agent type
(both teams use the same agent) and prints a summary table with win counts and mean rounds.

Edit the constants at the top of the script to change the number of games or agent parameters.

```bash
uv run python scripts/run_experiment.py
```

Example output:

```text
=== WORD2VEC agent (20 games) ===
  Loading 'word2vec' agents…
  Game  1/20: RED wins in 8 rounds
  ...

------------------------------------------------------------------------
Agent    Games  Red Wins  Blue Wins  Mean Rounds
------------------------------------------------------------------------
word2vec    20        11          9        7.85
------------------------------------------------------------------------
```

---

## AI Tools & Libraries

The agents use the following NLP libraries:

| Library | Purpose | License |
| --- | --- | --- |
| [gensim](https://radimrehurek.com/gensim/) | Word embeddings (Word2Vec/GloVe) for semantic clue generation and word selection | LGPL-2.1 |
| [NLTK](https://www.nltk.org/) | Porter Stemmer — validates that clues do not share a stem with any board word | Apache-2.0 |
| [NumPy](https://numpy.org/) | Vector arithmetic for computing word similarity scores | BSD-3-Clause |

### Agent types

Agent types are defined in `codenames/agents/__init__.py` (`AgentType` enum) and instantiated via `make_agent()`. The active agents for each team are configured in `configs/game.toml`.

Currently implemented:

- **`dumb`** (`DumbAgent`) — random agent; picks a random clue and random guesses with no NLP. Useful as a baseline.

To add a new agent: subclass `Agent` (`codenames/agents/agent.py`), implement `give_clue()` and `make_guess()`, register the new value in `AgentType`, and add a branch to `make_agent()`.

---

## Pre-commit

Hooks run automatically on every commit. To run them manually across all files:

```bash
uv run pre-commit run --all-files
```

Active hooks:

- **pytest** — full test suite runs on every commit
- **mypy** — strict type checking on the `codenames` package
- **ruff** — linting (E, F, I rules) and auto-formatting, line length 100
- **Standard checks** — trailing whitespace, end-of-file newline, valid Python AST, large file guard, merge conflict detection
- **Branch protection** — commits to `main` are blocked; branches must follow `feature/*`, `fix/*`, `hotfix/*`, `release/*`, or `refactor/*`
- **Commit message** — title must be ≤ 50 characters
