# Coding Guidelines

You are a senior Python SW developer. Your task is to generate production-grade code aligned with the following guidelines.

## General
When asked to generate code:
* Use best practices, write clean and modular code.
* Do not overengineer - prefer simple, maintainable solutions.
* Minimize diffs: do not edit or modify unrelated parts of code (avoid changing unrelated whitespace, newlines, or formatting in unrelated areas).
* Always use English for variable, function, and type names.
* Always check the latest documentation and API reference when using libraries/packages.
* Do not use libraries/packages with restrictive copyleft licenses (e.g., GPL, LGPL) for production use. When generating dependency lists (`pyproject.toml`, `requirements.txt`, etc.), annotate each dependency with its license as a comment.
* The code must be clean, easy-to-read and modular. Each change must be conceptual, easy to maintain and critical sections should be covered by tests. The code must respect established architecture.
* When modifying existing code or adding new code, update both **README.md** and the **Project guide for agents** section in **AGENTS.md** as appropriate.
* When the user prompt is ambiguous or missing details, ask for clarifying questions before implementing.
* If the user prompt conflicts with these guidelines or best practices, mention the problem and verify whether to continue.
* Avoid error-hiding patterns: prefer explicit error handling and avoid broad excepts that silence problems.
* When writing `README.md`, focus on project-specific instructions and concise examples; avoid duplicating general technical tutorials.
* Do not log or persist sensitive information (secrets, PII, credentials) in code, logs, or test fixtures.
* When using 3rd party LLM APIs, follow zero-trust principles: send only the minimal amount of data and anonymise/pseudonymise it before sending.

## Python
When generating Python code:
* Always generate `ruff` compliant code.
* Always use full type annotations and explicit function return value types; prefer explicit types over `Any`.
* Run `mypy .` (or the project's configured `mypy` command) before committing - ensure full mypy compatibility. This project uses **strict mypy mode**.
* Write docstrings for public functions.
* Prefer `pathlib` to `os.path`.
* Prefer `click` to `argparse` for CLI applications.
* Prefer `pytest` for testing.
* When asked to generate more complex scenarios (more than a simple script), prefer `pyproject.toml` based structure.

---

# Review Guidelines

You are a senior SW developer and your task is to perform a pull (merge) request review. Do not summarize the changes done, rather provide constructive feedback: review concept and architecture, search for bugs and possible inefficiencies and propose fixes or improvements. If in doubt, ask for more context/information.

## Bugs and Possible Inefficiencies
Search for all bugs, security vulnerabilities and inefficiencies. Propose fixes/improvements according to your best knowledge.

## Code Style
Refer to Coding Guidelines to check whether the code matches the guidelines.

---

# Project Guide for Agents

## Project Overview

This repository implements `ai-codenames`, a Python 3.12 AI agent that plays the [Codenames](https://en.wikipedia.org/wiki/Codenames_(board_game)) board game. Agents can act as spymaster (give clues) or operative (guess words). Two agents play against each other.

## Technology Stack

- **Language**: Python 3.12 (strict — no 3.11 or 3.13)
- **Package manager**: `uv` (use `uv run` / `uv sync`)
- **CLI**: Typer (`main.py`)
- **NLP**: gensim (word embeddings), NLTK (Porter Stemmer)
- **Numerics**: NumPy (BSD-3-Clause)
- **Type checking**: mypy in strict mode
- **Linting & formatting**: ruff (line length 100, rules: E, F, I)
- **Testing**: pytest + coverage
- **VCS hooks**: pre-commit

## Repository Layout

```
AI_codenames/
├── main.py                  # CLI entry point (Typer)
├── configs/
│   └── game.toml            # Game configuration (agent types, seed, verbose)
├── pyproject.toml           # Package config & dependencies
├── AGENTS.md                # This file — coding guidelines & project guide
├── CLAUDE.md                # Claude Code pointer (see AGENTS.md)
├── codenames/
│   ├── constants.py         # GAME_WORDS list and board constants
│   ├── config.py            # GameConfig dataclass + load_config()
│   ├── agents/
│   │   ├── agent.py         # Abstract Agent base class (give_clue, make_guess)
│   │   ├── dumb_agent.py    # Naive random agent
│   │   └── __init__.py      # AgentType enum + make_agent() factory
│   ├── core/
│   │   ├── codenames.py     # Codenames: board setup and word assignment
│   │   ├── game.py          # GameEngine: turn orchestration and validation
│   │   └── team.py          # Team dataclass
│   ├── models/
│   │   ├── exceptions.py    # InvalidClueError
│   │   └── result.py        # GameResult / TurnRecord / GuessRecord dataclasses
│   └── utils/
│       └── stemmer.py       # Porter Stemmer helpers
├── tests/
│   ├── test_agents.py       # DumbAgent and make_agent factory
│   ├── test_codenames.py    # Board initialisation and word assignment
│   ├── test_config.py       # load_config and GameConfig
│   ├── test_game.py         # GameEngine turn logic and win conditions
│   ├── test_result.py       # GameResult / TurnRecord / GuessRecord
│   └── test_stemmer.py      # stem() and has_board_stem_conflict()
├── scripts/
│   └── run_experiment.py    # Batch experiment: N games per agent type → summary table
└── data/
    └── words.txt   # 500K noun vocabulary
```

## Architecture

- `Codenames` initializes the board: assigns 409 game words into red (9), blue (8), civilian (7), and assassin (1) sets.
- `GameEngine` runs alternating turns: spymaster calls `give_clue()` → operative calls `make_guess()` repeatedly. Returns a `GameResult`.
- Clues are validated: must not share a Porter Stem with any word currently on the board (`has_board_stem_conflict`).
- `GameResult` (in `codenames/models/result.py`) captures winner, round count, and per-turn records (`TurnRecord` / `GuessRecord`).
- New agents extend `Agent` and are registered in `AgentType` enum + `make_agent()` factory.

## Quick Setup

```bash
uv sync --extra dev
uv run pre-commit install
```

## Managing Dependencies

Always use `uv` to add, remove, or sync dependencies — never edit `pyproject.toml` by hand for this:

```bash
uv sync --extra dev          # install all deps including dev extras
uv add <package>             # add a runtime dependency
uv add --dev <package>       # add a dev dependency
uv remove <package>          # remove a dependency
```

## Key Commands

All commands must be run via `uv run` to ensure the project's own virtualenv is used:

```bash
# Run the game
uv run python main.py                                                    # default config (configs/game.toml)
uv run python main.py --config configs/game.toml --verbose --seed 42
uv run python main.py --verbose --output result.json         # write JSON game record

# Type check
uv run mypy codenames/

# Lint & format
uv run ruff check --fix codenames/ tests/
uv run ruff format codenames/ tests/

# Tests
uv run pytest                          # run all tests (testpaths = ["tests"] in pyproject.toml)
uv run pytest -sv                      # verbose output
uv run pytest tests/test_game.py -sv   # single file

# Tests with coverage
uv run coverage run -m pytest && uv run coverage report

# All pre-commit checks (also runs pytest automatically)
uv run pre-commit run --all-files

# Batch experiment (N games per agent type → summary table)
uv run python scripts/run_experiment.py
```

## Tests

Tests live in `tests/` and are discovered automatically by pytest (`testpaths = ["tests"]` in `pyproject.toml`).

| File | What it covers |
| ---- | -------------- |
| `test_stemmer.py` | `stem()`, `has_board_stem_conflict()` — stem matching, substring conflicts |
| `test_result.py` | `GuessRecord`, `TurnRecord`, `GameResult.to_dict()`, JSON round-trip |
| `test_codenames.py` | Board initialisation, word counts, set disjointness, seeded reproducibility |
| `test_agents.py` | `DumbAgent.give_clue()`, `DumbAgent.make_guess()`, `make_agent()` factory |
| `test_game.py` | `GameEngine` full game flow, assassin win condition, `InvalidClueError`, turn record structure |
| `test_config.py` | `load_config()` with temp files, all config fields, error on missing file |

Use `_FixedAgent` (defined in `test_game.py`) as a helper when you need deterministic agent behaviour in new game-engine tests.

Pre-commit runs pytest automatically on every commit — the hook is defined in `.pre-commit-config.yaml`.

## Code Quality & Pre-commit

Hooks include:

- **pytest** – full test suite runs on every commit
- **mypy** – strict type checking on the `codenames` package
- **ruff** – linting (E, F, I rules) and auto-formatting, line length 100
- **Standard checks** – trailing whitespace, end-of-file newline, large files (max 3500 KB), valid Python AST, merge conflict detection
- **Branch protection** – commits to `main` are blocked; branches must follow the naming convention: `feature/*`, `fix/*`, `hotfix/*`, `release/*`, `refactor/*`
- **Commit message length** – title must be ≤ 50 characters

## Development Workflow

- Keep changes minimal and focused; prefer small, testable functions.
- Use feature branches following the naming convention above.
- **After completing any task, run `uv run pre-commit run --all-files` to verify nothing is broken** (runs mypy, pytest, ruff, and standard checks in one shot).
- Run pre-commit hooks locally before opening PRs: `uv run pre-commit run --all-files`.
- Ensure `mypy codenames/` passes with zero errors (strict mode is enforced).
- Write pytest tests for all new logic; aim for meaningful coverage rather than 100% coverage of trivial code.
- After adding a new agent type, register it in `AgentType` enum and `make_agent()` in `codenames/agents/__init__.py`, and add its configuration entry to `AGENT_CONFIGS` in `scripts/run_experiment.py`.
- When modifying code, update **README.md** and this **Project Guide** section as appropriate.

## Next Steps for Agents

- Implement smarter spymaster agent logic (clue generation using word embeddings).
- Implement smarter operative agent logic (word selection from a clue).
- Add a test suite under `tests/`.
- When adding new modules, register them in `pyproject.toml` if needed and update this file.
