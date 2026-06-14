"""Terminal rendering helpers for the human agent.

Uses ANSI escapes directly — no external dependency. Spymaster view colours
each board word by its team assignment; operative view hides the assignments.
"""

_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_RED = "\033[31m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_WHITE_ON_RED = "\033[97;41m"

_COLS = 5
_CELL_WIDTH = 14


def _cell(text: str, colour: str = "") -> str:
    padded = text.center(_CELL_WIDTH)
    return f"{colour}{padded}{_RESET}" if colour else padded


def _grid(cells: list[str]) -> str:
    rows = []
    for i in range(0, len(cells), _COLS):
        rows.append("".join(cells[i : i + _COLS]))
    return "\n".join(rows)


def render_spymaster_view(
    board: list[str],
    team: str,
    team_words: set[str],
    opponent_words: set[str],
    assassins: set[str],
) -> str:
    """Render the 5×5 board with colours revealing each word's role.

    Own team words are highlighted in the team colour; opponent words in the
    opposing colour; assassin in bold white-on-red; civilians dim.
    """
    team_colour = _RED if team == "red" else _GREEN
    opp_colour = _GREEN if team == "red" else _RED
    cells: list[str] = []
    for word in board:
        if word in assassins:
            cells.append(_cell(word, _BOLD + _WHITE_ON_RED))
        elif word in team_words:
            cells.append(_cell(word, _BOLD + team_colour))
        elif word in opponent_words:
            cells.append(_cell(word, opp_colour))
        else:
            cells.append(_cell(word, _DIM))

    header = f"{_BOLD}=== SPYMASTER VIEW ({team.upper()}) ==={_RESET}\n"
    return header + _grid(cells)


def render_operative_view(
    board: list[str],
    team: str,
    clue: str,
    count: int,
    guesses_so_far: list[str],
) -> str:
    """Render the 5×5 board without colour hints, plus the current clue."""
    cells = [_cell(word) for word in board]
    guessed = ", ".join(guesses_so_far) if guesses_so_far else "(none yet)"
    header = (
        f"{_BOLD}=== OPERATIVE VIEW ({team.upper()}) ==={_RESET}\n"
        f"Clue: {_BOLD}{clue} {count}{_RESET}\n"
        f"Guessed so far this turn: {_YELLOW}{guessed}{_RESET}\n"
    )
    return header + _grid(cells)
