"""Parsers for LLM spymaster/operative responses.

The LLM may decorate its answer with markdown, quotes, punctuation, or
natural-language filler. These helpers extract the useful signal and raise
:class:`LLMParseError` with a human-readable explanation when they fail, so the
retry loop can feed the reason back to the model.
"""

import re

from codenames.constants import STOP_WORD


class LLMParseError(ValueError):
    """Raised when the model's response cannot be parsed."""


_WORD = r"[A-Za-z][A-Za-z\-']*"
_CLUE_PATTERNS = [
    re.compile(rf"\b({_WORD})\s*[,:\-]?\s*\(?\s*(\d+)\s*\)?\s*$"),
    re.compile(rf"^\s*({_WORD})\s+(\d+)\s*$"),
]


def _strip_decorations(text: str) -> str:
    text = text.strip()
    text = re.sub(r"```[a-zA-Z]*\s*|\s*```", "", text).strip()
    text = re.sub(r"[*_`]+", "", text).strip()
    text = re.sub(r"^[\"']+|[\"'.!?]+$", "", text).strip()
    text = re.sub(r"^(Clue|Answer|Guess)\s*[:\-]\s*", "", text, flags=re.IGNORECASE)
    return text


def parse_clue(response: str) -> tuple[str, int]:
    """Parse a ``WORD N`` clue response.

    Returns ``(clue_upper, count)``. Raises :class:`LLMParseError` if the
    response does not contain both a single alphabetic clue word and a
    positive integer.
    """
    cleaned = _strip_decorations(response)
    last_line = cleaned.splitlines()[-1].strip() if cleaned else ""
    last_line = _strip_decorations(last_line)

    for pattern in _CLUE_PATTERNS:
        match = pattern.search(last_line)
        if match:
            word, num = match.group(1), match.group(2)
            count = int(num)
            if count < 1:
                raise LLMParseError(f"Count must be a positive integer, got {count}.")
            return word.upper(), count

    raise LLMParseError(
        "Could not parse a clue from the response. "
        "Expected format: a single word followed by a positive integer, "
        f"e.g. 'ANIMAL 3'. Got: {response!r}"
    )


def parse_guess(response: str) -> str | None:
    """Parse an operative response into a single board word or ``None`` for STOP.

    Returns the uppercase word, or ``None`` if the model chose to stop guessing.
    Raises :class:`LLMParseError` if no single word can be extracted.
    """
    cleaned = _strip_decorations(response)
    last_line = cleaned.splitlines()[-1].strip() if cleaned else ""
    last_line = _strip_decorations(last_line)

    if last_line.upper() == STOP_WORD:
        return None

    matches: list[str] = re.findall(rf"\b({_WORD})\b", last_line)
    if not matches:
        raise LLMParseError(
            "Could not parse a guess from the response. "
            f"Expected a single word or '{STOP_WORD}'. "
            f"Got: {response!r}"
        )
    return matches[-1].upper()
