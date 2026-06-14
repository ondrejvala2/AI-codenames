from dataclasses import dataclass, field
from pathlib import Path

_DEFAULT_WORD_LIST = Path(__file__).parent.parent.parent / "data" / "words.txt"


@dataclass
class MathConfig:
    """Configuration for the combinatorial index Codenames agent."""

    candidate_word_list: Path = field(default=_DEFAULT_WORD_LIST)
    max_clue_words: int | None = None
    fallback_to_dumb: bool = True
    greedy_k_descent: bool = False
