from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

CenterMethod = Literal["mean", "weighted_mean"]
SimilarityMetric = Literal["cosine", "euclidean"]

_DEFAULT_WORD_LIST = Path("data/words.txt")
_VALID_CENTER_METHODS = ("mean", "weighted_mean")
_VALID_SIMILARITY_METRICS = ("cosine", "euclidean")


@dataclass
class Word2VecConfig:
    """Configuration for the Word2Vec-based Codenames agent."""

    model_path: str
    candidate_word_list: Path = _DEFAULT_WORD_LIST
    center_method: CenterMethod = "mean"
    similarity_metric: SimilarityMetric = "cosine"
    use_faiss: bool = False
    top_k_candidates: int = 100
    max_clue_words: int | None = None
    max_clue_count: int | None = None
    use_lookahead: bool = True
    lookahead_weight: float = 0.7
    n_opponent_guesses: int = 2


def word2vec_config_from_dict(data: dict[str, Any]) -> Word2VecConfig:
    """Parse a Word2VecConfig from a raw TOML section dict.

    Raises:
        KeyError: if required 'model_path' key is absent.
        ValueError: if 'center_method' or 'similarity_metric' has an invalid value.
    """
    model_path = str(data["model_path"])

    raw_word_list = data.get("candidate_word_list", str(_DEFAULT_WORD_LIST))
    candidate_word_list = Path(str(raw_word_list))

    center_method_raw = str(data.get("center_method", "mean"))
    if center_method_raw not in _VALID_CENTER_METHODS:
        raise ValueError(
            f"Invalid center_method {center_method_raw!r}. Expected one of {_VALID_CENTER_METHODS}."
        )
    center_method: CenterMethod = center_method_raw  # type: ignore[assignment]

    similarity_metric_raw = str(data.get("similarity_metric", "cosine"))
    if similarity_metric_raw not in _VALID_SIMILARITY_METRICS:
        raise ValueError(
            f"Invalid similarity_metric {similarity_metric_raw!r}. "
            f"Expected one of {_VALID_SIMILARITY_METRICS}."
        )
    similarity_metric: SimilarityMetric = similarity_metric_raw  # type: ignore[assignment]

    raw_max_clue_words = data.get("max_clue_words")
    max_clue_words = int(raw_max_clue_words) if raw_max_clue_words is not None else None

    return Word2VecConfig(
        model_path=model_path,
        candidate_word_list=candidate_word_list,
        center_method=center_method,
        similarity_metric=similarity_metric,
        use_faiss=bool(data.get("use_faiss", False)),
        top_k_candidates=int(data.get("top_k_candidates", 100)),
        max_clue_words=max_clue_words,
        max_clue_count=int(data["max_clue_count"])
        if data.get("max_clue_count") is not None
        else None,
        use_lookahead=bool(data.get("use_lookahead", True)),
        lookahead_weight=float(data.get("lookahead_weight", 0.7)),
        n_opponent_guesses=int(data.get("n_opponent_guesses", 2)),
    )
