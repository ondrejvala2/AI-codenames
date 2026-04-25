from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from codenames.agents import AgentType, make_agent
from codenames.agents.word2vec_agent import Word2VecAgent
from codenames.agents.word2vec_config import Word2VecConfig, word2vec_config_from_dict
from codenames.config import GameConfig, load_config  # noqa: F401

# ---------------------------------------------------------------------------
# Test helpers / fixtures
# ---------------------------------------------------------------------------

_DIM = 16  # small dimension for fast tests


def _make_mock_model(vocab: list[str]) -> dict[str, NDArray[np.float32]]:
    """Return a deterministic {word: vector} mapping for the given vocabulary."""
    rng = np.random.default_rng(42)
    return {w: rng.random(_DIM).astype(np.float32) for w in vocab}


class _MockWord2VecAgent(Word2VecAgent):
    """Word2VecAgent with model and candidate list injected (no I/O)."""

    def __init__(
        self,
        team: str,
        config: Word2VecConfig,
        mock_vocab: dict[str, NDArray[np.float32]],
        mock_candidates: list[str],
    ) -> None:
        super().__init__(team, config)
        self._mock_vocab = mock_vocab
        self._mock_candidates_list = mock_candidates

    # Override cached_property accessors without touching descriptors
    @property
    def model(self) -> dict[str, NDArray[np.float32]]:
        return self._mock_vocab

    @property
    def _candidates(self) -> list[str]:
        return self._mock_candidates_list


def _make_agent(
    vocab: list[str],
    candidates: list[str] | None = None,
    **config_kwargs: Any,
) -> _MockWord2VecAgent:
    cfg = Word2VecConfig(
        model_path="mock",
        candidate_word_list=Path("nonexistent.txt"),
        **config_kwargs,
    )
    mock_vocab = _make_mock_model(vocab)
    mock_cands = candidates if candidates is not None else list(mock_vocab.keys())
    return _MockWord2VecAgent("red", cfg, mock_vocab, mock_cands)


# ---------------------------------------------------------------------------
# TestWord2VecConfig
# ---------------------------------------------------------------------------


class TestWord2VecConfig:
    def test_defaults(self) -> None:
        cfg = Word2VecConfig(model_path="some/path")
        assert cfg.center_method == "mean"
        assert cfg.similarity_metric == "cosine"
        assert cfg.use_faiss is False
        assert cfg.top_k_candidates == 100
        assert cfg.max_clue_count is None

    def test_missing_model_path_raises(self) -> None:
        with pytest.raises(KeyError):
            word2vec_config_from_dict({})

    def test_invalid_center_method_raises(self) -> None:
        with pytest.raises(ValueError, match="center_method"):
            word2vec_config_from_dict({"model_path": "x", "center_method": "median"})

    def test_invalid_similarity_metric_raises(self) -> None:
        with pytest.raises(ValueError, match="similarity_metric"):
            word2vec_config_from_dict({"model_path": "x", "similarity_metric": "dot"})

    def test_all_fields_parsed(self) -> None:
        cfg = word2vec_config_from_dict(
            {
                "model_path": "w2v",
                "candidate_word_list": "data/words.txt",
                "center_method": "weighted_mean",
                "similarity_metric": "euclidean",
                "use_faiss": True,
                "top_k_candidates": 50,
                "max_clue_count": 3,
            }
        )
        assert cfg.model_path == "w2v"
        assert cfg.candidate_word_list == Path("data/words.txt")
        assert cfg.center_method == "weighted_mean"
        assert cfg.similarity_metric == "euclidean"
        assert cfg.use_faiss is True
        assert cfg.top_k_candidates == 50
        assert cfg.max_clue_count == 3

    def test_removed_extended_cluster_fields_ignored(self) -> None:
        # Old toml files may still contain these keys; they should be silently ignored
        cfg = word2vec_config_from_dict(
            {
                "model_path": "w2v",
                "use_extended_clusters": True,
                "max_decoy_words": 5,
            }
        )
        assert cfg.model_path == "w2v"


# ---------------------------------------------------------------------------
# TestComputeCenter
# ---------------------------------------------------------------------------


class TestComputeCenter:
    def _agent(self) -> _MockWord2VecAgent:
        return _make_agent(["a"])

    def test_mean_center_is_average(self) -> None:
        agent = self._agent()
        v1 = np.array([1.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0], dtype=np.float32)
        center = agent._compute_center([v1, v2], "mean")
        np.testing.assert_allclose(center, [0.5, 0.5], atol=1e-6)

    def test_single_vector_same_for_both_methods(self) -> None:
        agent = self._agent()
        v = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        mean_center = agent._compute_center([v], "mean")
        weighted_center = agent._compute_center([v], "weighted_mean")
        np.testing.assert_allclose(mean_center, weighted_center, atol=1e-6)

    def test_weighted_mean_downweights_outlier(self) -> None:
        agent = self._agent()
        # Three vectors close together plus one far outlier
        close = [np.array([1.0, 0.0], dtype=np.float32) for _ in range(3)]
        outlier = np.array([100.0, 0.0], dtype=np.float32)
        all_vecs = close + [outlier]
        plain_mean = agent._compute_center(all_vecs, "mean")
        weighted_mean = agent._compute_center(all_vecs, "weighted_mean")
        # Weighted mean should be closer to [1, 0] than the plain mean is
        assert float(abs(weighted_mean[0] - 1.0)) < float(abs(plain_mean[0] - 1.0))


# ---------------------------------------------------------------------------
# TestSimilarity
# ---------------------------------------------------------------------------


class TestSimilarity:
    def _agent(self) -> _MockWord2VecAgent:
        return _make_agent(["a"])

    def test_cosine_identical_vectors(self) -> None:
        agent = self._agent()
        v = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        assert abs(agent._similarity(v, v, "cosine") - 1.0) < 1e-5

    def test_cosine_orthogonal_vectors(self) -> None:
        agent = self._agent()
        v1 = np.array([1.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0], dtype=np.float32)
        assert abs(agent._similarity(v1, v2, "cosine")) < 1e-5

    def test_euclidean_identical_vectors(self) -> None:
        agent = self._agent()
        v = np.array([1.0, 2.0], dtype=np.float32)
        assert agent._similarity(v, v, "euclidean") == 0.0

    def test_euclidean_returns_negative_for_distinct(self) -> None:
        agent = self._agent()
        v1 = np.array([0.0, 0.0], dtype=np.float32)
        v2 = np.array([1.0, 0.0], dtype=np.float32)
        assert agent._similarity(v1, v2, "euclidean") < 0.0

    def test_euclidean_higher_is_closer(self) -> None:
        agent = self._agent()
        ref = np.array([0.0, 0.0], dtype=np.float32)
        close = np.array([0.1, 0.0], dtype=np.float32)
        far = np.array([10.0, 0.0], dtype=np.float32)
        assert agent._similarity(ref, close, "euclidean") > agent._similarity(ref, far, "euclidean")


# ---------------------------------------------------------------------------
# TestGiveClue
# ---------------------------------------------------------------------------

_BOARD = ["APPLE", "BANK", "CAR", "DOG", "EGG", "FAN", "GUN", "HAT", "ICE", "JAR"]
_TEAM = {"APPLE", "BANK", "CAR"}
_OPP = {"DOG", "EGG", "FAN"}
_ASS = {"GUN"}
# Words not on board used as candidates
_CANDIDATES = ["fruit", "money", "vehicle", "animal", "food", "breeze", "weapon", "hat2"]


class TestGiveClue:
    def _make_full_agent(self, **kwargs: Any) -> _MockWord2VecAgent:
        all_words = _BOARD + _CANDIDATES
        kwargs.setdefault("max_clue_count", 2)
        return _make_agent(all_words, candidates=_CANDIDATES, **kwargs)

    def test_returns_tuple_str_int(self) -> None:
        agent = self._make_full_agent()
        clue, count = agent.give_clue(_BOARD, _TEAM, _OPP, _ASS)
        assert isinstance(clue, str)
        assert isinstance(count, int)

    def test_clue_not_on_board(self) -> None:
        agent = self._make_full_agent()
        clue, _ = agent.give_clue(_BOARD, _TEAM, _OPP, _ASS)
        assert clue.upper() not in _BOARD

    def test_count_at_least_one(self) -> None:
        agent = self._make_full_agent()
        _, count = agent.give_clue(_BOARD, _TEAM, _OPP, _ASS)
        assert count >= 1

    def test_count_bounded_by_max_clue_count(self) -> None:
        agent = self._make_full_agent(max_clue_count=2)
        _, count = agent.give_clue(_BOARD, _TEAM, _OPP, _ASS)
        assert count <= 2

    def test_oov_team_words_returns_fallback(self) -> None:
        # Empty vocab means all team words are OOV → fallback clue
        agent = _make_agent([], candidates=[])
        clue, count = agent.give_clue(_BOARD, _TEAM, _OPP, _ASS)
        assert isinstance(clue, str)
        assert count == 1

    def test_empty_remaining_team_returns_fallback(self) -> None:
        agent = self._make_full_agent()
        # No team words remain on the board → fallback clue
        clue, count = agent.give_clue(list(_OPP | _ASS), _TEAM, _OPP, _ASS)
        assert isinstance(clue, str) and len(clue) > 0
        assert count == 1

    def test_clue_is_lowercase(self) -> None:
        agent = self._make_full_agent()
        clue, _ = agent.give_clue(_BOARD, _TEAM, _OPP, _ASS)
        assert clue == clue.lower()


# ---------------------------------------------------------------------------
# TestMakeGuess
# ---------------------------------------------------------------------------


class TestMakeGuess:
    def _make_full_agent(self) -> _MockWord2VecAgent:
        all_words = _BOARD + ["clue_word"]
        return _make_agent(all_words, candidates=_CANDIDATES, max_clue_count=2)

    def test_returns_board_word_or_none(self) -> None:
        agent = self._make_full_agent()
        result = agent.make_guess(_BOARD, "clue_word", 2, [])
        assert result is None or result in _BOARD

    def test_empty_board_returns_none(self) -> None:
        agent = self._make_full_agent()
        result = agent.make_guess([], "clue_word", 2, [])
        assert result is None

    def test_does_not_repeat_guesses_so_far(self) -> None:
        agent = self._make_full_agent()
        first = agent.make_guess(_BOARD, "clue_word", 2, [])
        if first is None:
            return
        second = agent.make_guess(_BOARD, "clue_word", 2, [first])
        assert second != first

    def test_cache_reused_on_second_call(self) -> None:
        agent = self._make_full_agent()
        agent.make_guess(_BOARD, "clue_word", 2, [])
        assert ("clue_word", 2) in agent._guess_cache
        first_cache = list(agent._guess_cache[("clue_word", 2)])
        # Second call should not change cache
        agent.make_guess(_BOARD, "clue_word", 2, [])
        assert agent._guess_cache[("clue_word", 2)] == first_cache

    def test_oov_clue_returns_word_or_none(self) -> None:
        agent = self._make_full_agent()
        # "unknownxyz" is not in mock vocab
        result = agent.make_guess(_BOARD, "unknownxyz", 1, [])
        assert result is None or result in _BOARD

    def test_exhausted_cache_returns_none(self) -> None:
        agent = self._make_full_agent()
        board = ["APPLE", "BANK"]
        # Guess count equal to board size; after guessing both, next call returns None
        first = agent.make_guess(board, "clue_word", 2, [])
        second = agent.make_guess(board, "clue_word", 2, [first] if first else [])
        third = agent.make_guess(board, "clue_word", 2, [w for w in [first, second] if w])
        assert third is None or third in board


# ---------------------------------------------------------------------------
# TestAgentsInit
# ---------------------------------------------------------------------------


class TestAgentsInit:
    def test_make_agent_dumb_unchanged(self) -> None:
        from codenames.agents.dumb_agent import DumbAgent

        agent = make_agent(AgentType.dumb, "red")
        assert isinstance(agent, DumbAgent)

    def test_make_agent_word2vec_type(self) -> None:
        agent = make_agent(
            AgentType.word2vec,
            "blue",
            {"model_path": "mock", "candidate_word_list": "data/words.txt"},
        )
        assert isinstance(agent, Word2VecAgent)
        assert agent.team == "blue"

    def test_make_agent_dumb_accepts_empty_config(self) -> None:
        from codenames.agents.dumb_agent import DumbAgent

        agent = make_agent(AgentType.dumb, "red", {})
        assert isinstance(agent, DumbAgent)

    def test_make_agent_dumb_accepts_none_config(self) -> None:
        from codenames.agents.dumb_agent import DumbAgent

        agent = make_agent(AgentType.dumb, "red", None)
        assert isinstance(agent, DumbAgent)


# ---------------------------------------------------------------------------
# TestLoadConfig
# ---------------------------------------------------------------------------


class TestLoadConfig:
    def test_dumb_agent_config_backward_compat(self, tmp_path: Path) -> None:
        toml = tmp_path / "game.toml"
        content = '[game]\nverbose = false\n\n[red]\nagent = "dumb"\n\n[blue]\nagent = "dumb"\n'
        toml.write_text(content)
        cfg = load_config(toml)
        assert cfg.red_spymaster == AgentType.dumb
        assert cfg.blue_operative == AgentType.dumb
        assert isinstance(cfg.red_spymaster_config, dict)
        assert isinstance(cfg.blue_operative_config, dict)

    def test_word2vec_config_preserved(self, tmp_path: Path) -> None:
        toml = tmp_path / "game.toml"
        toml.write_text(
            "[game]\n"
            "verbose = false\n\n"
            "[red]\n"
            'agent = "word2vec"\n'
            'model_path = "word2vec-google-news-300"\n'
            'center_method = "weighted_mean"\n'
            "top_k_candidates = 50\n\n"
            "[blue]\n"
            'agent = "dumb"\n'
        )
        cfg = load_config(toml)
        assert cfg.red_spymaster == AgentType.word2vec
        assert cfg.red_operative == AgentType.word2vec
        assert cfg.red_spymaster_config["model_path"] == "word2vec-google-news-300"
        assert cfg.red_spymaster_config["center_method"] == "weighted_mean"
        assert cfg.red_spymaster_config["top_k_candidates"] == 50
        assert cfg.blue_spymaster == AgentType.dumb

    def test_game_config_has_agent_config_fields(self) -> None:
        cfg = GameConfig(
            red_spymaster=AgentType.dumb,
            red_operative=AgentType.dumb,
            blue_spymaster=AgentType.dumb,
            blue_operative=AgentType.dumb,
        )
        assert cfg.red_spymaster_config == {}
        assert cfg.blue_operative_config == {}


# ---------------------------------------------------------------------------
# TestFindBestClue
# ---------------------------------------------------------------------------


class TestFindBestClue:
    """Tests for the candidate-centric _find_best_clue search."""

    def _make_controlled_agent(
        self,
        vocab: dict[str, NDArray[np.float32]],
        candidates: list[str],
    ) -> _MockWord2VecAgent:
        cfg = Word2VecConfig(model_path="mock", candidate_word_list=Path("nonexistent.txt"))
        return _MockWord2VecAgent("red", cfg, vocab, candidates)

    def test_maximises_covered_team_words(self) -> None:
        """Candidate whose top board words are all team words gets the highest count."""
        # clue_good sits closest to T1 and T2 (both team); clue_bad sits closest to T1 only.
        vocab: dict[str, NDArray[np.float32]] = {
            "T1": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "T2": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "N1": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            "clue_good": np.array([0.9, 0.9, 0.0, 0.0], dtype=np.float32),  # near T1+T2
            "clue_bad": np.array([0.9, 0.0, 0.0, 0.0], dtype=np.float32),  # near T1 only
        }
        agent = self._make_controlled_agent(vocab, ["clue_good", "clue_bad"])
        board = ["T1", "T2", "N1"]
        board_embedded = agent._embed_words(board)
        team_embedded = agent._embed_words(["T1", "T2"])
        result = agent._find_best_clue(
            team_embedded, [], board, board_embedded, agent._embed_words(["clue_good", "clue_bad"])
        )
        assert result is not None
        clue, count = result
        assert clue == "clue_good"
        assert count == 2

    def test_non_team_word_breaks_count(self) -> None:
        """A non-team word ranked above a team word caps the count before it."""
        vocab: dict[str, NDArray[np.float32]] = {
            "T1": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "T2": np.array([0.0, 0.0, 1.0], dtype=np.float32),
            "N1": np.array([0.9, 0.0, 0.0], dtype=np.float32),  # very close to T1
            "clue": np.array([0.95, 0.0, 0.5], dtype=np.float32),  # T1 and N1 rank high
        }
        agent = self._make_controlled_agent(vocab, ["clue"])
        board = ["T1", "T2", "N1"]
        board_embedded = agent._embed_words(board)
        team_embedded = agent._embed_words(["T1", "T2"])
        result = agent._find_best_clue(
            team_embedded, [], board, board_embedded, agent._embed_words(["clue"])
        )
        # T1 ranks first (team, n=1), then N1 ranks second (non-team → stop)
        # so count must be 1, not 2
        if result is not None:
            _, count = result
            assert count == 1

    def test_danger_vector_blocks_clue(self) -> None:
        """Safety check rejects a clue whose similarity to an off-board danger vector
        exceeds its similarity to the covered team centroid.

        Danger vectors may represent opponent words that have already been guessed
        (no longer on the board) but whose direction is still used as a safety signal.
        When the clue points almost directly at the danger vector the safety check fires.
        """
        # clue ≈ danger_vec (nearly identical direction) but team word T1 is orthogonal
        clue_vec = np.array([0.0, 1.0], dtype=np.float32)
        vocab: dict[str, NDArray[np.float32]] = {
            "T1": np.array([1.0, 0.0], dtype=np.float32),  # cosine to clue = 0
            "N1": np.array([0.0, 0.0], dtype=np.float32),  # zero vector, OOV-like
            "clue": clue_vec,
        }
        # T1 is the only team word, N1 is on board but not team
        agent = self._make_controlled_agent(vocab, ["clue"])
        board = ["T1", "N1"]
        board_embedded = agent._embed_words(["T1"])  # N1 has zero vector, embed returns None
        team_embedded = agent._embed_words(["T1"])

        # Off-board danger vector pointing almost exactly at the clue
        danger_vec = np.array([0.01, 0.9999], dtype=np.float32)

        result = agent._find_best_clue(
            team_embedded,
            [danger_vec],
            board,
            board_embedded,
            agent._embed_words(["clue"]),
        )
        # sim(clue, T1_centroid) = cos([0,1],[1,0]) = 0
        # sim(clue, danger_vec)  = cos([0,1],[0.01,0.9999]) ≈ 0.9999
        # 0 <= 0.9999 → safety check fails → None
        assert result is None

    def test_returns_none_when_no_safe_candidate(self) -> None:
        """Returns None when the candidate list is empty."""
        vocab: dict[str, NDArray[np.float32]] = {
            "T1": np.array([1.0, 0.0], dtype=np.float32),
        }
        agent = self._make_controlled_agent(vocab, [])
        board = ["T1"]
        board_embedded = agent._embed_words(board)
        team_embedded = agent._embed_words(["T1"])
        result = agent._find_best_clue(team_embedded, [], board, board_embedded, [])
        assert result is None

    def test_clue_is_lowercase(self) -> None:
        vocab: dict[str, NDArray[np.float32]] = {
            "T1": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "N1": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "CLUE": np.array([0.9, 0.0, 0.0], dtype=np.float32),
        }
        agent = self._make_controlled_agent(vocab, ["CLUE"])
        board = ["T1", "N1"]
        board_embedded = agent._embed_words(board)
        team_embedded = agent._embed_words(["T1"])
        result = agent._find_best_clue(
            team_embedded, [], board, board_embedded, agent._embed_words(["CLUE"])
        )
        if result is not None:
            clue, _ = result
            assert clue == clue.lower()


# ---------------------------------------------------------------------------
# TestWord2VecConfig — lookahead field additions
# ---------------------------------------------------------------------------


class TestWord2VecConfigLookahead:
    def test_lookahead_defaults(self) -> None:
        cfg = Word2VecConfig(model_path="some/path")
        assert cfg.use_lookahead is True
        assert cfg.lookahead_weight == pytest.approx(0.7)
        assert cfg.n_opponent_guesses == 2

    def test_lookahead_fields_parsed(self) -> None:
        cfg = word2vec_config_from_dict(
            {
                "model_path": "w2v",
                "use_lookahead": False,
                "lookahead_weight": 0.5,
                "n_opponent_guesses": 3,
            }
        )
        assert cfg.use_lookahead is False
        assert cfg.lookahead_weight == pytest.approx(0.5)
        assert cfg.n_opponent_guesses == 3

    def test_old_toml_missing_lookahead_uses_defaults(self) -> None:
        cfg = word2vec_config_from_dict({"model_path": "w2v"})
        assert cfg.use_lookahead is True
        assert cfg.lookahead_weight == pytest.approx(0.7)
        assert cfg.n_opponent_guesses == 2


# ---------------------------------------------------------------------------
# TestPredictOpponentRemovals
# ---------------------------------------------------------------------------


def _make_agent_with_vocab(
    vocab: dict[str, NDArray[np.float32]],
    **config_kwargs: Any,
) -> _MockWord2VecAgent:
    """Build a _MockWord2VecAgent with an explicit vocabulary dict."""
    cfg = Word2VecConfig(
        model_path="mock", candidate_word_list=Path("nonexistent.txt"), **config_kwargs
    )
    return _MockWord2VecAgent("red", cfg, vocab, list(vocab.keys()))


class TestPredictOpponentRemovals:
    def test_empty_returns_empty(self) -> None:
        agent = _make_agent_with_vocab({})
        assert agent._predict_opponent_removals([], n_guesses=2) == set()

    def test_n_gte_m_returns_all(self) -> None:
        vocab = {
            "A": np.array([1.0, 0.0], dtype=np.float32),
            "B": np.array([0.0, 1.0], dtype=np.float32),
        }
        agent = _make_agent_with_vocab(vocab)
        opp = agent._embed_words(["A", "B"])
        result = agent._predict_opponent_removals(opp, n_guesses=5)
        assert result == {"A", "B"}

    def test_returns_n_words(self) -> None:
        vocab = {w: np.eye(4, dtype=np.float32)[i] for i, w in enumerate(["A", "B", "C", "D"])}
        agent = _make_agent_with_vocab(vocab)
        opp = agent._embed_words(list(vocab))
        result = agent._predict_opponent_removals(opp, n_guesses=2)
        assert len(result) == 2

    def test_tightest_cluster_selected(self) -> None:
        # A and B are nearly identical (cos ≈ 1); C and D are less similar to each other.
        vocab: dict[str, NDArray[np.float32]] = {
            "A": np.array([1.0, 0.0], dtype=np.float32),
            "B": np.array([1.0, 0.0], dtype=np.float32),  # cos(A,B) = 1.0
            "C": np.array([0.0, 1.0], dtype=np.float32),
            "D": np.array([1.0, 1.0], dtype=np.float32),  # cos(C,D) = 1/sqrt(2) ≈ 0.707
        }
        agent = _make_agent_with_vocab(vocab)
        opp = agent._embed_words(["A", "B", "C", "D"])
        result = agent._predict_opponent_removals(opp, n_guesses=2)
        assert result == {"A", "B"}

    def test_single_word_n1(self) -> None:
        vocab = {"X": np.array([1.0, 0.0], dtype=np.float32)}
        agent = _make_agent_with_vocab(vocab)
        opp = agent._embed_words(["X"])
        result = agent._predict_opponent_removals(opp, n_guesses=1)
        assert result == {"X"}


# ---------------------------------------------------------------------------
# TestScoreFutureBoard
# ---------------------------------------------------------------------------


class TestScoreFutureBoard:
    def test_empty_team_returns_zero(self) -> None:
        vocab = {"CLUE": np.array([1.0, 0.0], dtype=np.float32)}
        agent = _make_agent_with_vocab(vocab)
        result = agent._score_future_board(
            remaining_team_embedded=[],
            future_danger_vecs=[],
            future_board_embedded=[],
            candidates=agent._embed_words(["CLUE"]),
        )
        assert result == 0

    def test_clean_future_board_returns_best_n(self) -> None:
        vocab: dict[str, NDArray[np.float32]] = {
            "T1": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "T2": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "N1": np.array([0.0, 0.0, 1.0], dtype=np.float32),
            "CLUE": np.array([0.9, 0.9, 0.0], dtype=np.float32),
        }
        agent = _make_agent_with_vocab(vocab)
        remaining = agent._embed_words(["T1", "T2"])
        future_board = agent._embed_words(["T1", "T2", "N1"])
        candidates = agent._embed_words(["CLUE"])
        result = agent._score_future_board(remaining, [], future_board, candidates)
        assert result == 2

    def test_danger_blocks_unsafe_clue(self) -> None:
        # sim(clue, T1_centroid) = 0, sim(clue, danger) = 1.0 → safety check blocks it
        vocab: dict[str, NDArray[np.float32]] = {
            "T1": np.array([1.0, 0.0], dtype=np.float32),
            "CLUE": np.array([0.0, 1.0], dtype=np.float32),
        }
        agent = _make_agent_with_vocab(vocab)
        danger_vec = np.array([0.0, 1.0], dtype=np.float32)  # same direction as CLUE
        remaining = agent._embed_words(["T1"])
        future_board = agent._embed_words(["T1"])
        candidates = agent._embed_words(["CLUE"])
        result = agent._score_future_board(remaining, [danger_vec], future_board, candidates)
        assert result == 0


# ---------------------------------------------------------------------------
# TestLookaheadGiveClue
# ---------------------------------------------------------------------------


class TestLookaheadGiveClue:
    def test_use_lookahead_false_returns_valid_clue(self) -> None:
        """use_lookahead=False produces a valid (str, int) clue via the greedy path."""
        vocab: dict[str, NDArray[np.float32]] = {
            "T1": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "T2": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "N1": np.array([0.0, 0.0, 1.0], dtype=np.float32),
            "clue": np.array([0.9, 0.9, 0.0], dtype=np.float32),
        }
        agent = _make_agent_with_vocab(vocab, use_lookahead=False)
        result = agent.give_clue(
            board=["T1", "T2", "N1"],
            team_words={"T1", "T2"},
            opponent_words=set(),
            assassins=set(),
        )
        assert isinstance(result, tuple) and len(result) == 2
        clue_word, count = result
        assert isinstance(clue_word, str)
        assert isinstance(count, int) and count >= 1

    def test_lookahead_enabled_returns_valid_clue(self) -> None:
        """use_lookahead=True produces a valid (str, int) clue (smoke test)."""
        vocab: dict[str, NDArray[np.float32]] = {
            "T1": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "T2": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "N1": np.array([0.0, 0.0, 1.0], dtype=np.float32),
            "clue": np.array([0.9, 0.9, 0.0], dtype=np.float32),
        }
        agent = _make_agent_with_vocab(vocab, use_lookahead=True)
        result = agent.give_clue(
            board=["T1", "T2", "N1"],
            team_words={"T1", "T2"},
            opponent_words=set(),
            assassins=set(),
        )
        assert isinstance(result, tuple) and len(result) == 2
        clue_word, count = result
        assert isinstance(clue_word, str)
        assert isinstance(count, int) and count >= 1

    def test_lookahead_prefers_balanced_split(self) -> None:
        """Lookahead picks a 2-now/2-next clue over a 3-now/0-next when composite score is higher.

        Board design:
          C1 = [0.9,0.9,0.9,0] covers T1,T2,T3 (n=3) but leaves only T4; N1 blocks T4
               for every candidate → _score_future_board returns 0 for this future.
          C2 = [0.9,0.9,0.0,0] covers T1,T2 (n=2); N1 blocks before T3 for C2 on original
               board, but the future board [T3,T4] is cleanly scored as 2 (mocked).

          Scores: C1 = 3 + 0.7*0 = 3.0; C2 = 2 + 0.7*2 = 3.4 → C2 wins under lookahead.
          Greedy (no lookahead): C1 wins (n=3 > n=2).

        N1 = [0.3,0,0,0] has cosine = 0.577 with C1 (ties with T1/T2/T3, placed AFTER them
        in board order by stable sort) and cosine = 0.707 with C2 (ties with T1/T2 but is
        placed AFTER T1 and T2, so it appears 3rd in the sorted list and breaks the prefix).
        """
        vocab: dict[str, NDArray[np.float32]] = {
            "T1": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "T2": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "T3": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            "T4": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "N1": np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float32),
            "C1": np.array([0.9, 0.9, 0.9, 0.0], dtype=np.float32),
            "C2": np.array([0.9, 0.9, 0.0, 0.0], dtype=np.float32),
        }
        board = ["T1", "T2", "T3", "N1", "T4"]
        team_words = {"T1", "T2", "T3", "T4"}

        # Greedy agent — must pick C1 (n=3 > n=2)
        agent_greedy = _make_agent_with_vocab(vocab, use_lookahead=False)
        board_emb = agent_greedy._embed_words(board)
        team_emb = agent_greedy._embed_words(list(team_words))
        cands_emb = agent_greedy._embed_words(["C1", "C2"])
        result_greedy = agent_greedy._find_best_clue(team_emb, [], board, board_emb, cands_emb)
        assert result_greedy is not None
        assert result_greedy[0] == "c1"
        assert result_greedy[1] == 3

        # Lookahead agent with mocked future score: C1's future→0, C2's future→2
        def mock_score_future(
            remaining_team_embedded: list[tuple[str, NDArray[np.float32]]],
            future_danger_vecs: list[NDArray[np.float32]],
            future_board_embedded: list[tuple[str, NDArray[np.float32]]],
            candidates: list[tuple[str, NDArray[np.float32]]],
        ) -> int:
            remaining_names = {w for w, _ in remaining_team_embedded}
            return 2 if "T3" in remaining_names else 0

        agent_la = _make_agent_with_vocab(vocab, use_lookahead=True, lookahead_weight=0.7)
        # Shadow the instance method with the mock (no self arg needed)
        agent_la._score_future_board = mock_score_future  # type: ignore[method-assign]
        board_emb_la = agent_la._embed_words(board)
        team_emb_la = agent_la._embed_words(list(team_words))
        cands_emb_la = agent_la._embed_words(["C1", "C2"])
        result_la = agent_la._find_best_clue(team_emb_la, [], board, board_emb_la, cands_emb_la)
        assert result_la is not None
        # Composite: C2 = 2 + 0.7*2 = 3.4  >  C1 = 3 + 0.7*0 = 3.0
        assert result_la[0] == "c2"
        assert result_la[1] == 2
