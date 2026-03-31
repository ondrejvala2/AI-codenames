from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm

from codenames.agents.agent import Agent
from codenames.agents.word2vec_config import Word2VecConfig

if TYPE_CHECKING:
    from gensim.models import KeyedVectors  # type: ignore[import-untyped]


class Word2VecAgent(Agent):
    """Spymaster and operative powered by word2vec embeddings.

    As spymaster, uses a candidate-centric search: for each candidate clue word,
    rank all board words by individual similarity to that clue, then count how many
    leading positions are team words before the first non-team word appears. That
    prefix length is the safe clue count. The candidate with the highest count wins
    (ties broken by similarity score).

    The candidate pool is built per-team-word: the top-k nearest words are retrieved
    for each team word individually and merged. This ensures candidates relevant to
    any single team word — not just the diffuse full-team centroid — are always present.

    As operative, simulates its own reasoning: ranks board words by individual
    similarity to the clue embedding and returns them in order.
    """

    def __init__(self, team: str, config: Word2VecConfig) -> None:
        super().__init__(team)
        self._config = config
        # Operative cache: (clue_lower, count) -> ordered guess list
        self._guess_cache: dict[tuple[str, int], list[str]] = {}

    # ------------------------------------------------------------------
    # Lazy model / candidate loading
    # ------------------------------------------------------------------

    @cached_property
    def model(self) -> KeyedVectors:
        """Load the word2vec model once on first access."""
        return self._load_model()

    def _load_model(self) -> KeyedVectors:
        from pathlib import Path  # noqa: PLC0415

        import gensim.downloader as api  # type: ignore[import-untyped]  # noqa: PLC0415
        from gensim.models import KeyedVectors  # noqa: PLC0415

        path = Path(self._config.model_path)
        if path.exists():
            print(f"Loading word2vec model from '{path}'...")
            kv: KeyedVectors = KeyedVectors.load(str(path))
            print(f"Model loaded ({len(kv):,} vectors).")
            return kv

        # Check for a previously saved local cache of the downloaded model
        kv_cache = Path(f"{self._config.model_path}.kv")
        if kv_cache.exists():
            print(f"Loading cached model from '{kv_cache}'...")
            kv = KeyedVectors.load(str(kv_cache))
            print(f"Model loaded ({len(kv):,} vectors).")
            return kv

        # First run: download via gensim, then save locally for future use
        print(f"Downloading word2vec model '{self._config.model_path}' via gensim (one-time)...")
        downloaded: KeyedVectors = api.load(self._config.model_path)
        print(f"Saving model to '{kv_cache}' for faster future loads...")
        downloaded.save(str(kv_cache))
        print(f"Model ready ({len(downloaded):,} vectors).")
        return downloaded

    @cached_property
    def _candidates(self) -> list[str]:
        """Word list filtered to only words present in the model vocabulary."""
        return self._load_candidates()

    def _load_candidates(self) -> list[str]:
        path = self._config.candidate_word_list
        words = path.read_text().splitlines()
        if self._config.max_clue_words is not None:
            words = words[: self._config.max_clue_words]
        result: list[str] = []
        for raw in tqdm(words, desc="Filtering candidate words", unit="word"):
            w = raw.strip()
            if w and self._in_vocab(w):
                result.append(w)
        print(f"Candidate word list ready: {len(result):,} words in vocabulary.")
        return result

    # ------------------------------------------------------------------
    # Vocabulary helpers
    # ------------------------------------------------------------------

    def _in_vocab(self, word: str) -> bool:
        return word.upper() in self.model or word.lower() in self.model

    def _embed(self, word: str) -> NDArray[np.float32] | None:
        """Return the embedding for word (tries uppercase then lowercase), or None."""
        if word.upper() in self.model:
            vec: NDArray[np.float32] = self.model[word.upper()]
            return vec
        if word.lower() in self.model:
            vec = self.model[word.lower()]
            return vec
        return None

    def _embed_words(self, words: list[str]) -> list[tuple[str, NDArray[np.float32]]]:
        """Return (word, vector) pairs, silently skipping OOV words."""
        result: list[tuple[str, NDArray[np.float32]]] = []
        for w in words:
            vec = self._embed(w)
            if vec is not None:
                result.append((w, vec))
        return result

    # ------------------------------------------------------------------
    # Center computation
    # ------------------------------------------------------------------

    def _compute_center(
        self,
        vectors: list[NDArray[np.float32]],
        method: str,
    ) -> NDArray[np.float32]:
        """Compute a centroid of the given vectors.

        'mean': simple average.
        'weighted_mean': weight each vector by its inverse distance from the
            plain mean, giving outliers less influence.
        """
        mat = np.stack(vectors)  # (n, dim)
        if method == "mean" or len(vectors) == 1:
            result: NDArray[np.float32] = mat.mean(axis=0)
            return result

        plain_mean: NDArray[np.float32] = mat.mean(axis=0)
        dists: NDArray[np.float32] = np.linalg.norm(mat - plain_mean, axis=1)
        weights: NDArray[np.float32] = 1.0 / (dists + 1e-8)
        weights = weights / weights.sum()
        weighted: NDArray[np.float32] = (mat * weights[:, np.newaxis]).sum(axis=0)
        return weighted

    # ------------------------------------------------------------------
    # Similarity computation
    # ------------------------------------------------------------------

    def _similarity(
        self,
        vec_a: NDArray[np.float32],
        vec_b: NDArray[np.float32],
        metric: str,
    ) -> float:
        """Compute scalar similarity; higher is always better."""
        if metric == "cosine":
            norm_a = float(np.linalg.norm(vec_a))
            norm_b = float(np.linalg.norm(vec_b))
            if norm_a == 0.0 or norm_b == 0.0:
                return 0.0
            return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
        # euclidean: negate so "higher is better" invariant holds
        return float(-np.linalg.norm(vec_a - vec_b))

    # ------------------------------------------------------------------
    # FAISS helpers (optional)
    # ------------------------------------------------------------------

    def _faiss_top_k(
        self,
        candidate_words: list[str],
        query: NDArray[np.float32],
        k: int,
    ) -> list[tuple[str, NDArray[np.float32]]]:
        """Return top-k candidate words by similarity using a FAISS index."""
        import faiss  # type: ignore[import-not-found]  # noqa: PLC0415

        vecs = np.stack(
            [self.model[w] if w in self.model else self.model[w.upper()] for w in candidate_words]
        ).astype(np.float32)
        dim = vecs.shape[1]
        query_2d = query.reshape(1, -1).astype(np.float32)

        if self._config.similarity_metric == "cosine":
            faiss.normalize_L2(vecs)
            faiss.normalize_L2(query_2d)
            index = faiss.IndexFlatIP(dim)
        else:
            index = faiss.IndexFlatL2(dim)

        index.add(vecs)
        _, indices = index.search(query_2d, min(k, len(candidate_words)))
        result: list[tuple[str, NDArray[np.float32]]] = []
        for idx in indices[0]:
            if idx >= 0:
                word = candidate_words[int(idx)]
                vec = self._embed(word)
                if vec is not None:
                    result.append((word, vec))
        return result

    # ------------------------------------------------------------------
    # Candidate pool: top-k per team word (union)
    # ------------------------------------------------------------------

    def _get_candidates_per_word(
        self,
        team_embedded: list[tuple[str, NDArray[np.float32]]],
        board_lower: set[str],
    ) -> list[tuple[str, NDArray[np.float32]]]:
        """Build a candidate pool: union of top-k words nearest each team word.

        Retrieving candidates per-word (rather than near the full-team centroid)
        ensures that words semantically close to any individual team word are
        always present in the pool, not just words near the diffuse average.
        """
        valid = [w for w in self._candidates if w.lower() not in board_lower]
        k = self._config.top_k_candidates
        metric = self._config.similarity_metric
        seen: set[str] = set()
        result: list[tuple[str, NDArray[np.float32]]] = []

        for _, team_vec in team_embedded:
            if self._config.use_faiss:
                top_k = self._faiss_top_k(valid, team_vec, k)
            else:
                # Score every valid candidate against this team word's vector
                def _score(w: str, tv: NDArray[np.float32] = team_vec) -> float:
                    key = w if w in self.model else w.upper()
                    try:
                        return self._similarity(self.model[key], tv, metric)
                    except KeyError:
                        return float("-inf")

                scored = sorted(valid, key=_score, reverse=True)
                top_k = [(w, v) for w in scored[:k] if (v := self._embed(w)) is not None]

            for word, vec in top_k:
                if word not in seen:
                    seen.add(word)
                    result.append((word, vec))

        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _cap_count(self, clue: str, count: int) -> tuple[str, int]:
        """Apply max_clue_count cap if configured."""
        if self._config.max_clue_count is not None:
            count = min(count, self._config.max_clue_count)
        return clue, count

    # ------------------------------------------------------------------
    # Lookahead helpers
    # ------------------------------------------------------------------

    def _predict_opponent_removals(
        self,
        opponent_embedded: list[tuple[str, NDArray[np.float32]]],
        n_guesses: int,
    ) -> set[str]:
        """Predict which opponent words will be removed next turn.

        Finds the tightest cluster of n_guesses opponent words — those with the
        highest average pairwise similarity — since a good opponent spymaster
        will clue words that are semantically close to each other.
        """
        from itertools import combinations  # noqa: PLC0415

        if not opponent_embedded:
            return set()

        n = min(n_guesses, len(opponent_embedded))
        if n >= len(opponent_embedded):
            return {w for w, _ in opponent_embedded}

        words = [w for w, _ in opponent_embedded]
        vecs = [v for _, v in opponent_embedded]
        m = len(words)
        metric = self._config.similarity_metric

        # Precompute upper-triangular pairwise similarity matrix
        sim: list[list[float]] = [[0.0] * m for _ in range(m)]
        for i in range(m):
            for j in range(i + 1, m):
                s = self._similarity(vecs[i], vecs[j], metric)
                sim[i][j] = s
                sim[j][i] = s

        best_score = float("-inf")
        best_combo: tuple[int, ...] = tuple(range(n))
        pair_count = n * (n - 1) / 2

        for combo in combinations(range(m), n):
            if pair_count == 0:
                score = 0.0
            else:
                total = sum(
                    sim[combo[a]][combo[b]]
                    for a in range(len(combo))
                    for b in range(a + 1, len(combo))
                )
                score = total / pair_count

            if score > best_score:
                best_score = score
                best_combo = combo

        return {words[i] for i in best_combo}

    def _score_future_board(
        self,
        remaining_team_embedded: list[tuple[str, NDArray[np.float32]]],
        future_danger_vecs: list[NDArray[np.float32]],
        future_board_embedded: list[tuple[str, NDArray[np.float32]]],
        candidates: list[tuple[str, NDArray[np.float32]]],
    ) -> int:
        """Greedy clue search on a simulated future board.

        Identical prefix-count + safety-check logic to _find_best_clue, but
        with no recursion and no _is_valid_clue call (candidates already passed
        validation on the real board; removing words only loosens stem constraints).
        Returns the best n achievable, or 0 if nothing safe is found.
        """
        metric = self._config.similarity_metric
        team_set = frozenset(w for w, _ in remaining_team_embedded)
        best_n = 0

        for _clue_word, clue_vec in candidates:
            ranked = sorted(
                future_board_embedded,
                key=lambda wv: self._similarity(wv[1], clue_vec, metric),
                reverse=True,
            )

            n = 0
            for word, _ in ranked:
                if word in team_set:
                    n += 1
                else:
                    break

            if n == 0:
                continue

            covered_vecs = [v for _, v in ranked[:n]]
            center = self._compute_center(covered_vecs, self._config.center_method)
            sim_c = self._similarity(clue_vec, center, metric)

            if any(sim_c <= self._similarity(clue_vec, dv, metric) for dv in future_danger_vecs):
                continue

            if n > best_n:
                best_n = n

        return best_n

    # ------------------------------------------------------------------
    # Candidate-centric clue search
    # ------------------------------------------------------------------

    def _find_best_clue(
        self,
        team_embedded: list[tuple[str, NDArray[np.float32]]],
        danger_vecs: list[NDArray[np.float32]],
        board: list[str],
        board_embedded: list[tuple[str, NDArray[np.float32]]],
        candidates: list[tuple[str, NDArray[np.float32]]],
    ) -> tuple[str, int] | None:
        """Find the best clue by evaluating each candidate against the full board ranking.

        For each candidate clue word:
          1. Rank all board words by individual similarity to the clue.
          2. Count how many consecutive leading positions are team words (stop at the
             first non-team word). That count is the maximum safe clue number for this
             candidate — the operative will guess exactly those team words and stop.
          3. Safety check: the clue's similarity to the covered-team centroid must
             exceed its similarity to every individual opponent/assassin word.

        Maximises count first, then similarity as a tiebreaker.
        """
        metric = self._config.similarity_metric
        # Fast membership test: original case as stored in board_embedded
        team_set = frozenset(w for w, _ in team_embedded)

        best_clue: tuple[str, int] | None = None
        best_n = 0
        best_sim = float("-inf")

        # Lookahead: precompute opponent removal prediction once (constant across candidates)
        best_score_la: float = float("-inf")
        best_balance: int = 0
        predicted_removals: set[str] = set()
        future_danger_vecs_base: list[NDArray[np.float32]] = []
        if self._config.use_lookahead:
            opponent_emb_la: list[tuple[str, NDArray[np.float32]]] = getattr(
                self, "_lookahead_opponent_embedded", []
            )
            assassin_emb_la: list[tuple[str, NDArray[np.float32]]] = getattr(
                self, "_lookahead_assassin_embedded", []
            )
            predicted_removals = self._predict_opponent_removals(
                opponent_emb_la, self._config.n_opponent_guesses
            )
            future_danger_vecs_base = [
                v for w, v in opponent_emb_la if w not in predicted_removals
            ] + [v for _, v in assassin_emb_la]

        for clue_word, clue_vec in candidates:
            if not self._is_valid_clue(clue_word, board):
                continue

            # Rank every board word by individual similarity to this candidate clue.
            # This directly models what the operative will do when it receives the clue.
            ranked = sorted(
                board_embedded,
                key=lambda wv: self._similarity(wv[1], clue_vec, metric),
                reverse=True,
            )

            # Walk down the ranking: count the unbroken prefix of team words.
            # The first non-team word that appears would be the operative's next guess,
            # so we cannot safely include anything beyond it.
            n = 0
            for word, _ in ranked:
                if word in team_set:
                    n += 1
                else:
                    break  # first non-team word — stop counting

            if n == 0:
                continue  # clue's top board word isn't a team word at all

            # Safety check: sim(clue, centroid of covered team words) must strictly
            # exceed sim(clue, each individual danger word). This ensures the clue is
            # more semantically aligned with the team cluster than with any danger word.
            covered_vecs = [v for _, v in ranked[:n]]
            center = self._compute_center(covered_vecs, self._config.center_method)
            sim_c = self._similarity(clue_vec, center, metric)

            if any(sim_c <= self._similarity(clue_vec, dv, metric) for dv in danger_vecs):
                continue

            if not self._config.use_lookahead:
                # Greedy mode (original behaviour): prefer larger n, break ties by sim
                if n > best_n or (n == best_n and sim_c > best_sim):
                    best_n = n
                    best_sim = sim_c
                    best_clue = (clue_word.lower(), n)
            else:
                # Lookahead mode: simulate the future board after this clue + opponent turn
                covered_words = {w for w, _ in ranked[:n]}
                future_board = [
                    (w, v)
                    for w, v in board_embedded
                    if w not in covered_words and w not in predicted_removals
                ]
                remaining_team = [(w, v) for w, v in team_embedded if w not in covered_words]

                n_next = 0
                if remaining_team and future_board:
                    n_next = self._score_future_board(
                        remaining_team, future_danger_vecs_base, future_board, candidates
                    )

                # Composite score: immediate + discounted future
                score = n + self._config.lookahead_weight * n_next
                # Balance tiebreaker: prefer splits closer to 50/50
                balance = -abs(n - n_next)

                if (
                    best_clue is None
                    or score > best_score_la
                    or (score == best_score_la and balance > best_balance)
                    or (score == best_score_la and balance == best_balance and sim_c > best_sim)
                ):
                    best_score_la = score
                    best_balance = balance
                    best_n = n
                    best_sim = sim_c
                    best_clue = (clue_word.lower(), n)

        return best_clue

    # ------------------------------------------------------------------
    # Spymaster: give_clue
    # ------------------------------------------------------------------

    def give_clue(
        self,
        board: list[str],
        team_words: set[str],
        opponent_words: set[str],
        assassins: set[str],
        used_clues: set[str] | None = None,
    ) -> tuple[str, int]:
        """Generate a clue word and count using word2vec embeddings."""
        remaining_team = list(team_words & set(board))
        if not remaining_team:
            return self._cap_count(self._fallback_clue(board), 1)

        team_embedded = self._embed_words(remaining_team)
        if not team_embedded:
            return self._cap_count(self._fallback_clue(board), 1)

        opponent_embedded = self._embed_words(list(opponent_words & set(board)))
        assassin_embedded = self._embed_words(list(assassins & set(board)))

        # Individual danger vectors: used in the per-candidate safety check
        danger_vecs: list[NDArray[np.float32]] = [v for _, v in opponent_embedded] + [
            v for _, v in assassin_embedded
        ]

        board_embedded = self._embed_words(board)
        board_lower = {w.lower() for w in board}

        # Build candidate pool: union of top-k words nearest each individual team word.
        # This is more effective than a single lookup near the full-team centroid because
        # it captures candidates relevant to any team word, including tight subsets.
        candidates = self._get_candidates_per_word(team_embedded, board_lower)
        print(
            f"[{self.team}] Candidate pool: {len(candidates)} words "
            f"(top-{self._config.top_k_candidates} per each of {len(team_embedded)} team word(s))"
        )

        # Provide lookahead context (read inside _find_best_clue when use_lookahead=True).
        self._lookahead_opponent_embedded = opponent_embedded
        self._lookahead_assassin_embedded = assassin_embedded

        result = self._find_best_clue(team_embedded, danger_vecs, board, board_embedded, candidates)

        del self._lookahead_opponent_embedded
        del self._lookahead_assassin_embedded

        if result is not None:
            print(f"[{self.team}] Best clue: '{result[0]} {result[1]}'")
            return self._cap_count(*result)

        print(f"[{self.team}] No valid clue found — using fallback.")
        return self._cap_count(self._fallback_clue(board), 1)

    def _fallback_clue(self, board: list[str]) -> str:
        """Return any GAME_WORDS entry that passes the stem/substring check."""
        from codenames import constants  # noqa: PLC0415

        for word in constants.GAME_WORDS:
            if self._is_valid_clue(word, board):
                return word.lower()
        return "unknown"

    # ------------------------------------------------------------------
    # Operative: make_guess
    # ------------------------------------------------------------------

    def make_guess(
        self,
        board: list[str],
        clue: str,
        count: int,
        guesses_so_far: list[str],
    ) -> str | None:
        """Guess using the count-tuple of board words whose center is nearest to the clue."""
        cache_key = (clue.lower(), count)

        if cache_key not in self._guess_cache:
            self._guess_cache[cache_key] = self._compute_operative_guesses(board, clue, count)

        ordered = self._guess_cache[cache_key]
        board_set = set(board)
        guessed_set = set(guesses_so_far)
        remaining = [w for w in ordered if w in board_set and w not in guessed_set]
        return remaining[0] if remaining else None

    def _compute_operative_guesses(
        self,
        board: list[str],
        clue: str,
        count: int,
    ) -> list[str]:
        """Return the count board words most individually similar to the clue embedding."""
        clue_vec = self._embed(clue)
        if clue_vec is None:
            return sorted(board)

        board_embedded = self._embed_words(board)
        metric = self._config.similarity_metric
        sorted_board = sorted(
            board_embedded,
            key=lambda wv: self._similarity(wv[1], clue_vec, metric),
            reverse=True,
        )
        return [w for w, _ in sorted_board[:count]]


def make_word2vec_agent(team: str, agent_config: dict[str, Any]) -> Word2VecAgent:
    """Factory helper used by the agents package."""
    from codenames.agents.word2vec_config import word2vec_config_from_dict  # noqa: PLC0415

    config = word2vec_config_from_dict(agent_config)
    return Word2VecAgent(team, config)
