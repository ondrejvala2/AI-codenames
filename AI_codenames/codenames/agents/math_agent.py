"""Pure combinatorial index agent for Codenames.

Both the spymaster and the guesser share the same sorted vocabulary derived from
the current board.  The spymaster encodes the target subset of board words as its
lexicographic rank among all same-size subsets of the board, then returns the
vocabulary word at that index as the clue.  The guesser inverts this: it looks up
the clue word's rank in the same vocabulary, decodes the rank back to a subset of
board positions, and guesses those words.

No semantic reasoning is used.  The scheme is information-theoretically optimal:
it can always encode k words per turn so long as C(board_size, k) ≤ vocab_size.

With ~460 K valid clue words (data/words.txt minus board-conflict words):
  - k ≤ 6 is always encodable  (C(25,6) = 177 100 < 460 K)
  - k = 7  is nearly always encodable  (C(25,7) = 480 700 ≈ 460 K, ~96 %)
  - k = 8 or 9 succeeds ~43 % / ~23 % of the time (lucky rank)

Default strategy (greedy_k_descent=False): try k = len(team_words); if the rank
overflows, fall back directly to k = 1.  This deliberately keeps more words on the
board when the full encoding fails, forcing the opponent into a larger combination
space.  For Red (9 words) vs Blue (8 words):
  - Red win rate:  ~22.5 % (greedy) → ~51.5 % (single-fallback)
  - Mean rounds:    1.78              →   2.07

Legacy strategy (greedy_k_descent=True): tries every k from len(team_words) down
to 1, encoding the maximum possible words each turn.
"""

from __future__ import annotations

from bisect import bisect_left
from functools import cached_property
from math import comb
from typing import Any

from codenames.agents.agent import Agent
from codenames.agents.math_config import MathConfig
from codenames.utils.stemmer import stem

# ---------------------------------------------------------------------------
# Combinatorial number system helpers
# ---------------------------------------------------------------------------


def lex_rank(n: int, positions: list[int]) -> int:
    """Compute the 0-indexed lexicographic rank of a k-subset.

    Args:
        n: Total number of items (board size).
        positions: Sorted 0-indexed positions of the chosen items.

    Returns:
        Rank in [0, C(n, k) - 1].
    """
    rank, prev = 0, -1
    k = len(positions)
    for j, ij in enumerate(positions):
        for m in range(prev + 1, ij):
            rank += comb(n - m - 1, k - j - 1)
        prev = ij
    return rank


def lex_unrank(n: int, k: int, rank: int) -> list[int]:
    """Decode a rank back to sorted 0-indexed positions of a k-subset.

    Args:
        n: Total number of items (board size).
        k: Subset size.
        rank: Rank in [0, C(n, k) - 1].

    Returns:
        Sorted list of k positions.
    """
    positions: list[int] = []
    prev = -1
    remaining = rank
    for j in range(k):
        for m in range(prev + 1, n):
            c = comb(n - m - 1, k - j - 1)
            if remaining < c:
                positions.append(m)
                prev = m
                break
            remaining -= c
    return positions


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class MathAgent(Agent):
    """Combinatorial index agent: encodes/decodes word subsets via lex rank."""

    def __init__(self, team: str, config: MathConfig) -> None:
        super().__init__(team)
        self._config = config
        # Cache: frozenset(board) → sorted valid vocab list
        self._vocab_cache: dict[frozenset[str], list[str]] = {}
        # Cache: (frozenset(full_board), clue_lower, count) → ordered target words
        self._guess_cache: dict[tuple[frozenset[str], str, int], list[str]] = {}

    # ------------------------------------------------------------------
    # Vocabulary helpers
    # ------------------------------------------------------------------

    @cached_property
    def _all_words(self) -> list[str]:
        """All candidate words from the word list (lowercased, deduplicated, stripped).

        Lowercasing is required so that the sorted vocabulary order is consistent
        with the case-insensitive clue lookup in make_guess (bisect_left on
        clue.lower()).  Without it, mixed-case entries like 'Boxford' sort before
        'b…' words, causing the spymaster and guesser to see different positions
        for the same word.
        """
        path = self._config.candidate_word_list
        lines = path.read_text().splitlines()
        if self._config.max_clue_words is not None:
            lines = lines[: self._config.max_clue_words]
        seen: set[str] = set()
        result: list[str] = []
        for raw in lines:
            w = raw.strip().lower()
            if w and w not in seen:
                seen.add(w)
                result.append(w)
        return result

    @cached_property
    def _word_stems(self) -> list[str]:
        """Porter stems for every word in _all_words (parallel list).

        Pre-computed once so _build_valid_vocab avoids redundant stemming.
        """
        return [stem(w) for w in self._all_words]

    def _build_valid_vocab(self, board: list[str]) -> list[str]:
        """Return sorted list of clue words that have no conflict with the board.

        Result is cached by board state so repeated calls within the same turn
        are free.

        Args:
            board: Uppercase board words (already sorted is fine but not required).
        """
        board_key = frozenset(board)
        if board_key in self._vocab_cache:
            return self._vocab_cache[board_key]

        board_lower = [w.lower() for w in board]
        board_lower_set = frozenset(board_lower)
        board_stems = frozenset(stem(w) for w in board_lower)

        result: list[str] = []
        for w, w_stem in zip(self._all_words, self._word_stems):
            w_lower = w.lower()
            # Exact match
            if w_lower in board_lower_set:
                continue
            # Stem conflict
            if w_stem in board_stems:
                continue
            # Substring conflict in either direction
            if any(w_lower in b or b in w_lower for b in board_lower):
                continue
            result.append(w)

        vocab = sorted(result)
        self._vocab_cache[board_key] = vocab
        return vocab

    # ------------------------------------------------------------------
    # Spymaster
    # ------------------------------------------------------------------

    def give_clue(
        self,
        board: list[str],
        team_words: set[str],
        opponent_words: set[str],
        assassins: set[str],
        used_clues: set[str] | None = None,
    ) -> tuple[str, int]:
        """Encode the largest encodable subset of team_words as a lex-rank index.

        When greedy_k_descent=False (default): tries k = len(team_words) then
        falls back directly to k = 1.  This keeps the board larger on failure,
        making the opponent's next encoding harder.

        When greedy_k_descent=True: tries every k from len(team_words) down to 1,
        encoding the maximum possible words each turn.

        For each k, picks the lex-first k team words (minimizing the rank and
        maximizing the chance of fitting within the vocabulary size).
        """
        board_sorted = sorted(w.upper() for w in board)
        valid_vocab = self._build_valid_vocab(board_sorted)

        # Only consider team words that are still on the board
        remaining_team = sorted(w.upper() for w in team_words if w.upper() in board_sorted)

        max_k = len(remaining_team)
        if self._config.greedy_k_descent:
            k_candidates: list[int] = list(range(max_k, 0, -1))
        else:
            k_candidates = [max_k, 1] if max_k > 1 else [1]

        for k in k_candidates:
            target = remaining_team[:k]
            positions = [board_sorted.index(w) for w in target]
            rank = lex_rank(len(board_sorted), positions)
            if rank < len(valid_vocab):
                clue = valid_vocab[rank]
                if self._is_valid_clue(clue, board_sorted, used_clues):
                    return clue, k

        # Fallback: first valid word from the word list with count = 1
        if self._config.fallback_to_dumb:
            for w in self._all_words:
                if self._is_valid_clue(w, board_sorted, used_clues):
                    return w, 1

        return "unknown", 1

    # ------------------------------------------------------------------
    # Operative
    # ------------------------------------------------------------------

    def make_guess(
        self,
        board: list[str],
        clue: str,
        count: int,
        guesses_so_far: list[str],
    ) -> str | None:
        """Decode the clue word back to the target subset and return the next guess.

        Reconstructs the full board state at the start of this turn by combining
        the current remaining board with words already guessed this turn.  This
        ensures the same vocabulary and board are used regardless of how many
        guesses have already been made.
        """
        # Reconstruct full board at start of this turn
        full_board_sorted = sorted({w.upper() for w in board} | {w.upper() for w in guesses_so_far})
        cache_key = (frozenset(full_board_sorted), clue.lower(), count)

        if cache_key not in self._guess_cache:
            valid_vocab = self._build_valid_vocab(full_board_sorted)
            clue_lower = clue.lower()
            rank = bisect_left(valid_vocab, clue_lower)

            if rank < len(valid_vocab) and valid_vocab[rank] == clue_lower:
                positions = lex_unrank(len(full_board_sorted), count, rank)
                target = [full_board_sorted[i] for i in positions]
            else:
                # Clue not found in valid vocab — fall back to first count board words
                target = list(full_board_sorted[:count])

            self._guess_cache[cache_key] = target

        target_words = self._guess_cache[cache_key]
        guessed_set = {w.upper() for w in guesses_so_far}
        remaining = [w for w in target_words if w not in guessed_set and w in board]

        return remaining[0] if remaining else None


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def make_math_agent(team: str, agent_config: dict[str, Any]) -> MathAgent:
    """Instantiate a MathAgent from a raw config dict (e.g. from TOML)."""
    from pathlib import Path as _Path  # noqa: PLC0415

    raw = dict(agent_config)
    if "candidate_word_list" in raw:
        raw["candidate_word_list"] = _Path(raw["candidate_word_list"])

    config = MathConfig(**raw)
    return MathAgent(team, config)
