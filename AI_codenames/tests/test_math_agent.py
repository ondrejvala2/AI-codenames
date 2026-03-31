"""Tests for the MathAgent combinatorial index encoding."""

from math import comb

import pytest

from codenames.agents.math_agent import MathAgent, lex_rank, lex_unrank
from codenames.agents.math_config import MathConfig

# ---------------------------------------------------------------------------
# lex_rank / lex_unrank unit tests
# ---------------------------------------------------------------------------


def test_lex_rank_unrank_small_exhaustive() -> None:
    """For small (n, k), verify rank/unrank are exact inverses over all subsets."""
    for n in range(1, 7):
        for k in range(0, n + 1):
            total = comb(n, k)
            seen_ranks: set[int] = set()

            def _subsets(start: int, remaining: int) -> list[list[int]]:
                if remaining == 0:
                    return [[]]
                result = []
                for i in range(start, n - remaining + 1):
                    for tail in _subsets(i + 1, remaining - 1):
                        result.append([i] + tail)
                return result

            for idx, positions in enumerate(_subsets(0, k)):
                r = lex_rank(n, positions)
                assert 0 <= r < total, f"rank out of range: n={n} k={k} pos={positions}"
                assert r not in seen_ranks, f"duplicate rank: n={n} k={k} pos={positions}"
                seen_ranks.add(r)
                recovered = lex_unrank(n, k, r)
                assert recovered == positions, (
                    f"round-trip failed: n={n} k={k} pos={positions} → rank={r} → {recovered}"
                )


def test_lex_rank_known_values() -> None:
    """Spot-check known (n=4, k=2) lex ranks."""
    # Subsets of {0,1,2,3} in lex order: {0,1}=0, {0,2}=1, {0,3}=2, {1,2}=3, {1,3}=4, {2,3}=5
    assert lex_rank(4, [0, 1]) == 0
    assert lex_rank(4, [0, 2]) == 1
    assert lex_rank(4, [0, 3]) == 2
    assert lex_rank(4, [1, 2]) == 3
    assert lex_rank(4, [1, 3]) == 4
    assert lex_rank(4, [2, 3]) == 5


def test_lex_unrank_known_values() -> None:
    assert lex_unrank(4, 2, 0) == [0, 1]
    assert lex_unrank(4, 2, 3) == [1, 2]
    assert lex_unrank(4, 2, 5) == [2, 3]


def test_lex_rank_full_subset() -> None:
    """Subset of all n items should have rank C(n,n)-1 = 0."""
    assert lex_rank(5, [0, 1, 2, 3, 4]) == 0


def test_lex_rank_empty_subset() -> None:
    """Empty subset always has rank 0 (only one empty subset)."""
    assert lex_rank(5, []) == 0
    assert lex_unrank(5, 0, 0) == []


# ---------------------------------------------------------------------------
# MathAgent round-trip tests
# ---------------------------------------------------------------------------


def _make_agent(team: str = "red") -> MathAgent:
    config = MathConfig(
        candidate_word_list=MathConfig.__dataclass_fields__["candidate_word_list"].default
    )
    return MathAgent(team, config)


@pytest.fixture
def agent() -> MathAgent:
    return _make_agent()


def test_give_clue_returns_valid_tuple(agent: MathAgent) -> None:
    board = [
        "APPLE",
        "BANANA",
        "CHERRY",
        "DATE",
        "ELDERBERRY",
        "FIG",
        "GRAPE",
        "HONEYDEW",
        "KIWI",
        "LEMON",
        "MANGO",
        "NECTARINE",
        "ORANGE",
        "PAPAYA",
        "QUINCE",
        "RASPBERRY",
        "STRAWBERRY",
        "TANGERINE",
        "UGLI",
        "VANILLA",
        "WATERMELON",
        "XIGUA",
        "YUZU",
        "ZUCCHINI",
        "APRICOT",
    ]
    team_words = {
        "APPLE",
        "BANANA",
        "CHERRY",
        "DATE",
        "ELDERBERRY",
        "FIG",
        "GRAPE",
        "HONEYDEW",
        "KIWI",
    }
    clue, count = agent.give_clue(board, team_words, set(), set())

    assert isinstance(clue, str)
    assert clue.strip() != ""
    assert 1 <= count <= len(team_words)
    # Clue must not be on the board (case-insensitive)
    assert clue.upper() not in board


def test_round_trip_encodes_correct_words(agent: MathAgent) -> None:
    """Spymaster encodes → guesser decodes the exact same words."""
    board = [
        "ALPHA",
        "BRAVO",
        "CHARLIE",
        "DELTA",
        "ECHO",
        "FOXTROT",
        "GOLF",
        "HOTEL",
        "INDIA",
        "JULIET",
        "KILO",
        "LIMA",
        "MIKE",
        "NOVEMBER",
        "OSCAR",
        "PAPA",
        "QUEBEC",
        "ROMEO",
        "SIERRA",
        "TANGO",
        "UNIFORM",
        "VICTOR",
        "WHISKEY",
        "XRAY",
        "YANKEE",
    ]
    team_words = {"ALPHA", "CHARLIE", "ECHO", "GOLF", "INDIA", "KILO"}

    clue, count = agent.give_clue(board, team_words, set(), set())

    # Simulate guesser decoding all `count` words
    guessed: list[str] = []
    remaining = list(board)
    for _ in range(count):
        guess = agent.make_guess(remaining, clue, count, guessed)
        assert guess is not None, "Guesser returned None before all words were guessed"
        assert guess.upper() in board
        guessed.append(guess)
        remaining.remove(guess)

    # All guessed words must be team words
    for g in guessed:
        assert g.upper() in team_words, f"Guesser guessed non-team word: {g}"

    # After count guesses, guesser passes
    final = agent.make_guess(remaining, clue, count, guessed)
    assert final is None


def test_round_trip_k6_always_fits(agent: MathAgent) -> None:
    """C(25,6) = 177100 < 460K vocab → all 6-word subsets must encode successfully."""
    board = [
        "ALPHA",
        "BRAVO",
        "CHARLIE",
        "DELTA",
        "ECHO",
        "FOXTROT",
        "GOLF",
        "HOTEL",
        "INDIA",
        "JULIET",
        "KILO",
        "LIMA",
        "MIKE",
        "NOVEMBER",
        "OSCAR",
        "PAPA",
        "QUEBEC",
        "ROMEO",
        "SIERRA",
        "TANGO",
        "UNIFORM",
        "VICTOR",
        "WHISKEY",
        "XRAY",
        "YANKEE",
    ]
    # Test several 6-word subsets that span different rank ranges
    subsets = [
        {"ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT"},
        {"TANGO", "UNIFORM", "VICTOR", "WHISKEY", "XRAY", "YANKEE"},
        {"CHARLIE", "FOXTROT", "INDIA", "LIMA", "OSCAR", "ROMEO"},
    ]
    for team_words in subsets:
        clue, count = agent.give_clue(board, team_words, set(), set())
        assert count == 6, f"Expected count=6 for subset {team_words}, got {count}"

        guessed: list[str] = []
        remaining = list(board)
        for _ in range(count):
            guess = agent.make_guess(remaining, clue, count, guessed)
            assert guess is not None
            guessed.append(guess)
            remaining.remove(guess)

        assert {g.upper() for g in guessed} == team_words


def test_guesser_reconstructs_board_across_calls(agent: MathAgent) -> None:
    """Guesser returns consistent targets even as board shrinks between calls."""
    board = [
        "ALPHA",
        "BRAVO",
        "CHARLIE",
        "DELTA",
        "ECHO",
        "FOXTROT",
        "GOLF",
        "HOTEL",
        "INDIA",
        "JULIET",
        "KILO",
        "LIMA",
        "MIKE",
        "NOVEMBER",
        "OSCAR",
        "PAPA",
        "QUEBEC",
        "ROMEO",
        "SIERRA",
        "TANGO",
        "UNIFORM",
        "VICTOR",
        "WHISKEY",
        "XRAY",
        "YANKEE",
    ]
    team_words = {"BRAVO", "DELTA", "FOXTROT", "HOTEL", "JULIET", "LIMA"}

    clue, count = agent.give_clue(board, team_words, set(), set())

    # First call: full board
    remaining = list(board)
    guessed: list[str] = []

    g1 = agent.make_guess(remaining, clue, count, guessed)
    assert g1 is not None
    remaining.remove(g1)
    guessed.append(g1)

    # Second call: board shrank by one
    g2 = agent.make_guess(remaining, clue, count, guessed)
    assert g2 is not None
    assert g2.upper() != g1.upper()
    assert g2.upper() in team_words


def test_single_fallback_skips_intermediate_k() -> None:
    """With greedy_k_descent=False, if max-k fails the agent goes straight to k=1."""
    import tempfile
    from math import comb
    from pathlib import Path

    board = [
        "ALPHA",
        "BRAVO",
        "CHARLIE",
        "DELTA",
        "ECHO",
        "FOXTROT",
        "GOLF",
        "HOTEL",
        "INDIA",
        "JULIET",
        "KILO",
        "LIMA",
        "MIKE",
        "NOVEMBER",
        "OSCAR",
        "PAPA",
        "QUEBEC",
        "ROMEO",
        "SIERRA",
        "TANGO",
        "UNIFORM",
        "VICTOR",
        "WHISKEY",
        "XRAY",
        "YANKEE",
    ]
    # Use the last 9 board words alphabetically — lex rank = C(25,9)-1 = 2,042,974,
    # which far exceeds the 100-word vocab, guaranteeing k=9 fails.
    team_words = {
        "QUEBEC",
        "ROMEO",
        "SIERRA",
        "TANGO",
        "UNIFORM",
        "VICTOR",
        "WHISKEY",
        "XRAY",
        "YANKEE",
    }  # positions 16-24, highest possible lex rank

    # Truncate vocabulary so C(25,9)=2,042,975 overflows but k=1 (rank≤24) still fits.
    # We need at least 25 words so k=1 works, but fewer than C(25,9) so k=9 fails.
    # Write exactly 100 words that don't stem-conflict with the board.
    safe_words = [f"zword{i:04d}" for i in range(100)]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("\n".join(safe_words) + "\n")
        tmp_path = Path(f.name)

    assert len(safe_words) < comb(25, 9), "vocab must be smaller than C(25,9) for k=9 to fail"
    assert len(safe_words) >= 25, "vocab must have ≥25 words for k=1 to succeed"

    config = MathConfig(candidate_word_list=tmp_path, greedy_k_descent=False)
    agent = MathAgent("red", config)

    clue, count = agent.give_clue(board, team_words, set(), set())
    assert count == 1, f"Expected k=1 fallback, got count={count}"

    # Guesser must decode that single word correctly
    guess = agent.make_guess(list(board), clue, count, [])
    assert guess is not None
    assert guess.upper() in team_words

    tmp_path.unlink()


def test_fallback_when_all_ranks_overflow() -> None:
    """With a tiny word list that can't encode even 1 word, fallback triggers."""
    import tempfile
    from pathlib import Path

    # Create a 1-word vocabulary — can encode at most 1 word (C(25,1)=25 > 1 fails for most)
    # Use words that definitely don't stem-conflict with our board
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("xyzzy\n")
        tmp_path = Path(f.name)

    board = ["ABLE", "BAKER", "CHARLIE"] + [f"W{i}" for i in range(22)]
    team_words = {"ABLE", "BAKER"}

    config = MathConfig(candidate_word_list=tmp_path, fallback_to_dumb=True)
    tiny_agent = MathAgent("red", config)

    clue, count = tiny_agent.give_clue(board, team_words, set(), set())
    # Fallback should produce something (count=1, any valid word)
    assert isinstance(clue, str)
    assert count >= 1

    tmp_path.unlink()
