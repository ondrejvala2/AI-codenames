"""Tests for Codenames board initialisation."""

import random

from codenames import constants
from codenames.core.codenames import Codenames


class TestCodenamesBoard:
    def test_board_size(self) -> None:
        game = Codenames()
        assert len(game.board) == constants.BOARD_SIZE

    def test_red_word_count(self) -> None:
        game = Codenames()
        assert len(game.agents_words[0]) == constants.AGENTS + constants.PLUS_STARTING_AGENTS

    def test_blue_word_count(self) -> None:
        game = Codenames()
        assert len(game.agents_words[1]) == constants.AGENTS

    def test_civilian_count(self) -> None:
        game = Codenames()
        assert len(game.civilians) == constants.CIVILIANS

    def test_assassin_count(self) -> None:
        game = Codenames()
        assert len(game.assassins) == constants.ASSASSINS

    def test_all_sets_cover_board(self) -> None:
        """Union of all category sets must equal the full board set."""
        game = Codenames()
        all_words = game.agents_words[0] | game.agents_words[1] | game.civilians | game.assassins
        assert all_words == set(game.board)

    def test_sets_are_pairwise_disjoint(self) -> None:
        """No word should appear in more than one category."""
        game = Codenames()
        sets = [game.agents_words[0], game.agents_words[1], game.civilians, game.assassins]
        for i, a in enumerate(sets):
            for b in sets[i + 1 :]:
                assert a.isdisjoint(b), f"Overlap found: {a & b}"

    def test_all_board_words_from_game_words(self) -> None:
        game = Codenames()
        assert all(w in constants.GAME_WORDS for w in game.board)

    def test_board_words_unique(self) -> None:
        game = Codenames()
        assert len(game.board) == len(set(game.board))

    def test_seeded_board_is_reproducible(self) -> None:
        random.seed(42)
        game1 = Codenames()
        random.seed(42)
        game2 = Codenames()
        assert game1.board == game2.board

    def test_different_seeds_produce_different_boards(self) -> None:
        random.seed(1)
        game1 = Codenames()
        random.seed(2)
        game2 = Codenames()
        # With 409 words sampled to 25, different seeds overwhelmingly differ
        assert game1.board != game2.board
