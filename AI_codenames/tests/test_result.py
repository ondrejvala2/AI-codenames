"""Tests for GameResult, TurnRecord and GuessRecord dataclasses."""

import json

from codenames.models.result import GameResult, GuessRecord, TurnRecord


class TestGuessRecord:
    def test_fields(self) -> None:
        g = GuessRecord(word="SPY", result="correct")
        assert g.word == "SPY"
        assert g.result == "correct"


class TestTurnRecord:
    def test_fields(self) -> None:
        t = TurnRecord(team="red", clue="OCEAN", count=2)
        assert t.team == "red"
        assert t.clue == "OCEAN"
        assert t.count == 2

    def test_default_guesses_is_empty(self) -> None:
        t = TurnRecord(team="blue", clue="FIRE", count=1)
        assert t.guesses == []

    def test_guesses_are_independent_per_instance(self) -> None:
        """Two TurnRecord instances must not share the same guesses list."""
        t1 = TurnRecord(team="red", clue="A", count=1)
        t2 = TurnRecord(team="blue", clue="B", count=1)
        t1.guesses.append(GuessRecord(word="X", result="correct"))
        assert t2.guesses == []


class TestGameResult:
    def _make_result(self) -> GameResult:
        turn = TurnRecord(team="red", clue="OCEAN", count=2)
        turn.guesses.append(GuessRecord(word="WHALE", result="correct"))
        turn.guesses.append(GuessRecord(word="SHARK", result="opponent"))
        return GameResult(winner="blue", rounds=3, turns=[turn])

    def test_fields(self) -> None:
        r = GameResult(winner="red", rounds=5, turns=[])
        assert r.winner == "red"
        assert r.rounds == 5
        assert r.turns == []

    def test_to_dict_top_level_keys(self) -> None:
        result = self._make_result()
        d = result.to_dict()
        assert set(d.keys()) == {"winner", "rounds", "turns"}

    def test_to_dict_winner(self) -> None:
        assert self._make_result().to_dict()["winner"] == "blue"

    def test_to_dict_rounds(self) -> None:
        assert self._make_result().to_dict()["rounds"] == 3

    def test_to_dict_turns_length(self) -> None:
        turns = self._make_result().to_dict()["turns"]
        assert isinstance(turns, list)
        assert len(turns) == 1

    def test_to_dict_turn_keys(self) -> None:
        turn = self._make_result().to_dict()["turns"][0]
        assert isinstance(turn, dict)
        assert set(turn.keys()) == {"team", "clue", "count", "guesses"}

    def test_to_dict_guess_keys(self) -> None:
        guess = self._make_result().to_dict()["turns"][0]["guesses"][0]
        assert isinstance(guess, dict)
        assert set(guess.keys()) == {"word", "result"}

    def test_to_dict_is_json_serializable(self) -> None:
        """to_dict() output must be round-trippable through json.dumps/loads."""
        result = self._make_result()
        serialized = json.dumps(result.to_dict())
        parsed = json.loads(serialized)
        assert parsed["winner"] == "blue"
        assert parsed["rounds"] == 3

    def test_to_dict_empty_turns(self) -> None:
        r = GameResult(winner="red", rounds=0, turns=[])
        d = r.to_dict()
        assert d["turns"] == []
