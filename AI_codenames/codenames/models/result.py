from dataclasses import dataclass, field


@dataclass
class GuessRecord:
    """A single guess made by an operative during a turn."""

    word: str
    result: str  # "correct" | "opponent" | "civilian" | "assassin"


@dataclass
class TurnRecord:
    """All actions taken by one team during their turn."""

    team: str
    clue: str
    count: int
    guesses: list[GuessRecord] = field(default_factory=list)


@dataclass
class GameResult:
    """Complete record of a finished Codenames game."""

    winner: str
    rounds: int
    turns: list[TurnRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """Serialise to a JSON-compatible dictionary."""
        return {
            "winner": self.winner,
            "rounds": self.rounds,
            "turns": [
                {
                    "team": t.team,
                    "clue": t.clue,
                    "count": t.count,
                    "guesses": [{"word": g.word, "result": g.result} for g in t.guesses],
                }
                for t in self.turns
            ],
        }
