from codenames.core.codenames import Codenames
from codenames.core.team import Team
from codenames.models.exceptions import GameStalledError, InvalidClueError
from codenames.models.result import GameResult, GuessRecord, TurnRecord
from codenames.utils.stemmer import has_board_stem_conflict, stem


class GameEngine:
    """Orchestrates a full Codenames game between two teams."""

    def __init__(
        self,
        codenames: Codenames,
        teams: tuple[Team, Team],
        verbose: bool = False,
        max_turns: int | None = None,
    ) -> None:
        self.codenames = codenames
        self.teams = teams
        self.verbose = verbose
        self.max_turns = max_turns
        self.board: list[str] = list(codenames.board)

    def _remove_from_board(self, word: str) -> None:
        try:
            self.board.remove(word)
        except ValueError:
            pass

    def _classify_guess(self, guess: str, current: Team, opponent: Team) -> str:
        """Return 'correct', 'opponent', 'assassin', or 'civilian'."""
        if guess in current.words:
            return "correct"
        if guess in opponent.words:
            return "opponent"
        if guess in self.codenames.assassins:
            return "assassin"
        return "civilian"

    def _check_clue(self, clue: str) -> None:
        """Raise InvalidClueError if the clue shares a stem with any board word."""
        if has_board_stem_conflict(clue, self.board):
            conflict = next(
                w for w in self.board if stem(w) == stem(clue) or clue.lower() in w.lower()
            )
            raise InvalidClueError(clue, conflict)

    def _run_turn(self, current: Team, opponent: Team) -> tuple[str | None, TurnRecord]:
        """Run a single team's turn. Returns (winner name or None, turn record)."""
        clue, count, guesses = current.play_turn(
            self.board, opponent.words, self.codenames.assassins
        )

        self._check_clue(clue)

        if self.verbose:
            print(f"\n[{current.name.upper()}] Clue: '{clue}' ({count})")

        record = TurnRecord(team=current.name, clue=clue, count=count)

        for guess in guesses:
            result = self._classify_guess(guess, current, opponent)
            self._remove_from_board(guess)
            record.guesses.append(GuessRecord(word=guess, result=result))

            if self.verbose:
                print(f"  Guessed: '{guess}' → {result}")

            if result == "correct":
                current.words.discard(guess)
                if not current.words:
                    return current.name, record
            elif result == "opponent":
                opponent.words.discard(guess)
                if not opponent.words:
                    return opponent.name, record
                break  # end turn
            elif result == "assassin":
                return opponent.name, record  # guessing team loses
            else:  # civilian
                break  # end turn

        return None, record

    def run(self) -> GameResult:
        """Run the game until a team wins. Returns a GameResult."""
        turn = 0
        turn_records: list[TurnRecord] = []
        while True:
            current = self.teams[turn % 2]
            opponent = self.teams[(turn + 1) % 2]

            winner, record = self._run_turn(current, opponent)
            turn_records.append(record)
            if winner is not None:
                return GameResult(winner=winner, rounds=turn + 1, turns=turn_records)

            turn += 1
            if self.max_turns is not None and turn >= self.max_turns:
                raise GameStalledError(self.max_turns)
