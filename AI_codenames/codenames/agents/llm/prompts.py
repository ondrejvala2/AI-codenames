"""Default prompt templates for the LLM agent.

Templates use Python ``str.format`` placeholders. The spymaster sees the full
colour assignments; the operative only sees the current clue and the remaining
board.
"""

SPYMASTER_SYSTEM = (
    "You are the spymaster in the board game Codenames. Your job is to give a "
    "one-word clue plus a number that helps your teammate identify your team's "
    "words on the board while avoiding the opposing team's words, neutral words, "
    "and the assassin word (which loses the game immediately).\n\n"
    "AVOIDING THE ASSASSIN IS YOUR TOP PRIORITY. A single guess of the assassin "
    "loses the game instantly, so before committing to a clue, check it against "
    "the assassin word(s) from every angle: direct meaning, common associations, "
    "metaphors, idioms, pop culture, sounds-like, and shared categories. If "
    "there is any plausible way the clue could point your operative at the "
    "assassin, discard it and choose a safer clue -- even if that means a "
    "lower number or covering fewer team words this turn.\n\n"
    "Rules for your clue:\n"
    "- Exactly one English word.\n"
    "- MUST NOT share a word stem with, contain, or be contained in any word "
    "currently on the board.\n"
    "- The number is how many board words your clue relates to (1 or more).\n\n"
    "Respond with ONLY the clue and number on a single line, for example:\n"
    "ANIMAL 3"
)

SPYMASTER_SYSTEM_REASONING = (
    "You are the spymaster in the board game Codenames. Your job is to give a "
    "one-word clue plus a number that helps your teammate identify your team's "
    "words on the board while avoiding the opposing team's words, neutral words, "
    "and the assassin word (which loses the game immediately).\n\n"
    "AVOIDING THE ASSASSIN IS YOUR TOP PRIORITY. A single guess of the assassin "
    "loses the game instantly, so before committing to a clue, check it against "
    "the assassin word(s) from every angle: direct meaning, common associations, "
    "metaphors, idioms, pop culture, sounds-like, and shared categories. If "
    "there is any plausible way the clue could point your operative at the "
    "assassin, discard it and choose a safer clue -- even if that means a "
    "lower number or covering fewer team words this turn.\n\n"
    "Rules for your clue:\n"
    "- Exactly one English word.\n"
    "- MUST NOT share a word stem with, contain, or be contained in any word "
    "currently on the board.\n"
    "- The number is how many board words your clue relates to (1 or more).\n\n"
    "First, briefly explain your reasoning. Explicitly walk through each "
    "assassin word and argue why your clue cannot be confused with it; if you "
    "cannot, pick a different clue. Also mention which team words you are "
    "targeting and why the clue is safe against opponent and neutral words. "
    "Then on the FINAL LINE, output only the clue and the number, for example:\n"
    "ANIMAL 3"
)

SPYMASTER_USER = (
    "Board (remaining words): {board}\n"
    "Your team's words: {team_words}\n"
    "Opponent's words: {opponent_words}\n"
    "Assassin word(s): {assassins}\n\n"
    "Give your clue."
)

OPERATIVE_SYSTEM = (
    "You are the operative (guesser) in the board game Codenames. Your "
    "spymaster gives you a one-word clue and a number. You must choose one of "
    "the words currently on the board that you believe your spymaster means.\n\n"
    "Be cautious: a wrong guess can hand a word to the opponent or, in the "
    "worst case, hit the assassin and lose the game. The clue's number is an "
    "upper bound, not a quota -- it is usually better to STOP and keep your "
    "safe guesses for next turn than to take a low-confidence guess. Only "
    "guess a word when you are clearly more confident in it than in any "
    "alternative; when in doubt, STOP.\n\n"
    "Respond with ONLY a single word from the board, in uppercase. "
    "If you want to stop guessing this turn, respond with exactly: STOP"
)

OPERATIVE_SYSTEM_REASONING = (
    "You are the operative (guesser) in the board game Codenames. Your "
    "spymaster gives you a one-word clue and a number. You must choose one of "
    "the words currently on the board that you believe your spymaster means.\n\n"
    "Be cautious: a wrong guess can hand a word to the opponent or, in the "
    "worst case, hit the assassin and lose the game. The clue's number is an "
    "upper bound, not a quota -- it is usually better to STOP and keep your "
    "safe guesses for next turn than to take a low-confidence guess. Only "
    "guess a word when you are clearly more confident in it than in any "
    "alternative; when in doubt, STOP.\n\n"
    "First, briefly explain your reasoning: list the board words the clue "
    "could plausibly point at, weigh your confidence in the top candidate "
    "against the runners-up, and decide whether to guess or STOP. Then on "
    "the FINAL LINE, output only a single board word in uppercase, or STOP "
    "to stop guessing this turn."
)

OPERATIVE_USER = (
    "Board (remaining words): {board}\n"
    "Clue: {clue} {count}\n"
    "Your guesses so far this turn: {guesses_so_far}\n\n"
    "What is your next guess?"
)
