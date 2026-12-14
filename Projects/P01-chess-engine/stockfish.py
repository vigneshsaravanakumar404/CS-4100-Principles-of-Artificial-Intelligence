"""Plays the engine against Stockfish at its weakest settings to estimate a rating.

Stockfish is only an opponent here, never part of the engine. Games are played one at a time
because Stockfish sometimes answered for the wrong position when run inside worker processes.
UCI_Elo 1320 is the lowest rating Stockfish 16 can be limited to. Skill Level 0 is weaker
still but has no official rating, so it is only used to compare.
"""
import shutil
import sys

import chess
import chess.engine

from engine import Engine
from play import elo_difference, match, score_interval, search_stats

GAMES = 40  # per opponent
TIME_LIMIT = 0.5
# Path to the Stockfish program. On Windows, download it from stockfishchess.org and either
# add it to the PATH or put its full path here.
STOCKFISH = shutil.which("stockfish") or "/usr/games/stockfish"


class StockfishAgent:
    """Starts Stockfish lazily so the agent can be sent to worker processes."""

    def __init__(self, options, time_limit=0.1):
        self.options = options
        self.time_limit = time_limit
        self.process = None

    def choose_move(self, board):
        errors = []
        for _ in range(3):
            if self.process is None:
                self.process = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
                self.process.configure(self.options)
            try:
                return self.process.play(board, chess.engine.Limit(time=self.time_limit)).move
            except chess.engine.EngineError as error:
                # Rarely Stockfish replies to the previous position; restart it and ask again.
                errors.append(str(error))
                self.process.close()
                self.process = None
        raise RuntimeError(f"Stockfish failed three times in a row at {board.fen()}: {errors}")

    def close(self):
        if self.process is not None:
            self.process.quit()
            self.process = None

    def __getstate__(self):
        return {"options": self.options, "time_limit": self.time_limit, "process": None}


def combined_rating(results):
    """One rating estimate from matches against several rated opponents.

    results is a list of (opponent rating, wins, draws, losses). Finds the rating R at which
    the Elo formula's expected total score equals the actual total score, by bisection.
    """
    def surplus(rating):
        return sum((w + d + l) / (1 + 10 ** ((opp - rating) / 400)) - (w + d / 2)
                   for opp, w, d, l in results)
    low, high = 0.0, 4000.0
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if surplus(mid) < 0 else (low, mid)
    return low


if __name__ == "__main__":
    games = int(sys.argv[1]) if len(sys.argv) > 1 else GAMES
    opponents = {
        "Skill Level 0": ({"Skill Level": 0}, None),
        "UCI_Elo 1320": ({"UCI_LimitStrength": True, "UCI_Elo": 1320}, 1320),
        "UCI_Elo 1500": ({"UCI_LimitStrength": True, "UCI_Elo": 1500}, 1500),
    }
    print(f"{games} games per opponent, engine {TIME_LIMIT} s per move, Stockfish 0.1 s per move", flush=True)
    if len(sys.argv) > 2:  # optional list of opponents to play, e.g. "UCI_Elo 1320"
        opponents = {name: opponents[name] for name in sys.argv[2:]}
    rated = []  # (opponent rating, wins, draws, losses) for the combined estimate
    for name, (options, rating) in opponents.items():
        wins, draws, losses, history, _ = match(Engine(TIME_LIMIT), StockfishAgent(options), games, parallel=False)
        played = wins + draws + losses  # games where Stockfish kept failing are left out
        depth, _ = search_stats(history)
        score = (wins + draws / 2) / played
        line = f"Engine vs Stockfish {name}: {wins}W {draws}D {losses}L, score {score:.0%}, avg depth {depth:.1f}"
        if rating:
            low, high = score_interval(wins, draws, losses)
            line += (f", estimated rating {rating + elo_difference(score, played):.0f} "
                     f"(95% interval {rating + elo_difference(low, played):.0f} to "
                     f"{rating + elo_difference(high, played):.0f})")
            rated.append((rating, wins, draws, losses))
        if played < games:
            line += f", {games - played} games left out"
        print(line, flush=True)
    if len(rated) > 1:
        print(f"Combined estimate from all rated games: {combined_rating(rated):.0f}")
