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
STOCKFISH = shutil.which("stockfish") or "/usr/games/stockfish"


class StockfishAgent:
    """Starts Stockfish lazily so the agent can be sent to worker processes."""

    def __init__(self, options, time_limit=0.1):
        self.options = options
        self.time_limit = time_limit
        self.process = None

    def choose_move(self, board):
        for _ in range(3):
            if self.process is None:
                self.process = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
                self.process.configure(self.options)
            try:
                return self.process.play(board, chess.engine.Limit(time=self.time_limit)).move
            except chess.engine.EngineError:
                # Rarely Stockfish replies to the previous position; restart it and ask again.
                self.process.close()
                self.process = None
        raise RuntimeError("Stockfish failed three times in a row")

    def close(self):
        if self.process is not None:
            self.process.quit()
            self.process = None

    def __getstate__(self):
        return {"options": self.options, "time_limit": self.time_limit, "process": None}


if __name__ == "__main__":
    games = int(sys.argv[1]) if len(sys.argv) > 1 else GAMES
    opponents = {
        "Skill Level 0": ({"Skill Level": 0}, None),
        "UCI_Elo 1320": ({"UCI_LimitStrength": True, "UCI_Elo": 1320}, 1320),
        "UCI_Elo 1500": ({"UCI_LimitStrength": True, "UCI_Elo": 1500}, 1500),
    }
    print(f"{games} games per opponent, engine {TIME_LIMIT} s per move, Stockfish 0.1 s per move", flush=True)
    for name, (options, rating) in opponents.items():
        wins, draws, losses, history, _ = match(Engine(TIME_LIMIT), StockfishAgent(options), games, parallel=False)
        score = (wins + draws / 2) / games
        depth, _ = search_stats(history)
        line = f"Engine vs Stockfish {name}: {wins}W {draws}D {losses}L, score {score:.0%}, avg depth {depth:.1f}"
        if rating:
            low, high = score_interval(wins, draws, losses)
            line += (f", estimated rating {rating + elo_difference(score, games):.0f} "
                     f"(95% interval {rating + elo_difference(low, games):.0f} to "
                     f"{rating + elo_difference(high, games):.0f})")
        print(line, flush=True)
