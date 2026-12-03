"""Plays the evolved weights from the genetic algorithm against the hand-picked weights.

100 games: 50 short opening lines, each played once with each side as White, so neither set
of weights gets an easier opening or more games with the first move. Both sides use the
same search and the same time per move; only the evaluation weights differ.
"""
import json
import os
import sys

from engine import WEIGHTS, Engine
from play import elo_difference, match, score_interval

TIME_LIMIT = 0.5

# 50 common opening lines, four half-moves each (ECO codes A to E).
OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6", "e2e4 e7e5 g1f3 g8f6", "e2e4 e7e5 f1c4 g8f6", "e2e4 e7e5 b1c3 g8f6",
    "e2e4 e7e5 f2f4 e5f4", "e2e4 e7e5 d2d4 e5d4", "e2e4 e7e5 g1f3 d7d6", "e2e4 c7c5 g1f3 d7d6",
    "e2e4 c7c5 g1f3 b8c6", "e2e4 c7c5 g1f3 e7e6", "e2e4 c7c5 b1c3 b8c6", "e2e4 c7c5 c2c3 g8f6",
    "e2e4 c7c5 d2d4 c5d4", "e2e4 e7e6 d2d4 d7d5", "e2e4 e7e6 d2d3 d7d5", "e2e4 c7c6 d2d4 d7d5",
    "e2e4 c7c6 b1c3 d7d5", "e2e4 d7d6 d2d4 g8f6", "e2e4 g7g6 d2d4 f8g7", "e2e4 d7d5 e4d5 d8d5",
    "e2e4 g8f6 e4e5 f6d5", "e2e4 b8c6 d2d4 d7d5", "d2d4 d7d5 c2c4 e7e6", "d2d4 d7d5 c2c4 c7c6",
    "d2d4 d7d5 c2c4 d5c4", "d2d4 d7d5 g1f3 g8f6", "d2d4 d7d5 c1f4 g8f6", "d2d4 g8f6 c2c4 e7e6",
    "d2d4 g8f6 c2c4 g7g6", "d2d4 g8f6 c2c4 c7c5", "d2d4 g8f6 g1f3 e7e6", "d2d4 g8f6 c1g5 e7e6",
    "d2d4 f7f5 g2g3 g8f6", "d2d4 e7e6 c2c4 f8b4", "d2d4 d7d5 e2e3 g8f6", "d2d4 g8f6 c2c4 e7e5",
    "c2c4 e7e5 b1c3 g8f6", "c2c4 c7c5 b1c3 b8c6", "c2c4 g8f6 b1c3 e7e6", "c2c4 e7e6 b1c3 d7d5",
    "g1f3 d7d5 g2g3 g8f6", "g1f3 g8f6 c2c4 g7g6", "g1f3 c7c5 c2c4 b8c6", "g2g3 d7d5 f1g2 g8f6",
    "b2b3 e7e5 c1b2 b8c6", "f2f4 d7d5 g1f3 g8f6", "e2e4 e7e5 g1f3 f7f5", "e2e4 b7b6 d2d4 c8b7",
    "d2d4 b8c6 c2c4 e7e5", "b1c3 d7d5 e2e4 d5d4",
]


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/ga_log.json"
    with open(path) as f:
        log = json.load(f)
    # The last generation's best, which ga_test.py saves as "final_weights".
    evolved = log.get("final_weights", log["generations"][-1]["best_weights"])
    games = 2 * len(OPENINGS)
    os.makedirs("checkpoints", exist_ok=True)
    wins, draws, losses, history, opp_history = match(
        Engine(TIME_LIMIT, weights=evolved), Engine(TIME_LIMIT, weights=WEIGHTS), games,
        openings=OPENINGS, checkpoint="checkpoints/match.jsonl")
    score = (wins + draws / 2) / games
    low, high = score_interval(wins, draws, losses)
    print(f"Evolved vs hand-picked weights, {games} games, {TIME_LIMIT} s per move")
    print(f"  {wins}W {draws}D {losses}L for the evolved weights, score {score:.1%} "
          f"(95% interval {low:.1%} to {high:.1%})")
    print(f"  Elo difference {elo_difference(score, games):+.0f} "
          f"(95% interval {elo_difference(low, games):+.0f} to {elo_difference(high, games):+.0f})")
    print("  evolved weights:", {k: round(v, 1) for k, v in evolved.items()})
