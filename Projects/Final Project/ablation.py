"""Turns off one search improvement at a time to measure how much each one helps.

Part 1 searches a set of test positions to a fixed depth and counts positions searched.
Part 2 plays the full engine against each weakened version with the same time per move.
"""
import time

import chess

from engine import Engine
from play import match, search_stats

DEPTH = 4
TIME_LIMIT = 0.3
CAP = 30  # seconds per position in part 1; a version that hits this did not reach DEPTH
GAMES = 10

# Standard test positions: the start, two busy middlegames, and an endgame.
POSITIONS = [
    chess.STARTING_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 8",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
]

VERSIONS = {
    "Full engine": {},
    "No move ordering": {"ordering": False},
    "No transposition table": {"tt": False},
    "No quiescence search": {"quiescence": False},
    "Plain alpha-beta": {"ordering": False, "tt": False, "quiescence": False},
}


def fixed_depth(options):
    """Returns positions searched, seconds, and how many test positions reached DEPTH within CAP."""
    engine = Engine(time_limit=CAP, max_depth=DEPTH, **options)
    start = time.time()
    for fen in POSITIONS:
        engine.choose_move(chess.Board(fen))
    finished = sum(h[0] == DEPTH for h in engine.history)
    return sum(h[1] for h in engine.history), time.time() - start, finished


if __name__ == "__main__":
    print(f"Part 1: search {len(POSITIONS)} positions to depth {DEPTH}")
    for name, options in VERSIONS.items():
        nodes, seconds, finished = fixed_depth(options)
        print(f"  {name:24s} {nodes:>9,} positions  {seconds:6.1f} s  "
              f"reached depth {DEPTH} in {finished}/{len(POSITIONS)}")

    print(f"\nPart 2: full engine vs each version, {GAMES} games, {TIME_LIMIT} s per move")
    for name, options in VERSIONS.items():
        if not options:
            continue
        wins, draws, losses, history, opp_history = match(
            Engine(TIME_LIMIT), Engine(TIME_LIMIT, **options), GAMES)
        depth, _ = search_stats(history)
        opp_depth, _ = search_stats(opp_history)
        print(f"  vs {name:24s} {wins}W {draws}D {losses}L  "
              f"(full depth {depth:.1f}, theirs {opp_depth:.1f})")
