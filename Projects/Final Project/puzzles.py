"""Measures how many of the 300 "Win At Chess" tactics puzzles the engine solves.

A puzzle counts as solved if the engine's move is one of the listed best moves.
Source: data/wac.epd (the standard WAC test suite by Fred Reinfeld).
"""
import sys
from multiprocessing import Pool

import chess

from engine import Engine

TIME_LIMIT = 1.0


def load_puzzles(path="data/wac.epd"):
    puzzles = []
    with open(path) as f:
        for line in f:
            if line.strip():
                board, ops = chess.Board.from_epd(line)
                puzzles.append((board.fen(), [m.uci() for m in ops["bm"]], ops.get("id", "")))
    return puzzles


def solve(args):
    fen, best_moves, options = args
    engine = Engine(TIME_LIMIT, **options)
    move = engine.choose_move(chess.Board(fen))
    return move.uci() in best_moves, engine.history[0][0]


def run(options, puzzles):
    with Pool() as pool:
        results = pool.map(solve, [(fen, best, options) for fen, best, _ in puzzles])
    solved = sum(r[0] for r in results)
    depth = sum(r[1] for r in results) / len(results)
    return solved, depth


if __name__ == "__main__":
    puzzles = load_puzzles()
    versions = {"Full engine": {}, "No quiescence search": {"quiescence": False}}
    if len(sys.argv) > 1 and sys.argv[1] == "--full-only":
        versions = {"Full engine": {}}
    for name, options in versions.items():
        solved, depth = run(options, puzzles)
        print(f"{name}: solved {solved}/{len(puzzles)} ({100 * solved / len(puzzles):.0f}%) "
              f"at {TIME_LIMIT} s per puzzle, avg depth {depth:.1f}", flush=True)
