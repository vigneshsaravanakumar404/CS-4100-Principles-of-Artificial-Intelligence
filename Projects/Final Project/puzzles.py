"""Measures how many of the 300 "Win At Chess" tactics puzzles the engine solves.

A puzzle counts as solved if the engine's move is one of the listed best moves. Puzzles are
also grouped by what kind of move the solution is (a capture, a quiet check, or a quiet move),
to show which kinds of tactics each version of the engine finds.
Source: data/wac.epd (the standard WAC test suite, from Fred Reinfeld's "Win at Chess").
"""
import os
from multiprocessing import Pool

import chess

from engine import Engine

# (name, engine options, seconds per puzzle)
RUNS = [
    ("Full engine", {}, 0.5),
    ("Full engine", {}, 1.0),
    ("Full engine", {}, 3.0),
    ("No checks in quiescence", {"checks": False}, 1.0),
    ("No quiescence search", {"quiescence": False}, 1.0),
]
KINDS = ("capture", "check", "quiet")
# Worker processes; all cores by default. Set the WORKERS environment variable to use fewer.
WORKERS = int(os.environ.get("WORKERS", 0)) or None


def load_puzzles(path="data/wac.epd"):
    """Returns (FEN, list of best moves in UCI, puzzle id, kind of solution move) per puzzle."""
    puzzles = []
    with open(path) as f:
        for line in f:
            if line.strip():
                board, ops = chess.Board.from_epd(line)
                first = ops["bm"][0]
                if board.is_capture(first):
                    kind = "capture"
                elif board.gives_check(first):
                    kind = "check"
                else:
                    kind = "quiet"
                puzzles.append((board.fen(), [m.uci() for m in ops["bm"]], ops.get("id", ""), kind))
    return puzzles


def solve(args):
    """Runs one puzzle and returns (solved, depth reached)."""
    fen, best_moves, options, time_limit = args
    engine = Engine(time_limit, **options)
    move = engine.choose_move(chess.Board(fen))
    return move.uci() in best_moves, engine.history[0][0]


def run(options, puzzles, time_limit=1.0):
    """Returns (number solved, average depth, solved count for each kind of solution move)."""
    with Pool(WORKERS) as pool:
        results = pool.map(solve, [(fen, best, options, time_limit) for fen, best, _, _ in puzzles])
    solved = sum(r[0] for r in results)
    depth = sum(r[1] for r in results) / len(results)
    by_kind = {k: sum(r[0] for r, p in zip(results, puzzles) if p[3] == k) for k in KINDS}
    return solved, depth, by_kind


if __name__ == "__main__":
    puzzles = load_puzzles()
    totals = {k: sum(p[3] == k for p in puzzles) for k in KINDS}
    print("Solution move types: " + ", ".join(f"{totals[k]} {k}" for k in KINDS), flush=True)
    for name, options, time_limit in RUNS:
        solved, depth, by_kind = run(options, puzzles, time_limit)
        kinds = ", ".join(f"{k} {by_kind[k]}/{totals[k]}" for k in KINDS)
        print(f"{name}: solved {solved}/{len(puzzles)} ({100 * solved / len(puzzles):.0f}%) "
              f"at {time_limit} s per puzzle, avg depth {depth:.1f}  [{kinds}]", flush=True)
