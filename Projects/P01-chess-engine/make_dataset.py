"""Builds the genetic algorithm's training set from Magnus Carlsen's games.

Each line of the output is a position and the move Carlsen played there. Positions from the
first 10 moves are skipped since those are memorized openings, not judgment.
Source: Carlsen.pgn from pgnmentor.com/players/Carlsen.zip. The PGN file itself is not
included to keep the submission small; the finished data/carlsen_positions.csv is.

Usage: python make_dataset.py Carlsen.pgn data/carlsen_positions.csv
"""
import random
import sys

import chess.pgn

POSITIONS = 3000  # positions kept after shuffling
SKIP_MOVES = 10   # skip the opening, which players play from memory

if __name__ == "__main__":
    pgn_path, out_path = sys.argv[1], sys.argv[2]
    samples = []
    with open(pgn_path, encoding="latin-1") as pgn:
        while (game := chess.pgn.read_game(pgn)) is not None:
            # Only Carlsen's own moves are used, so find which color he had in this game.
            carlsen = chess.WHITE if "Carlsen" in game.headers.get("White", "") else chess.BLACK
            board = game.board()
            for move in game.mainline_moves():
                if board.turn == carlsen and board.fullmove_number > SKIP_MOVES:
                    samples.append(f"{board.fen()},{move.uci()}")  # position, move he chose
                board.push(move)
    # Shuffle with a fixed seed so positions come from many games and the file is reproducible.
    random.seed(0)
    random.shuffle(samples)
    with open(out_path, "w") as out:
        out.write("\n".join(samples[:POSITIONS]) + "\n")
    print(f"{len(samples):,} positions found, kept {min(POSITIONS, len(samples)):,}")
