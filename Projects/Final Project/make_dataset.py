"""Builds the genetic algorithm's training set from Magnus Carlsen's games.

Each line of the output is a position and the move Carlsen played there. Positions from the
first 10 moves are skipped since those are memorized openings, not judgment.
Source: Carlsen.pgn from pgnmentor.com/players/Carlsen.zip.
"""
import random
import sys

import chess.pgn

POSITIONS = 3000
SKIP_MOVES = 10

if __name__ == "__main__":
    pgn_path, out_path = sys.argv[1], sys.argv[2]
    samples = []
    with open(pgn_path, encoding="latin-1") as pgn:
        while (game := chess.pgn.read_game(pgn)) is not None:
            carlsen = chess.WHITE if "Carlsen" in game.headers.get("White", "") else chess.BLACK
            board = game.board()
            for move in game.mainline_moves():
                if board.turn == carlsen and board.fullmove_number > SKIP_MOVES:
                    samples.append(f"{board.fen()},{move.uci()}")
                board.push(move)
    random.seed(0)
    random.shuffle(samples)
    with open(out_path, "w") as out:
        out.write("\n".join(samples[:POSITIONS]) + "\n")
    print(f"{len(samples):,} positions found, kept {min(POSITIONS, len(samples)):,}")
