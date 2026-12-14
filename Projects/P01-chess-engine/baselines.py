"""Simple opponents to test the engine against."""
import random

import chess

from engine import VALUES


class RandomAgent:
    """Plays a uniformly random legal move. Any engine should beat this every time."""

    def choose_move(self, board):
        return random.choice(list(board.legal_moves))


class GreedyAgent:
    """Takes the most valuable piece it can capture, otherwise plays a random move."""

    def choose_move(self, board):
        moves = list(board.legal_moves)
        random.shuffle(moves)  # break ties randomly
        return max(moves, key=lambda move: captured_value(board, move))


def captured_value(board, move):
    """Value of the piece this move captures, or 0 for a non-capture."""
    # En passant captures a pawn that is not on the destination square.
    if board.is_en_passant(move):
        return VALUES[chess.PAWN]
    piece = board.piece_at(move.to_square)
    return VALUES[piece.piece_type] if piece else 0
