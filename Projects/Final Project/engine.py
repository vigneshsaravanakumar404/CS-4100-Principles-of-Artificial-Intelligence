"""Chess engine: negamax search with alpha-beta pruning and iterative deepening.

python-chess is only used for the rules (board state, legal moves, game over).
"""
import time

import chess

# Piece values in centipawns.
VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
          chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}

# Piece-square tables from White's point of view, row 1 is rank 8 and row 8 is rank 1.
# Values come from Tomasz Michniewski's "Simplified Evaluation Function" (Chess Programming Wiki).
TABLES = {
    chess.PAWN: [
        0, 0, 0, 0, 0, 0, 0, 0,
        50, 50, 50, 50, 50, 50, 50, 50,
        10, 10, 20, 30, 30, 20, 10, 10,
        5, 5, 10, 25, 25, 10, 5, 5,
        0, 0, 0, 20, 20, 0, 0, 0,
        5, -5, -10, 0, 0, -10, -5, 5,
        5, 10, 10, -20, -20, 10, 10, 5,
        0, 0, 0, 0, 0, 0, 0, 0],
    chess.KNIGHT: [
        -50, -40, -30, -30, -30, -30, -40, -50,
        -40, -20, 0, 0, 0, 0, -20, -40,
        -30, 0, 10, 15, 15, 10, 0, -30,
        -30, 5, 15, 20, 20, 15, 5, -30,
        -30, 0, 15, 20, 20, 15, 0, -30,
        -30, 5, 10, 15, 15, 10, 5, -30,
        -40, -20, 0, 5, 5, 0, -20, -40,
        -50, -40, -30, -30, -30, -30, -40, -50],
    chess.BISHOP: [
        -20, -10, -10, -10, -10, -10, -10, -20,
        -10, 0, 0, 0, 0, 0, 0, -10,
        -10, 0, 5, 10, 10, 5, 0, -10,
        -10, 5, 5, 10, 10, 5, 5, -10,
        -10, 0, 10, 10, 10, 10, 0, -10,
        -10, 10, 10, 10, 10, 10, 10, -10,
        -10, 5, 0, 0, 0, 0, 5, -10,
        -20, -10, -10, -10, -10, -10, -10, -20],
    chess.ROOK: [
        0, 0, 0, 0, 0, 0, 0, 0,
        5, 10, 10, 10, 10, 10, 10, 5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        0, 0, 0, 5, 5, 0, 0, 0],
    chess.QUEEN: [
        -20, -10, -10, -5, -5, -10, -10, -20,
        -10, 0, 0, 0, 0, 0, 0, -10,
        -10, 0, 5, 5, 5, 5, 0, -10,
        -5, 0, 5, 5, 5, 5, 0, -5,
        0, 0, 5, 5, 5, 5, 0, -5,
        -10, 5, 5, 5, 5, 5, 0, -10,
        -10, 0, 5, 0, 0, 0, 0, -10,
        -20, -10, -10, -5, -5, -10, -10, -20],
    chess.KING: [
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -20, -30, -30, -40, -40, -30, -30, -20,
        -10, -20, -20, -20, -20, -20, -20, -10,
        20, 20, 0, 0, 0, 0, 20, 20,
        20, 30, 10, 0, 0, 10, 30, 20],
}

MATE = 100_000
INF = 1_000_000


def evaluate(board):
    """Material plus piece placement, scored for the side to move."""
    score = 0
    for square, piece in board.piece_map().items():
        # python-chess numbers a1 as 0, so White's squares are mirrored to match the tables.
        index = chess.square_mirror(square) if piece.color == chess.WHITE else square
        value = VALUES[piece.piece_type] + TABLES[piece.piece_type][index]
        score += value if piece.color == chess.WHITE else -value
    return score if board.turn == chess.WHITE else -score


class Timeout(Exception):
    pass


class Engine:
    """Searches deeper and deeper until time runs out. prune=False gives plain minimax."""

    def __init__(self, time_limit=1.0, prune=True):
        self.time_limit = time_limit
        self.prune = prune
        self.history = []  # (depth reached, nodes searched, seconds) for each move

    def choose_move(self, board):
        self.nodes = 0
        start = time.time()
        self.deadline = start + self.time_limit
        best, depth = None, 0
        board = board.copy()  # a timeout leaves pushed moves behind, so never search the real board
        try:
            while True:
                best = self.search_root(board, depth + 1)
                depth += 1
        except Timeout:
            pass  # keep the move from the last depth that finished
        self.history.append((depth, self.nodes, time.time() - start))
        return best or next(iter(board.legal_moves))

    def search_root(self, board, depth):
        best_move, alpha = None, -INF
        for move in board.legal_moves:
            board.push(move)
            score = -self.negamax(board, depth - 1, -INF, -alpha)
            board.pop()
            if score > alpha:
                alpha, best_move = score, move
        return best_move

    def negamax(self, board, depth, alpha, beta):
        self.nodes += 1
        if self.nodes % 1000 == 0 and time.time() > self.deadline:
            raise Timeout
        if board.is_game_over():
            # Adding depth makes faster mates score higher.
            return -(MATE + depth) if board.is_checkmate() else 0
        if depth == 0:
            return evaluate(board)
        best = -INF
        for move in board.legal_moves:
            board.push(move)
            score = -self.negamax(board, depth - 1, -beta, -alpha)
            board.pop()
            best = max(best, score)
            alpha = max(alpha, score)
            if self.prune and alpha >= beta:
                break  # the opponent will never allow this line
        return best
