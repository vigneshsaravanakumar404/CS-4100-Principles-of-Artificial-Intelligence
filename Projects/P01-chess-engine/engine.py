"""Chess engine: negamax with alpha-beta pruning, iterative deepening, move ordering,
quiescence search, and a transposition table.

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

# The king table above is for the middlegame. In the endgame the king should walk to the center.
KING_END = [
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10, 0, 0, -10, -20, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -30, 0, 0, 0, 0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50]

# Piece values and weights for the extra evaluation terms, in centipawns. These hand-picked
# values are the starting point that the genetic algorithm (ga.py) tunes.
WEIGHTS = {
    "knight": 320,        # piece values (a pawn is fixed at 100 so the scale stays in centipawns)
    "bishop": 330,
    "rook": 500,
    "queen": 900,
    "mobility": 4,        # per square a knight, bishop, rook, or queen attacks
    "doubled_pawn": -15,  # per file with more than one pawn
    "isolated_pawn": -12, # per pawn with no friendly pawn on a neighboring file
    "passed_pawn": 10,    # per rank from its own back rank, for a pawn no enemy pawn can stop
    "king_shield": 10,    # per friendly pawn directly in front of the king (middlegame only)
    "bishop_pair": 30,
}

# Phase goes from 24 (all pieces on the board, middlegame) down to 0 (only kings and pawns).
PHASE = {chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 1, chess.ROOK: 2, chess.QUEEN: 4, chess.KING: 0}

MATE = 100_000
INF = 1_000_000


def passed_mask(square, color):
    """Squares an enemy pawn would need to stand on to stop this pawn."""
    f, r = chess.square_file(square), chess.square_rank(square)
    ahead = range(r + 1, 8) if color == chess.WHITE else range(r - 1, -1, -1)
    mask = 0
    for rr in ahead:
        for ff in (f - 1, f, f + 1):
            if 0 <= ff < 8:
                mask |= chess.BB_SQUARES[chess.square(ff, rr)]
    return mask


PASSED_MASKS = {color: [passed_mask(sq, color) for sq in chess.SQUARES] for color in chess.COLORS}


def table_index(square, color):
    # python-chess numbers a1 as 0, so White's squares are mirrored to match the tables.
    return chess.square_mirror(square) if color == chess.WHITE else square


def side_score(board, color, weights, phase):
    """Everything except king placement and passed pawns, which depend on the game phase."""
    score = 0
    pawns = board.pieces(chess.PAWN, color)
    enemy_pawns = board.pawns & board.occupied_co[not color]
    own = board.occupied_co[color]
    piece_values = (0, 100, weights["knight"], weights["bishop"], weights["rook"], weights["queen"])
    for piece_type in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        for square in board.pieces(piece_type, color):
            score += piece_values[piece_type] + TABLES[piece_type][table_index(square, color)]
            if piece_type != chess.PAWN:
                score += weights["mobility"] * bin(int(board.attacks_mask(square)) & ~own).count("1")
    if len(board.pieces(chess.BISHOP, color)) >= 2:
        score += weights["bishop_pair"]

    files = [0] * 8
    for square in pawns:
        files[chess.square_file(square)] += 1
    passed = 0
    for square in pawns:
        f, r = chess.square_file(square), chess.square_rank(square)
        if files[f] > 1:
            score += weights["doubled_pawn"] / files[f]  # split so each doubled file costs the penalty once
        if (f == 0 or files[f - 1] == 0) and (f == 7 or files[f + 1] == 0):
            score += weights["isolated_pawn"]
        if not PASSED_MASKS[color][square] & enemy_pawns:
            passed += r if color == chess.WHITE else 7 - r

    king = board.king(color)
    shield = 0
    if king is not None:
        step = 8 if color == chess.WHITE else -8
        for f in (-1, 0, 1):
            ff = chess.square_file(king) + f
            front = king + step + f
            if 0 <= ff < 8 and 0 <= front < 64 and front in pawns:
                shield += 1
        mg_king = TABLES[chess.KING][table_index(king, color)] + weights["king_shield"] * shield
        eg_king = KING_END[table_index(king, color)]
        score += (mg_king * phase + eg_king * (24 - phase)) / 24
    # Passed pawns matter more as pieces come off the board.
    score += weights["passed_pawn"] * passed * (1 + (24 - phase) / 12)
    return score


def evaluate(board, weights=WEIGHTS):
    """Material, piece placement, mobility, pawn structure, and king safety, for the side to move.

    The king terms blend a middlegame and an endgame score by how much material is left.
    """
    phase = min(24, sum(PHASE[p.piece_type] for p in board.piece_map().values()))
    score = side_score(board, chess.WHITE, weights, phase) - side_score(board, chess.BLACK, weights, phase)
    return int(score if board.turn == chess.WHITE else -score)


def capture_value(board, move):
    """MVV-LVA: capture the most valuable victim with the least valuable attacker first."""
    if board.is_en_passant(move):
        victim = chess.PAWN
    else:
        piece = board.piece_at(move.to_square)
        if piece is None:
            return 0
        victim = piece.piece_type
    return 10 * VALUES[victim] - VALUES[board.piece_type_at(move.from_square)] + 1


class Timeout(Exception):
    pass


EXACT, LOWER, UPPER = 0, 1, 2


class Engine:
    """Searches deeper and deeper until time runs out.

    Each improvement can be turned off to measure how much it helps.
    prune=False gives plain minimax (and turns off everything that relies on pruning).
    """

    def __init__(self, time_limit=1.0, prune=True, ordering=True, quiescence=True, tt=True,
                 checks=True, weights=WEIGHTS, max_depth=64):
        self.time_limit = time_limit
        self.prune = prune
        self.ordering = ordering and prune
        self.quiescence = quiescence and prune
        self.use_tt = tt and prune
        self.checks = checks and self.quiescence  # also follow checks in the quiescence search
        self.weights = weights
        self.max_depth = max_depth
        self.history = []  # (depth reached, nodes searched, seconds) for each move
        self.killers = {}  # reset at the start of every search, see choose_move

    def choose_move(self, board):
        """Iterative deepening: search depth 1, 2, 3, ... until time runs out, then return the
        best move from the deepest search that finished."""
        self.nodes = 0
        self.table = {}  # position key -> (depth, score, flag, best move)
        self.killers = {}  # depth -> quiet move that caused a cutoff
        start = time.time()
        self.deadline = start + self.time_limit
        best, depth = None, 0
        root = board
        board = board.copy()  # a timeout leaves pushed moves behind, so never search the real board
        try:
            while depth < self.max_depth:
                best = self.search_root(board, depth + 1, best)
                depth += 1
        except Timeout:
            pass  # keep the move from the last depth that finished
        self.history.append((depth, self.nodes, time.time() - start))
        # If not even depth 1 finished, play any legal move. It must come from the real board,
        # since the interrupted search may have left moves pushed on the copy.
        return best or next(iter(root.legal_moves))

    def order(self, board, moves, first=None, depth=None):
        """Sorts moves so the likely best ones come first, which lets alpha-beta prune more.

        Order: `first` (the best move from the previous depth or the transposition table),
        then captures by MVV-LVA plus promotions, then the killer move, then other quiet moves.
        """
        if not self.ordering:
            return list(moves)
        killer = self.killers.get(depth)

        def key(move):
            if move == first:
                return 1_000_000
            score = capture_value(board, move)
            if move.promotion:
                score += VALUES[move.promotion]
            if score == 0 and move == killer:
                score = 50
            return score
        return sorted(moves, key=key, reverse=True)

    def search_root(self, board, depth, previous_best):
        """Scores every move at the root and returns the best one."""
        best_move, alpha = None, -INF
        for move in self.order(board, board.legal_moves, previous_best, depth):
            board.push(move)
            score = -self.negamax(board, depth - 1, -INF, -alpha)
            board.pop()
            if score > alpha:
                alpha, best_move = score, move
        return best_move

    def negamax(self, board, depth, alpha, beta):
        """Alpha-beta search in negamax form: the score is always from the side to move's view,
        so a child's score is negated. alpha is the best score the side to move is already sure
        of, beta the best the opponent is sure of; once alpha >= beta the rest can be skipped."""
        self.nodes += 1
        if self.nodes % 1000 == 0 and time.time() > self.deadline:
            raise Timeout
        if board.is_game_over():
            # Adding depth makes faster mates score higher.
            return -(MATE + depth) if board.is_checkmate() else 0
        if depth == 0:
            return self.qsearch(board, alpha, beta) if self.quiescence else evaluate(board, self.weights)

        alpha_start = alpha
        key = tt_move = None
        if self.use_tt:
            key = board._transposition_key()
            entry = self.table.get(key)
            if entry:
                # A stored score is only reused if it came from a search at least this deep.
                # LOWER/UPPER entries are bounds from searches that were cut off early.
                entry_depth, score, flag, tt_move = entry
                if entry_depth >= depth:
                    if flag == EXACT:
                        return score
                    if flag == LOWER:
                        alpha = max(alpha, score)
                    elif flag == UPPER:
                        beta = min(beta, score)
                    if alpha >= beta:
                        return score

        best, best_move = -INF, None
        for move in self.order(board, board.legal_moves, tt_move, depth):
            board.push(move)
            score = -self.negamax(board, depth - 1, -beta, -alpha)
            board.pop()
            if score > best:
                best, best_move = score, move
            alpha = max(alpha, score)
            if self.prune and alpha >= beta:
                if not board.is_capture(move):
                    self.killers[depth] = move
                break  # the opponent will never allow this line

        if self.use_tt:
            flag = UPPER if best <= alpha_start else LOWER if best >= beta else EXACT
            self.table[key] = (depth, best, flag, best_move)
        return best

    def qsearch(self, board, alpha, beta, ply=0):
        """Keep following captures until the position is quiet, so trades are not cut off halfway.

        With checks on, the first ply also tries moves that give check, and a side in check
        must answer it with any legal move (it cannot "stand pat"), so short mating attacks
        and checks that win material are not missed.
        """
        self.nodes += 1
        if self.nodes % 1000 == 0 and time.time() > self.deadline:
            raise Timeout
        if self.checks and board.is_check():
            # In check: every legal reply is searched, and having none is checkmate.
            best = -MATE
            for move in self.order(board, board.legal_moves):
                board.push(move)
                score = -self.qsearch(board, -beta, -alpha, ply + 1)
                board.pop()
                if score > best:
                    best = score
                if score >= beta:
                    return score
                alpha = max(alpha, score)
            return best
        stand_pat = evaluate(board, self.weights)
        if stand_pat >= beta:
            return stand_pat
        alpha = max(alpha, stand_pat)
        captures = [m for m in board.legal_moves if board.is_capture(m)]
        captures.sort(key=lambda m: capture_value(board, m), reverse=True)
        if self.checks and ply == 0:
            # Quiet checks only at the first ply, otherwise the search can run away.
            captures += [m for m in board.legal_moves
                         if not board.is_capture(m) and board.gives_check(m)]
        for move in captures:
            board.push(move)
            score = -self.qsearch(board, -beta, -alpha, ply + 1)
            board.pop()
            if score >= beta:
                return score
            alpha = max(alpha, score)
        return alpha
