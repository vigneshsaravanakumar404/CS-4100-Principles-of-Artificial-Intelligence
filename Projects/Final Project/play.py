"""Plays the engine against each baseline and prints the results."""
import chess

from baselines import GreedyAgent, RandomAgent
from engine import Engine

GAMES = 10        # games per opponent, colors alternate
TIME_LIMIT = 0.5  # seconds per move for the search engines
MAX_MOVES = 150   # games longer than this count as draws


def play_game(white, black):
    board = chess.Board()
    while not board.is_game_over() and board.fullmove_number <= MAX_MOVES:
        agent = white if board.turn == chess.WHITE else black
        board.push(agent.choose_move(board))
    return board.result()  # "1-0", "0-1", "1/2-1/2", or "*" if stopped at MAX_MOVES


def match(engine, opponent):
    wins = draws = losses = 0
    for game in range(GAMES):
        engine_white = game % 2 == 0
        result = play_game(engine, opponent) if engine_white else play_game(opponent, engine)
        if result == ("1-0" if engine_white else "0-1"):
            wins += 1
        elif result in ("1-0", "0-1"):
            losses += 1
        else:
            draws += 1
    return wins, draws, losses


def search_stats(engine):
    moves = len(engine.history)
    depth = sum(h[0] for h in engine.history) / moves
    nodes_per_sec = sum(h[1] for h in engine.history) / sum(h[2] for h in engine.history)
    return depth, nodes_per_sec


if __name__ == "__main__":
    opponents = {"Random": RandomAgent(), "Greedy": GreedyAgent(),
                 "Minimax": Engine(TIME_LIMIT, prune=False)}
    for name, opponent in opponents.items():
        engine = Engine(TIME_LIMIT)
        wins, draws, losses = match(engine, opponent)
        depth, nps = search_stats(engine)
        print(f"Alpha-beta vs {name}: {wins}W {draws}D {losses}L, "
              f"avg depth {depth:.1f}, {nps:,.0f} nodes/sec")
        if name == "Minimax":
            depth, nps = search_stats(opponent)
            print(f"  Minimax itself: avg depth {depth:.1f}, {nps:,.0f} nodes/sec")
