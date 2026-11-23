"""Plays the engine against each baseline and prints the results."""
from multiprocessing import Pool

import chess

from baselines import GreedyAgent, RandomAgent
from engine import Engine

GAMES = 10        # games per opponent, colors alternate
TIME_LIMIT = 0.5  # seconds per move for the search engines
MAX_MOVES = 150   # games longer than this count as draws

# Short opening lines so engine-vs-engine games are not all identical.
OPENINGS = ["", "e2e4 e7e5", "d2d4 d7d5", "e2e4 c7c5", "c2c4 e7e5",
            "d2d4 g8f6", "e2e4 e7e6", "g1f3 d7d5", "e2e4 c7c6", "d2d4 f7f5"]


def play_game(white, black, opening=""):
    board = chess.Board()
    for move in opening.split():
        board.push_uci(move)
    while not board.is_game_over() and board.fullmove_number <= MAX_MOVES:
        agent = white if board.turn == chess.WHITE else black
        board.push(agent.choose_move(board))
    return board.result()  # "1-0", "0-1", "1/2-1/2", or "*" if stopped at MAX_MOVES


def play_one(args):
    """Plays game number `game` and returns the result from the engine's side plus its search stats."""
    engine, opponent, game = args
    engine_white = game % 2 == 0
    opening = OPENINGS[(game // 2) % len(OPENINGS)]  # each opening is played once with each color
    result = play_game(engine, opponent, opening) if engine_white else play_game(opponent, engine, opening)
    if hasattr(opponent, "close"):
        opponent.close()  # shuts down outside programs such as Stockfish
    if result == ("1-0" if engine_white else "0-1"):
        outcome = "W"
    elif result in ("1-0", "0-1"):
        outcome = "L"
    else:
        outcome = "D"
    return outcome, engine.history, getattr(opponent, "history", [])


def match(engine, opponent, games=GAMES, parallel=True):
    """Returns (wins, draws, losses, engine search history, opponent search history)."""
    jobs = [(engine, opponent, g) for g in range(games)]
    if parallel:
        with Pool() as pool:
            results = pool.map(play_one, jobs)
    else:
        results = [play_one(job) for job in jobs]
    outcomes = [r[0] for r in results]
    engine_history = [h for r in results for h in r[1]]
    opponent_history = [h for r in results for h in r[2]]
    return (outcomes.count("W"), outcomes.count("D"), outcomes.count("L"),
            engine_history, opponent_history)


def search_stats(history):
    depth = sum(h[0] for h in history) / len(history)
    nodes_per_sec = sum(h[1] for h in history) / sum(h[2] for h in history)
    return depth, nodes_per_sec


if __name__ == "__main__":
    opponents = {"Random": RandomAgent(), "Greedy": GreedyAgent(),
                 "Minimax": Engine(TIME_LIMIT, prune=False)}
    for name, opponent in opponents.items():
        wins, draws, losses, history, opp_history = match(Engine(TIME_LIMIT), opponent)
        depth, nps = search_stats(history)
        print(f"Engine vs {name}: {wins}W {draws}D {losses}L, "
              f"avg depth {depth:.1f}, {nps:,.0f} nodes/sec")
        if opp_history:
            depth, nps = search_stats(opp_history)
            print(f"  {name} itself: avg depth {depth:.1f}, {nps:,.0f} nodes/sec")
