"""Plays the engine against each baseline and prints the results."""
import json
import math
import os
from multiprocessing import Pool

import chess

from baselines import GreedyAgent, RandomAgent
from engine import Engine

GAMES = 20        # games per opponent: each of the 10 openings once with each color
TIME_LIMIT = 0.5  # seconds per move for the search engines
# Worker processes; all cores by default. Set the WORKERS environment variable to use fewer.
WORKERS = int(os.environ.get("WORKERS", 0)) or None
MAX_MOVES = 150   # games longer than this count as draws

# Short opening lines so engine-vs-engine games are not all identical.
OPENINGS = ["", "e2e4 e7e5", "d2d4 d7d5", "e2e4 c7c5", "c2c4 e7e5",
            "d2d4 g8f6", "e2e4 e7e6", "g1f3 d7d5", "e2e4 c7c6", "d2d4 f7f5"]


def play_game(white, black, opening=""):
    """Plays one game from the given opening moves and returns the result string."""
    board = chess.Board()
    for move in opening.split():
        board.push_uci(move)
    while not board.is_game_over() and board.fullmove_number <= MAX_MOVES:
        agent = white if board.turn == chess.WHITE else black
        board.push(agent.choose_move(board))
    return board.result()  # "1-0", "0-1", "1/2-1/2", or "*" if stopped at MAX_MOVES


def play_one(args):
    """Plays game number `game` and returns the result from the engine's side plus its search stats."""
    engine, opponent, game, openings = args
    engine_white = game % 2 == 0
    opening = openings[(game // 2) % len(openings)]  # each opening is played once with each color
    try:
        result = play_game(engine, opponent, opening) if engine_white else play_game(opponent, engine, opening)
    except RuntimeError as error:
        # An outside opponent (Stockfish) stopped answering. The game is left out of the
        # match rather than counted, and the reason is printed so it can be checked.
        print(f"  game {game} left out: {error}", flush=True)
        result = None
    if hasattr(opponent, "close"):
        opponent.close()  # shuts down outside programs such as Stockfish
    if result is None:
        outcome = "X"
    elif result == ("1-0" if engine_white else "0-1"):
        outcome = "W"
    elif result in ("1-0", "0-1"):
        outcome = "L"
    else:
        outcome = "D"
    return outcome, engine.history, getattr(opponent, "history", [])


def match(engine, opponent, games=GAMES, parallel=True, openings=OPENINGS, checkpoint=None):
    """Returns (wins, draws, losses, engine search history, opponent search history).

    If `checkpoint` is a file path, each finished game is appended to it, and games already
    in the file are not played again. This lets a long match resume after a crash.
    """
    done = {}
    if checkpoint and os.path.exists(checkpoint):
        with open(checkpoint) as f:
            for line in f:
                record = json.loads(line)
                done[record["game"]] = (record["outcome"], record["history"], record["opp_history"])
    jobs = [(engine, opponent, g, openings) for g in range(games) if g not in done]
    results = dict(done)

    def save(game, result):
        results[game] = result
        if checkpoint:
            with open(checkpoint, "a") as f:
                f.write(json.dumps({"game": game, "outcome": result[0], "history": result[1],
                                    "opp_history": result[2]}) + "\n")

    if parallel and jobs:
        # Each game runs in its own process. Both players in a game share that process, so
        # neither side gets more CPU time than the other.
        with Pool(WORKERS) as pool:
            for game, result in pool.imap_unordered(play_numbered, jobs):
                save(game, result)
    else:
        for job in jobs:
            save(job[2], play_one(job))
    ordered = [results[g] for g in range(games)]
    outcomes = [r[0] for r in ordered]
    engine_history = [h for r in ordered for h in r[1]]
    opponent_history = [h for r in ordered for h in r[2]]
    return (outcomes.count("W"), outcomes.count("D"), outcomes.count("L"),
            engine_history, opponent_history)


def play_numbered(job):
    """play_one, but also returns the game number, for results that arrive out of order."""
    return job[2], play_one(job)


def search_stats(history):
    """Average depth reached and positions searched per second over all moves in a match."""
    depth = sum(h[0] for h in history) / len(history)
    nodes_per_sec = sum(h[1] for h in history) / sum(h[2] for h in history)
    return depth, nodes_per_sec


def score_interval(wins, draws, losses):
    """95% confidence interval for the match score, using the normal approximation."""
    games = wins + draws + losses
    score = (wins + draws / 2) / games
    # Each game is worth 1, 0.5, or 0; this is the variance of those per-game values.
    variance = (wins * (1 - score) ** 2 + draws * (0.5 - score) ** 2 + losses * score ** 2) / games
    margin = 1.96 * math.sqrt(variance / games)
    return max(0.0, score - margin), min(1.0, score + margin)


def elo_difference(score, games):
    """Rating gap implied by a match score between 0 and 1 (the standard logistic Elo formula)."""
    score = min(max(score, 0.5 / games), 1 - 0.5 / games)  # avoid infinity for 0% or 100%
    return -400 * math.log10(1 / score - 1)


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
