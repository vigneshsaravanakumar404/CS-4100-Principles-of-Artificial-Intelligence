"""Tunes the evaluation weights with a genetic algorithm.

Following David et al. (2014), a candidate's fitness is how often a one-move search with its
weights (plus quiescence search, so trades are scored correctly) picks the move Magnus Carlsen
actually played. This is far faster than scoring candidates by playing full games.
"""
import json
import random
import time
from multiprocessing import Pool

import chess

from engine import INF, WEIGHTS, Engine

POPULATION = 16
GENERATIONS = 10
TRAIN = 300        # positions used for fitness
TEST = 300         # held-out positions used only for reporting
ELITE = 2          # best candidates copied unchanged into the next generation
TOURNAMENT = 3
MUTATION_RATE = 0.3
MUTATION_SIZE = 0.3  # standard deviation, as a fraction of the weight's hand-picked size
RANGES = {name: (-3 * abs(v), 3 * abs(v)) for name, v in WEIGHTS.items()}


def load_positions(path="data/carlsen_positions.csv"):
    with open(path) as f:
        rows = [line.strip().rsplit(",", 1) for line in f if line.strip()]
    return [(fen, chess.Move.from_uci(move)) for fen, move in rows]


def pick_move(engine, board):
    best_move, best_score = None, -INF
    for move in board.legal_moves:
        board.push(move)
        score = -engine.qsearch(board, -INF, INF)
        board.pop()
        if score > best_score:
            best_move, best_score = move, score
    return best_move


def fitness(args):
    weights, positions = args
    engine = Engine(weights=weights)
    engine.nodes, engine.deadline = 0, float("inf")
    return sum(pick_move(engine, chess.Board(fen)) == move for fen, move in positions) / len(positions)


def random_weights():
    return {name: random.uniform(lo, hi) for name, (lo, hi) in RANGES.items()}


def tournament(population, scores):
    contenders = random.sample(range(len(population)), TOURNAMENT)
    return population[max(contenders, key=lambda i: scores[i])]


def crossover(a, b):
    """Each weight comes from one parent or the other at random."""
    return {name: random.choice((a[name], b[name])) for name in a}


def mutate(weights):
    child = dict(weights)
    for name, (lo, hi) in RANGES.items():
        if random.random() < MUTATION_RATE:
            child[name] += random.gauss(0, MUTATION_SIZE * abs(WEIGHTS[name]))
            child[name] = min(hi, max(lo, child[name]))
    return child


def evolve(seed=0):
    random.seed(seed)
    positions = load_positions()
    train, test = positions[:TRAIN], positions[TRAIN:TRAIN + TEST]
    # Start from the hand-picked weights plus random candidates.
    population = [dict(WEIGHTS)] + [random_weights() for _ in range(POPULATION - 1)]
    log = []
    with Pool() as pool:
        hand_test = pool.map(fitness, [(WEIGHTS, test)])[0]
        for gen in range(GENERATIONS):
            start = time.time()
            scores = pool.map(fitness, [(w, train) for w in population])
            ranked = sorted(range(POPULATION), key=lambda i: scores[i], reverse=True)
            best = population[ranked[0]]
            best_test = pool.map(fitness, [(best, test)])[0]
            log.append({"generation": gen, "best_train": scores[ranked[0]],
                        "mean_train": sum(scores) / POPULATION, "best_test": best_test,
                        "best_weights": best})
            print(f"gen {gen:2d}  best {scores[ranked[0]]:.3f}  mean {sum(scores) / POPULATION:.3f}  "
                  f"best on held-out {best_test:.3f}  ({time.time() - start:.0f} s)")
            population = [population[i] for i in ranked[:ELITE]] + [
                mutate(crossover(tournament(population, scores), tournament(population, scores)))
                for _ in range(POPULATION - ELITE)]
    print(f"hand-picked weights on held-out: {hand_test:.3f}")
    print("best weights:", {k: round(v, 1) for k, v in log[-1]["best_weights"].items()})
    with open("data/ga_log.json", "w") as f:
        json.dump({"hand_picked_test": hand_test, "generations": log}, f, indent=1)


if __name__ == "__main__":
    evolve()
