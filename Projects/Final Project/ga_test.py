"""Picks the final evolved weights and tests them on positions the GA never saw.

The genetic algorithm reports the held-out score of each generation's best candidate. Here
the candidate with the best held-out score is chosen (the latest one on a tie), so the
held-out set acts as a validation set. Because that choice used the held-out set, the
chosen weights and the hand-picked weights are then scored once more on the remaining
positions (1,600 to 3,000), which neither the GA nor this choice has looked at.
The result is saved as "final_weights" in data/ga_log.json, which match.py uses.
"""
import json
from multiprocessing import Pool

from engine import WEIGHTS
from ga import TEST, TRAIN, WORKERS, fitness_all, load_positions

if __name__ == "__main__":
    with open("data/ga_log.json") as f:
        log = json.load(f)
    gens = log["generations"]
    chosen = max(reversed(gens), key=lambda g: g["best_test"])  # reversed: ties go to later
    unused = load_positions()[TRAIN + TEST:]
    with Pool(WORKERS + 1) as pool:
        evolved_score, hand_score = fitness_all(pool, [chosen["best_weights"], WEIGHTS], unused, {})
    log["final_weights"] = chosen["best_weights"]
    log["final_generation"] = chosen["generation"]
    log["final_unused_score"] = evolved_score
    log["hand_picked_unused_score"] = hand_score
    with open("data/ga_log.json", "w") as f:
        json.dump(log, f, indent=1)
    print(f"Chosen: best candidate of generation {chosen['generation']} "
          f"(training {chosen['best_train']:.3f}, held-out {chosen['best_test']:.3f}, "
          f"hand-picked held-out {log['hand_picked_test']:.3f})")
    print(f"On {len(unused)} unused positions: evolved {evolved_score:.3f}, hand-picked {hand_score:.3f}")
    print("final weights:", {k: round(v, 1) for k, v in chosen["best_weights"].items()})
