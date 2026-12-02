"""Tests the genetic algorithm's weights on positions it never saw, and picks the final weights.

Three sets of weights are scored on the remaining positions (1,600 to 3,000), which neither
the GA's training nor its held-out reporting used:
  - the best candidate of the last generation, which is what the GA produced,
  - the generation-best candidate with the highest held-out score (the latest one on a tie),
    which is what choosing by a validation set would pick,
  - the hand-picked weights.
The last generation's best is saved as "final_weights" in data/ga_log.json and is the set
that match.py plays against the hand-picked weights.
"""
import json
from multiprocessing import Pool

from engine import WEIGHTS
from ga import TEST, TRAIN, WORKERS, fitness_all, load_positions

if __name__ == "__main__":
    with open("data/ga_log.json") as f:
        log = json.load(f)
    gens = log["generations"]
    last = gens[-1]
    chosen = max(reversed(gens), key=lambda g: g["best_test"])  # reversed: ties go to later
    unused = load_positions()[TRAIN + TEST:]
    with Pool(WORKERS + 1) as pool:
        last_score, chosen_score, hand_score = fitness_all(
            pool, [last["best_weights"], chosen["best_weights"], WEIGHTS], unused, {})
    log["final_weights"] = last["best_weights"]
    log["unused_scores"] = {"last_generation": last_score, "best_held_out": chosen_score,
                            "best_held_out_generation": chosen["generation"],
                            "hand_picked": hand_score}
    with open("data/ga_log.json", "w") as f:
        json.dump(log, f, indent=1)
    print(f"Scores on {len(unused)} unused positions (training / held-out in brackets):")
    print(f"  last generation's best:      {last_score:.3f}  "
          f"({last['best_train']:.3f} / {last['best_test']:.3f})")
    print(f"  best held-out (generation {chosen['generation']}): {chosen_score:.3f}  "
          f"({chosen['best_train']:.3f} / {chosen['best_test']:.3f})")
    print(f"  hand-picked:                 {hand_score:.3f}  (- / {log['hand_picked_test']:.3f})")
    print("final weights:", {k: round(v, 1) for k, v in last["best_weights"].items()})
