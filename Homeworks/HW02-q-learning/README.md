# HW02 — Q-Learning
**Due:** Nov 13, 2026 · **Score:** 48/50 · **Topics:** reinforcement learning, MDPs, tabular Q-learning, epsilon-greedy exploration

Programming Assignment 2. Train a tabular Q-learning agent in a provided Gymnasium grid environment where a
player moves around a castle, fights or hides from guards, and heals. `Q_learning.py` implements training with
epsilon-greedy exploration and epsilon decay, then evaluates the learned policy; `make_results.py` turns the saved
tables and stats into `results.pdf`.

| File | What it is |
|---|---|
| `hw2.pdf` | Assignment handout (from Canvas `hw2.zip`) |
| `mdp_gym.py`, `vis_gym.py` | Provided environment and visualizer (handout) |
| `Q_learning.py` | My Q-learning implementation (submitted) |
| `Q_table.pickle` | Learned Q-table (submitted) |
| `training_stats.pickle`, `eval_stats.pickle` | Saved training and evaluation statistics |
| `make_results.py` | Builds `results.pdf` from the pickles |
| `results.pdf` | Results write-up: reward curves and Q-table summary |
