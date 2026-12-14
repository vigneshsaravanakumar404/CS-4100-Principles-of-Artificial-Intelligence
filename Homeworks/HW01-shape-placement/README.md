# HW01 — Shape Placement (local search)
**Due:** Oct 5, 2026 · **Score:** 50/50 · **Topics:** local search, hill climbing, random restarts, constraint satisfaction

Programming Assignment 1. Fill a grid with brush shapes so that no two orthogonally adjacent cells share a color,
using as few shapes and colors as possible, scored on a speed leaderboard. My solution is first-choice hill
climbing with random restarts over a bitboard grid representation, a checkerboard coloring heuristic, an objective
that penalizes orphan cells, and forward checking (details in the header comment of `hw1.py`).

| File | What it is |
|---|---|
| `hw1.pdf` | Assignment handout (from Canvas `hw1.zip`) |
| `gridgame.py` | Provided game environment (handout) |
| `hw1.py` | My solution (submitted) |

Run: `python hw1.py` (needs `numpy` and `pygame-ce`, see the root `requirements.txt`).
