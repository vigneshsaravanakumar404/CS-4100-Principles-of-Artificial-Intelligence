# P01 — Final Project: Chess Engine
**Due:** Dec 7, 2026 · **Score:** see [GRADES.md](../../GRADES.md) · **Topics:** adversarial search, alpha-beta pruning, evaluation functions, genetic algorithms

A chess engine written in Python. It uses python-chess only for the rules of chess, such as the board, legal moves, and game over. All of the search and evaluation code is my own. The final paper is `final_report.pdf`.

Results in brief: the engine won all 60 games against a random player, a greedy capturer and plain minimax; move ordering and quiescence search mattered most in the ablation; weights evolved by a genetic algorithm (fitness = agreement with Magnus Carlsen's moves) tied the hand-picked weights; it solves 50% of the 300 Win At Chess puzzles at 1 s each, and games against Stockfish put it at roughly 1576 Elo.

## Files

| File | What it does |
|---|---|
| `engine.py` | Negamax with alpha-beta pruning, iterative deepening, move ordering (MVV-LVA, killer moves, transposition-table move first), quiescence search that follows captures and checks, and a transposition table. The evaluation scores material, piece-square tables, mobility, pawn structure (doubled, isolated, and passed pawns), king safety, and the bishop pair, and blends middlegame and endgame scores. |
| `baselines.py` | Random and greedy-capture opponents. Plain minimax is `Engine(prune=False)`. |
| `play.py` | Plays the engine against each baseline, alternating colors and using 10 different openings. Also holds the shared match, confidence interval, and Elo helpers. |
| `ablation.py` | Turns off one search improvement at a time, then measures positions searched to a fixed depth and plays 40 games against the full engine. |
| `make_dataset.py` | Builds `data/carlsen_positions.csv`, 3,000 positions from Magnus Carlsen's games, each paired with the move he played. |
| `ga.py` | Genetic algorithm that tunes the piece values and evaluation weights. A candidate's fitness is how often it picks Carlsen's move. Writes `data/ga_log.json`. |
| `ga_test.py` | Scores the GA's final weights, the best held-out candidate, and the hand-picked weights on 1,400 positions the GA never used, and saves the final weights for `match.py`. |
| `match.py` | Plays the evolved weights against the hand-picked weights, 100 games over 50 openings. |
| `puzzles.py` | Runs the engine on the 300 "Win At Chess" tactics puzzles in `data/wac.epd`, at several time limits and grouped by type of solution move. |
| `stockfish.py` | Plays the engine against Stockfish at its weakest settings to estimate a rating. Stockfish is only an opponent. |
| `make_figures.py` | Draws the paper's figure, `figures/ga_fitness.pdf`, from the GA log. |
| `final_report.tex`, `final_report.pdf` | Final paper. |
| `*_results.txt` | Output from the latest run of each script. |
| `data/` | Carlsen positions dataset, GA log, and the Win At Chess puzzle suite. |
| `figures/ga_fitness.pdf` | Figure used in the final paper. |

## Milestones

| Folder | What it is |
|---|---|
| [`handout/`](handout/) | Project description and grading criteria (`finalproject.pdf`) and the Canvas prompt for each milestone (`deliverables.md`) |
| [`proposal/`](proposal/) | Project proposal (`.tex`, `.pdf`, and a Markdown copy) |
| [`literature-review/`](literature-review/) | Literature review of David et al. (2014) |
| [`progress-reports/`](progress-reports/) | First and final progress reports (`.tex` and `.pdf`) |
| `final_report.tex`, `final_report.pdf` | Final paper (this folder) |

## Running

```bash
pip install chess matplotlib
python play.py
python ablation.py
python puzzles.py
python ga.py
python ga_test.py
python match.py
python stockfish.py
python make_figures.py
```

`match.py` and `ablation.py` save each finished game in `checkpoints/`, so if they are stopped partway they continue where they left off when run again. Delete `checkpoints/` to start over.

`stockfish.py` needs Stockfish installed and on the PATH. On Windows, download it from stockfishchess.org and either add it to the PATH or change `STOCKFISH` at the top of the file. `make_dataset.py` only needs to be rerun to rebuild the dataset, and needs `Carlsen.pgn` from pgnmentor.com (not included to keep the upload small). On 4 cores, `play.py` and `puzzles.py` take a few minutes, `ablation.py` and `match.py` take about half an hour each, and `ga.py` and `stockfish.py` take about two hours each.

## Software and data used

- python-chess by Niklas Fiekas (https://github.com/niklasf/python-chess), for board representation and move generation only.
- Stockfish 16 (https://stockfishchess.org), only as an opponent in `stockfish.py`.
- matplotlib, for the figures.
- Piece-square tables from Tomasz Michniewski's Simplified Evaluation Function (https://www.chessprogramming.org/Simplified_Evaluation_Function).
- Magnus Carlsen's games from PGN Mentor (https://www.pgnmentor.com/players/Carlsen.zip).
- The Win At Chess test suite, from Fred Reinfeld's *Win at Chess* (1958).
- The genetic algorithm follows O. E. David, H. J. van den Herik, M. Koppel, and N. S. Netanyahu, "Genetic Algorithms for Evolving Computer Chess Programs," *IEEE Transactions on Evolutionary Computation*, 18(5), 2014.
