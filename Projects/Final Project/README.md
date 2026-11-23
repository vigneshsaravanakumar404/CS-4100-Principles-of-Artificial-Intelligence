# Final Project: Chess Engine

A chess engine written in Python. It uses python-chess only for the rules of chess, such as the board, legal moves, and game over. All of the search and evaluation code is my own.

## Files

| File | What it does |
|---|---|
| `engine.py` | Negamax with alpha-beta pruning, iterative deepening, move ordering (MVV-LVA, killer moves, transposition-table move first), quiescence search, and a transposition table. The evaluation scores material, piece-square tables, mobility, pawn structure (doubled, isolated, and passed pawns), king safety, and the bishop pair, and blends middlegame and endgame scores. |
| `baselines.py` | Random and greedy-capture opponents. Plain minimax is `Engine(prune=False)`. |
| `play.py` | Plays the engine against each baseline, alternating colors and using 10 different openings. |
| `ablation.py` | Turns off one search improvement at a time, then measures positions searched to a fixed depth and plays games against the full engine. |
| `make_dataset.py` | Builds `data/carlsen_positions.csv`, 3,000 positions from Magnus Carlsen's games, each paired with the move he played. |
| `ga.py` | Genetic algorithm that tunes the evaluation weights. A candidate's fitness is how often it picks Carlsen's move. |
| `puzzles.py` | Runs the engine on the 300 "Win At Chess" tactics puzzles in `data/wac.epd`. |
| `stockfish.py` | Plays the engine against Stockfish at its weakest settings to estimate a rating. Stockfish is only an opponent. |
| `progress_report_1.pdf`, `progress_report_2.pdf` | Progress reports. |
| `*_results.txt` | Output from the latest run of each script. |

## Running

```bash
pip install chess
python play.py
python ablation.py
python ga.py
python puzzles.py
python stockfish.py
```

`stockfish.py` needs Stockfish installed and on the PATH. On Windows, download it from stockfishchess.org and either add it to the PATH or change `STOCKFISH` at the top of the file. `play.py`, `ablation.py`, and `puzzles.py` take a few minutes each. `ga.py` and `stockfish.py` take about 20 minutes each on 4 cores.
