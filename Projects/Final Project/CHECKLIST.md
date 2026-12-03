# Final Project Checklist (due December 7)

Last updated: 2026-12-03 02:25 UTC

Progress: 39 / 39 done (100%)

## Code changes
- [x] Quiescence search follows checks (puzzles 95 -> 149 / 300 in a quick test)
- [x] GA also tunes knight, bishop, rook, queen values
- [x] GA: 800 training + 800 held-out positions, 20 generations, fitness caching
- [x] Stockfish script: 3 levels, 40 games each, 95% intervals, skips games Stockfish can't finish
- [x] Ablation script: "no checks" version, 40 games each, 20 openings
- [x] Puzzle script: 0.5 / 1 / 3 s, breakdown by capture / check / quiet
- [x] `match.py`: evolved vs hand-picked, 100 games over 50 openings
- [x] `make_figures.py`: GA fitness, GA weights, ablation nodes, puzzles by kind

## Experiments
- [x] Stockfish Skill Level 0: 26W 1D 13L (66%)
- [x] Stockfish UCI_Elo 1320: 33W 0D 6L (85%), estimated rating 1616 (95% interval 1495 to 1869), 1 game left out
- [x] Stockfish UCI_Elo 1500: 22W 2D 16L (57%), estimated rating 1553 (95% interval 1448 to 1668)
- [x] Combined rating from both rated settings: 1576
- [x] Genetic algorithm, 20 generations: best training 36.1% -> 37.8%, held-out 33.9% -> 32.9% (hand-picked 34.3%)
- [x] Unused-position test: GA final 33.4%, best held-out 33.8%, hand-picked 33.3% (no real difference)
- [x] Puzzles: full engine 47% / 50% / 61% at 0.5 / 1 / 3 s; no checks 40%, no quiescence 37% at 1 s
- [x] Baseline games: 60-0 against random, greedy, and plain minimax (depth 3.1 vs 2.3)
- [x] 100-game match: evolved 39W 16D 45L (47%), Elo -21 (95% interval -85 to +42), a statistical tie
- [x] Ablation: ordering and quiescence matter most (89-98% scores); TT and checks 54% / 59% (not significant)
- [x] Stockfish rerun not needed (evolved weights did not win)

## Paper (`final_report.tex`)
- [x] Introduction (includes David et al. 2014)
- [x] Methods
- [x] Works cited
- [x] Trimmed from 15 to 12 pages before results
- [x] Draw figures (GA fitness, GA weights, puzzles; ablation redrawn after its run)
- [x] Results: Stockfish subsection and table
- [x] Results: puzzles subsection, table, and figure
- [x] Results: baselines subsection and table
- [x] Results: GA subsection, table, and two figures
- [x] Results: evolved vs hand-picked match subsection
- [x] Results: ablation and match subsections, all tables filled
- [x] Conclusions: limitations and future work drafted
- [x] Conclusions: summary of findings
- [x] Independent accuracy review of the paper against the code (22 fixes applied)
- [x] Paper trimmed to the assignment's length: 10 pages double-spaced through Conclusions, Works Cited on page 11 (about 2,700 words)
- [x] Abstract numbers filled, every TODO removed

## Code cleanup and submission
- [x] Comments and docstrings added, README updated with citations
- [x] Every script runs from a clean copy (smoke test passed, including make_dataset.py on a sample PGN)
- [x] `make_submission.py` written
- [x] `final_submission.zip` built: 26 files, 333 KB (code, data, results, figure, paper PDF and source)
