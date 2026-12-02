# Final Project Checklist (due December 7)

Last updated: 2026-12-02 23:45 UTC

Progress: 26 / 37 done (70%)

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
- [ ] Test final, best-held-out, and hand-picked weights on the 1,400 unused positions (running)
- [x] Puzzles: full engine 47% / 50% / 61% at 0.5 / 1 / 3 s; no checks 40%, no quiescence 37% at 1 s
- [x] Baseline games: 60-0 against random, greedy, and plain minimax (depth 3.1 vs 2.3)
- [ ] 100-game match, evolved vs hand-picked (after the GA)
- [ ] Ablation part 1 and 40-game part 2 (after the GA, needs all 4 cores)
- [ ] Stockfish rerun with evolved weights, only if they win the match

## Paper (`final_report.tex`)
- [x] Introduction (includes David et al. 2014)
- [x] Methods
- [x] Works cited
- [x] Trimmed from 15 to 12 pages before results
- [ ] Draw figures
- [x] Results: Stockfish subsection and table
- [x] Results: puzzles subsection, table, and figure
- [x] Results: baselines subsection and table
- [ ] Results: all other subsections and tables
- [x] Conclusions: limitations and future work drafted
- [ ] Conclusions: summary of findings (needs results)
- [x] Independent accuracy review of the paper against the code (22 fixes applied)
- [ ] Trim paper to about 10-12 pages once results are in (14 now with empty tables)
- [ ] Abstract numbers, remove every TODO, final page count check (aim for about 10-12)

## Code cleanup and submission
- [x] Comments and docstrings added, README updated with citations
- [ ] Every script runs from a clean copy (quick smoke test)
- [x] `make_submission.py` written
- [ ] Build `final_submission.zip` (code, small data, results, figures, paper PDF) and check its size
