#!/bin/bash
# Runs the experiments that come after the genetic algorithm. Safe to rerun after a crash:
# finished games are kept in checkpoints/ and are not played again.
cd "$(dirname "$0")"
python -u match.py > match_results.txt 2>&1
python -u ablation.py > ablation_results.txt 2>&1
python make_figures.py
