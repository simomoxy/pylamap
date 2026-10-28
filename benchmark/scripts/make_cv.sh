#!/bin/bash
#------------------------------------------------------------------------------
# Every cross-validation table, figure and test of the manuscript from one
# run_cv.py results directory, and the reference-model summary when a
# run_baselines.py directory is given.
#
#   Table 1      tables/cv_main.tex          table_main.py (k = 20 vs all, 4 km)
#   Table S2     tables/cv_grid.tex          table_cv_grid.py, unweighted
#   Table S3     tables/cv_grid_exp.tex      table_cv_grid.py, exponential
#   Figures      fig_cv_buffer*.pdf, fig_cv_folds.pdf   plot_cv.py
#   Tests        <results>/stats_k20_vs_all.csv         stats_cv.py
#   Baselines    <baselines>/summary.csv                analyse_baselines.py
#
# Usage (from the repository root):
#   bash benchmark/scripts/make_cv.sh results/cv_v2 [results/cv_baselines]
#------------------------------------------------------------------------------
set -euo pipefail

RESULTS="${1:?usage: make_cv.sh <cv results dir> [baselines dir]}"
BASELINES="${2:-}"
PY="${PY:-.venv/bin/python}"
PAPER="${PAPER:-PATTERNS/pyLAMAP_Patterns}"
S=benchmark/scripts

"$PY" $S/table_main.py    --results "$RESULTS" --output "$PAPER/tables/cv_main.tex"
"$PY" $S/table_cv_grid.py --results "$RESULTS" --output "$PAPER/tables/cv_grid.tex"
"$PY" $S/table_cv_grid.py --results "$RESULTS" --weightfun exponential \
                          --output "$PAPER/tables/cv_grid_exp.tex"
"$PY" $S/plot_cv.py       --results "$RESULTS" --out "$PAPER/figures"
"$PY" $S/stats_cv.py      --results "$RESULTS" --buffer 0 1 2 4 8 \
                          --output "$RESULTS/stats_k20_vs_all.csv"
if [ -n "$BASELINES" ]; then
    "$PY" $S/analyse_baselines.py --baselines "$BASELINES" --cv "$RESULTS" \
                                  --output "$BASELINES/summary.csv"
fi
