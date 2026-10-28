#!/usr/bin/env bash
#------------------------------------------------------------------------------
# Rebuild the paper's tables and figures from PATTERNS/frozen_results and check
# every number the text quotes.
#
# The tables and figures are written into PATTERNS/pyLAMAP_Patterns/, so the
# paper shows only what the frozen results give, or into $TABLES and $FIGURES.
# Run it before building the PDF. The number checks exit non-zero on any
# mismatch, and so does this script. The frozen results are read from
# PATTERNS/frozen_results, or from $PYLAMAP_FROZEN.
#
# Usage, from the repository root:
#   benchmark/scripts/build_paper_assets.sh
#   PYTHON=python benchmark/scripts/build_paper_assets.sh
#   TABLES=out/tables FIGURES=out/figures benchmark/scripts/build_paper_assets.sh
#------------------------------------------------------------------------------
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PYTHON="${PYTHON:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python)}"
# Fixed PDF creation date, so a figure's file changes only when its content does.
export SOURCE_DATE_EPOCH=1767225600
S=benchmark/scripts
TABLES="${TABLES:-PATTERNS/pyLAMAP_Patterns/tables}"
FIGURES="${FIGURES:-PATTERNS/pyLAMAP_Patterns/figures}"
FROZEN="${PYLAMAP_FROZEN:-PATTERNS/frozen_results}"
mkdir -p "$TABLES" "$FIGURES"

(cd "$FROZEN" && shasum -a 256 -c --quiet MANIFEST.sha256)

"$PYTHON" $S/table_main.py --output "$TABLES"/cv_main.tex
"$PYTHON" $S/table_cv_grid.py --output "$TABLES"/cv_grid.tex
"$PYTHON" $S/table_cv_grid.py --weightfun exponential --output "$TABLES"/cv_grid_exp.tex
"$PYTHON" $S/table_baselines.py --output "$TABLES"
"$PYTHON" $S/table_bands.py --output "$TABLES"/bands.tex
"$PYTHON" $S/table_backends.py --output "$TABLES"/backends.tex

for plot in plot_cv plot_ksweep plot_equivalence plot_island plot_memory; do
    "$PYTHON" $S/$plot.py --out "$FIGURES"
done

"$PYTHON" $S/check_numbers_performance.py
"$PYTHON" $S/check_numbers_cv.py
