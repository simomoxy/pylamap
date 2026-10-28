#!/usr/bin/env python3
"""
Supplementary table of the full cross-validation grid: mean ROC-AUC per
landscape, input, task, buffer and k, for one weighting.

Each cell is the mean AUC over the folds of cv_summary (distinct spatial
folds, all random folds), with the standard deviation across those folds in
brackets. Scoring follows cv_summary.load; the caption states which.

Usage:
    python benchmark/scripts/table_cv_grid.py --results PATTERNS/frozen_results/cross_validation \
        --output PATTERNS/pyLAMAP_Patterns/tables/cv_grid.tex
    python benchmark/scripts/table_cv_grid.py --results PATTERNS/frozen_results/cross_validation \
        --weightfun exponential --output PATTERNS/pyLAMAP_Patterns/tables/cv_grid_exp.tex
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_summary import distinct, load as load_cv                      # noqa: E402

# The frozen results, or the copy PYLAMAP_FROZEN points to.
FROZEN = Path(os.environ.get("PYLAMAP_FROZEN", "PATTERNS/frozen_results"))

K_ORDER = ["5", "10", "15", "20", "0"]
K_LABEL = {"0": "all"}
DATASET = {"cyprus": "Cyprus", "sagalassos": "Sagalassos"}
INPUT = {"dem": "Terrain", "landsat_rns": "Landsat"}
TASK = {"uniform": "Survey completion", "spatial": "Extrapolation"}
WEIGHTING = {"none": "unweighted",
             "exponential": r"exponential distance weighting ($\lambda=1$)"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results", type=Path, default=FROZEN / "cross_validation",
                   help="Directory holding <protocol>/<task>/cv_results.csv")
    p.add_argument("--weightfun", default="none", choices=["none", "exponential"])
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def load(results, weightfun):
    d, regional = load_cv(results, weightfun)
    d = distinct(d[d.modality.isin(INPUT)], results)
    d["k"] = d.k.astype(int).astype(str)
    d["score"] = d.auc
    return d, regional


def cells(d):
    by = ["dataset", "modality", "protocol", "buffer_km", "k"]
    mean = d.groupby(by).score.mean()
    spread = d.groupby(by).score.std()
    return mean, spread


def latex(mean, spread, regional, weightfun):
    rows = []
    for ds in DATASET:
        for mod in INPUT:
            for prot in ("uniform", "spatial"):
                buffers = sorted({b for (a, m, p, b, _) in mean.index
                                  if (a, m, p) == (ds, mod, prot)})
                for b in buffers:
                    vals = []
                    for k in K_ORDER:
                        key = (ds, mod, prot, b, k)
                        vals.append(f"{mean[key]:.3f} ({spread[key]:.2f})"
                                    if key in mean.index else "--")
                    buffer = f"{b:g}" if prot == "spatial" else "--"
                    rows.append(" & ".join([DATASET[ds], INPUT[mod], TASK[prot],
                                            buffer] + vals) + r" \\")
            rows.append(r"\midrule")
    rows = rows[:-1]
    scoring = ("Survey completion uses random folds scored against the whole "
               "landscape, extrapolation uses spatial folds scored against their "
               "own region." if regional else
               "Survey completion uses random folds and extrapolation spatial "
               "folds, both scored against the whole landscape.")
    head = " & ".join(["Landscape", "Input", "Task", "Buffer (km)"]
                      + [f"$k={K_LABEL.get(k, k)}$" if k != "0" else "All sites"
                         for k in K_ORDER])
    return "\n".join([
        r"\begin{table}[p]",
        r"\centering",
        rf"\caption{{Full cross-validation grid, {WEIGHTING[weightfun]}. Mean ROC-AUC "
        r"over the distinct spatial folds and all random folds, with the standard "
        rf"deviation across folds in brackets. {scoring}}}",
        rf"\label{{tab:cv_grid{'' if weightfun == 'none' else '_exp'}}}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llllrrrrr}",
        r"\toprule",
        head + r" \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
        "",
    ])


def main():
    a = parse_args()
    d, regional = load(a.results, a.weightfun)
    mean, spread = cells(d)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(latex(mean, spread, regional, a.weightfun))
    print(f"{a.output}: {len(mean)} cells, spatial scored "
          f"{'regionally' if regional else 'against the whole landscape'}")


if __name__ == "__main__":
    main()
