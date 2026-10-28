#!/usr/bin/env python3
"""
Landsat band table: all seven bands, red/NIR/SWIR1 and three principal components.

Mean ROC-AUC over the five folds of one partition (seed 0) at k = 15,
unweighted: random folds scored against the whole landscape (survey
completion), spatial folds at the buffer given scored against their own
region (extrapolation). Reads run_cv.py's output for the three Landsat
modalities of each landscape.

Usage:
    python benchmark/scripts/table_bands.py --results PATTERNS/frozen_results/landsat_bands \\
        --output PATTERNS/pyLAMAP_Patterns/tables/bands.tex
"""

import argparse
import os
from pathlib import Path

import pandas as pd

# The frozen results, or the copy PYLAMAP_FROZEN points to.
FROZEN = Path(os.environ.get("PYLAMAP_FROZEN", "PATTERNS/frozen_results"))

LANDSCAPES = [("cyprus_hellenistic", "Cyprus"), ("sagalassos_roman_imperial", "Sagalassos")]
VARIANTS = [("landsat", "All seven"), ("landsat_rns", "Red, NIR, SWIR1"),
            ("landsat_pca3", "Three principal components")]
CAPTION = (r"Landsat band comparison on one partition (seed 0) at $k=15$, unweighted. Mean "
           r"ROC-AUC over the five folds. Survey completion uses random folds scored against the "
           r"whole landscape, extrapolation uses spatial folds at a 4\,km buffer scored against "
           r"their own region.")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results", type=Path, default=FROZEN / "landsat_bands")
    p.add_argument("--k", type=int, default=15)
    p.add_argument("--buffer", type=float, default=4.0)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()

    lines = [r"\begin{table}[p]", r"\centering", rf"\caption{{{CAPTION}}}", r"\label{tab:bands}",
             r"\begin{tabular}{llrr}", r"\toprule",
             r"Landscape & Bands & Survey completion & Extrapolation \\", r"\midrule"]
    present = [(p_, l) for p_, l in LANDSCAPES if (a.results / f"{p_}_landsat").exists()]
    for n, (prefix, landscape) in enumerate(present):
        if n:
            lines.append(r"\midrule")
        for i, (variant, name) in enumerate(VARIANTS):
            d = pd.read_csv(a.results / f"{prefix}_{variant}" / "cv_results.csv")
            d = d[(d["seed"] == 0) & (d["k"] == a.k) & (d["weightfun"] == "none")]
            survey = d.loc[d["protocol"] == "uniform", "auc"]
            spatial = d.loc[(d["protocol"] == "spatial") & (d["buffer_km"] == a.buffer),
                            "auc_regional"]
            lines.append(f"{landscape if i == 0 else ''} & {name} & "
                         f"{survey.mean():.3f} & {spatial.mean():.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    a.output.write_text("\n".join(lines) + "\n")
    print(f"-> {a.output}")


if __name__ == "__main__":
    main()
