#!/usr/bin/env python3
"""
Main cross-validation table: k = 20 against all sites, unweighted.

Mean ROC-AUC per landscape, input and task over the folds of cv_summary
(distinct spatial folds at one buffer, all random folds), the difference, the
folds in which all sites score higher, and the Holm-adjusted p-value of the
paired Wilcoxon test of stats_cv.py (distinct spatial folds; partition means
for random folds).

WITHHELD LANDSCAPES
-------------------
The Holm adjustment runs over all eight cells. When a landscape is absent from
the results (the public deposit holds no Sagalassos result), the remaining
cells take their adjusted p from TESTS_FILE, written from the complete results
by freeze_results.py, after checking that their raw p agrees; the absent
landscape's rows are left out of the table.

Usage:
    python benchmark/scripts/table_main.py --results PATTERNS/frozen_results/cross_validation \\
        --output PATTERNS/pyLAMAP_Patterns/tables/cv_main.tex
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_summary import distinct, load                                # noqa: E402
from stats_cv import holm, random_pairs, spatial_pairs, test         # noqa: E402

# The frozen results, or the copy PYLAMAP_FROZEN points to.
FROZEN = Path(os.environ.get("PYLAMAP_FROZEN", "PATTERNS/frozen_results"))

DATASET = {"cyprus": "Cyprus", "sagalassos": "Sagalassos"}
INPUT = {"dem": "Terrain", "landsat_rns": "Landsat"}
TASKS = (("Extrapolation", "spatial"), ("Survey completion", "uniform"))
# Adjusted p of the eight cells, from the complete results, next to cv_results.
TESTS_FILE = "table_main_tests.csv"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results", type=Path, default=FROZEN / "cross_validation")
    p.add_argument("--ref-k", type=int, default=20)
    p.add_argument("--buffer", type=float, default=4.0)
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def p_text(p):
    return r"$<$0.001" if p < 0.001 else f"{p:.3f}"


def cells(df, results, ref_k=20, buffer_km=4.0, tests_file=TESTS_FILE):
    """Means, wins, raw and Holm-adjusted p of the Table 1 cells present in df."""
    present = [area for area in DATASET if (df.dataset == area).any()]
    out = []
    for modality in INPUT:
        for task, protocol in TASKS:
            for area in present:
                d = df[(df.dataset == area) & (df.modality == modality)
                       & (df.protocol == protocol)]
                if protocol == "spatial":
                    d = d[d.buffer_km == buffer_km]
                    pairs = spatial_pairs(df, area, modality, buffer_km, ref_k)
                else:
                    pairs = random_pairs(df, area, modality, ref_k)
                m = d[d.k.isin([ref_k, 0])].pivot_table(
                    index=["partition", "fold"], columns="k", values="auc")
                out.append(dict(modality=modality, task=task, area=area,
                                ref=m[ref_k].mean(), all=m[0].mean(),
                                won=int((m[0] > m[ref_k]).sum()), n=len(m),
                                p=test(pairs)["p"]))
    if len(present) == len(DATASET):
        for c, adj in zip(out, holm([c["p"] for c in out])):
            c["p_holm"] = adj
    else:
        frozen = pd.read_csv(Path(results) / tests_file).set_index(["modality", "area", "task"])
        for c in out:
            row = frozen.loc[(c["modality"], c["area"], c["task"])]
            if abs(row["p"] - c["p"]) > 1e-12:
                raise ValueError(f"raw p of {c['modality']} {c['area']} {c['task']} differs from "
                                 f"{tests_file}: {c['p']} against {row['p']}")
            c["p_holm"] = row["p_holm"]
    return out


def main():
    a = parse_args()
    df, regional = load(a.results)
    df = distinct(df, a.results)
    cells_ = cells(df, a.results, a.ref_k, a.buffer)
    by = {(c["modality"], c["area"], c["task"]): c for c in cells_}

    def block(c):
        return [f"{c['ref']:.3f}", f"{c['all']:.3f}", f"${c['all'] - c['ref']:+.3f}$",
                f"{c['won']}/{c['n']}", p_text(c["p_holm"])]

    rows = []
    for i, modality in enumerate(INPUT):
        if i:
            rows.append(r"\midrule")
        for j, area in enumerate(a for a in DATASET if any(c["area"] == a for c in cells_)):
            rows.append(" & ".join([INPUT[modality] if j == 0 else "", DATASET[area],
                                    *block(by[modality, area, "Extrapolation"]),
                                    *block(by[modality, area, "Survey completion"])])
                        + r" \\")
    scoring = ("their own region" if regional else "the whole landscape")
    head = rf"$k={a.ref_k}$ & All & $\Delta$ & Won & $p$"
    tex = "\n".join([
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Mean AUC of $k={a.ref_k}$ against all sites, unweighted, over the "
        rf"distinct spatial folds at a {a.buffer:g}\,km buffer (extrapolation) and all "
        r"random folds (survey completion), with spatial folds scored against "
        rf"{scoring}. Won counts the folds where all sites score higher. $p$: "
        r"two-sided paired Wilcoxon signed-rank test over distinct spatial folds and "
        r"over partition means for random folds, Holm-adjusted over the eight tests.}",
        r"\label{tab:01}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{ll rrrrr rrrrr}",
        r"\toprule",
        rf" & & \multicolumn{{5}}{{c}}{{Extrapolation ({a.buffer:g}\,km)}} & "
        r"\multicolumn{5}{c}{Survey completion} \\",
        r"\cmidrule(lr){3-7} \cmidrule(lr){8-12}",
        rf"Input & Landscape & {head} & {head} \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
        ""])
    a.output.write_text(tex)
    print(tex)


if __name__ == "__main__":
    main()
