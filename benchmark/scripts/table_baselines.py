#!/usr/bin/env python3
"""
Reference-model tables: LAMAP against MaxEnt and logistic regression.

    baselines.tex   mean AUC of LAMAP with all sites, MaxEnt and LR, with a
                    star where a fitted model differs from LAMAP with all
                    sites at Holm-adjusted p < 0.05 over the 16 tests
    gain.tex        Kvamme's gain at the top 10 % and 20 % for LAMAP at
                    k = 20 and all sites, MaxEnt and LR, pooled over folds

Both read run_baselines.py's output through analyse_baselines.py: distinct
spatial folds at the buffer given (scored against their own region) and all
random folds.

The Holm adjustment runs over the 16 tests of both landscapes. When a
landscape is absent (the public deposit holds no Sagalassos result), the
remaining tests take their adjusted p from analyse_baselines.py's
summary_tests.csv, after checking that their raw p agrees, and the absent
landscape's rows are left out.

Usage:
    python benchmark/scripts/table_baselines.py --baselines PATTERNS/frozen_results/reference_models \\
        --output PATTERNS/pyLAMAP_Patterns/tables
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_baselines import GROUP, SHARES, load, pairs              # noqa: E402
from stats_cv import holm, test                                      # noqa: E402

# The frozen results, or the copy PYLAMAP_FROZEN points to.
FROZEN = Path(os.environ.get("PYLAMAP_FROZEN", "PATTERNS/frozen_results"))

INPUTS = [("dem", "Terrain"), ("landsat_rns", "Landsat")]
ROWS = [("cyprus", "Cyprus", "spatial"), ("sagalassos", "Sagalassos", "spatial"),
        ("cyprus", "Cyprus", "uniform"), ("sagalassos", "Sagalassos", "uniform")]
TASK = {"spatial": "Extrapolation", "uniform": "Survey completion"}

BASELINES_CAPTION = (
    r"Mean AUC of LAMAP with all sites, unweighted, against MaxEnt and logistic regression "
    r"(LR) on the same folds as Table~\ref{tab:01}: distinct spatial folds at a 4\,km buffer "
    r"(extrapolation) and all random folds (survey completion), with spatial folds scored "
    r"against their own region. $^{*}$: differs from LAMAP with all sites, Holm-adjusted "
    r"$p<0.05$ over the 16 tests (two-sided paired Wilcoxon signed-rank test, "
    r"\hyperref[sec:tests]{Methods}).")
GAIN_CAPTION = (
    r"Kvamme's gain $G = 1 - p_a/p_s$ at the top 10\% and 20\% of the scored area "
    r"(\hyperref[sec:tests]{Methods}), for LAMAP at $k=20$ and with all sites, unweighted, "
    r"MaxEnt and logistic regression (LR), on the folds of Table~\ref{tab:baselines}. Spatial "
    r"folds are scored against their own region. Cells tied at the threshold are flagged in "
    r"proportion, so $p_a$ equals 10\% or 20\% on every fold, and the gain is pooled over folds "
    r"from the mean share of held-out sites. Gain at 20\% is tested through the share of "
    r"held-out sites, Holm-adjusted over 16 tests.")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--baselines", type=Path, default=FROZEN / "reference_models")
    p.add_argument("--buffer", type=float, default=4.0)
    p.add_argument("--output", type=Path, required=True, help="directory for the .tex files")
    return p.parse_args()


def summarise(df):
    summary = df.groupby(GROUP + ["label"])[["auc"] + SHARES].mean().reset_index()
    for q in ("10", "20"):
        summary[f"gain_{q}"] = 1 - summary[f"area_{q}"] / summary[f"sites_{q}"]
    return summary


def holm_auc(df, baselines, measure="auc"):
    """Holm-adjusted p of LAMAP with all sites against MaxEnt and LR."""
    rows = []
    for keys, d in df[df["label"].isin(["lamap_all", "maxent", "lr"])].groupby(GROUP):
        for other in ("maxent", "lr"):
            if not {"lamap_all", other} <= set(d["label"]):
                continue
            p = pairs(d, other, "lamap_all", measure)
            if len(p) >= 5:
                rows.append(dict(zip(GROUP, keys), other=other, p=test(p)["p"]))
    tests = pd.DataFrame(rows)
    if df["dataset"].nunique() == len({d for d, _, _ in ROWS}):
        tests["p_holm"] = holm(tests["p"].to_numpy())
        return tests
    frozen = pd.read_csv(Path(baselines) / "summary_tests.csv")
    frozen = frozen[(frozen["lamap"] == "lamap_all") & (frozen["measure"] == measure)]
    tests = tests.merge(frozen[GROUP + ["other", "p", "p_holm"]], on=GROUP + ["other"],
                        suffixes=("", "_frozen"))
    if (tests["p"] - tests["p_frozen"]).abs().max() > 1e-12:
        raise ValueError("raw p differs from summary_tests.csv")
    return tests.drop(columns="p_frozen")


def row_keys(buffer, datasets):
    """Rows of the landscapes present, with the input named on the first of each block."""
    for block, (modality, input_name) in enumerate(INPUTS):
        rows = [r for r in ROWS if r[0] in datasets]
        for i, (dataset, landscape, protocol) in enumerate(rows):
            buffer_km = buffer if protocol == "spatial" else 0.0
            yield block, (input_name if i == 0 else ""), landscape, TASK[protocol], \
                dict(dataset=dataset, modality=modality, protocol=protocol, buffer_km=buffer_km)


def pick(frame, key, **extra):
    sel = np.ones(len(frame), bool)
    for c, v in {**key, **extra}.items():
        sel &= frame[c].to_numpy() == v
    rows = frame[sel]
    if len(rows) != 1:
        raise ValueError(f"{len(rows)} rows for {key} {extra}")
    return rows.iloc[0]


def baselines_tex(summary, tests, buffer):
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{BASELINES_CAPTION}}}",
             r"\label{tab:baselines}", r"\begin{tabular}{lllrrr}", r"\toprule",
             r"Input & Landscape & Task & LAMAP all & MaxEnt & LR \\", r"\midrule"]
    previous = 0
    for block, input_name, landscape, task, key in row_keys(buffer, set(summary["dataset"])):
        if block != previous:
            lines.append(r"\midrule")
            previous = block
        cells = [f"{pick(summary, key, label='lamap_all')['auc']:.3f}"]
        for other in ("maxent", "lr"):
            star = pick(tests, key, other=other)["p_holm"] < 0.05
            cells.append(f"{pick(summary, key, label=other)['auc']:.3f}" + ("$^{*}$" if star else ""))
        lines.append(f"{input_name} & {landscape} & {task} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def gain_tex(summary, buffer):
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{GAIN_CAPTION}}}",
             r"\label{tab:gain}", r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{lllrrrrrrrr}", r"\toprule",
             r" & & & \multicolumn{4}{c}{Top 10\%} & \multicolumn{4}{c}{Top 20\%} \\",
             r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}",
             r"Input & Landscape & Task & $k=20$ & All & MaxEnt & LR & $k=20$ & All & MaxEnt & LR \\",
             r"\midrule"]
    labels = ("lamap_20", "lamap_all", "maxent", "lr")
    previous = 0
    for block, input_name, landscape, task, key in row_keys(buffer, set(summary["dataset"])):
        if block != previous:
            lines.append(r"\midrule")
            previous = block
        cells = [f"${pick(summary, key, label=l)[f'gain_{q}']:.2f}$"
                 for q in ("10", "20") for l in labels]
        lines.append(f"{input_name} & {landscape} & {task} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    a = parse_args()
    df, _ = load(a.baselines)
    df = df[df["buffer_km"].isin([0.0, a.buffer])]
    summary = summarise(df)
    tests = holm_auc(df, a.baselines)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "baselines.tex").write_text(baselines_tex(summary, tests, a.buffer))
    (a.output / "gain.tex").write_text(gain_tex(summary, a.buffer))
    print(f"-> {a.output / 'baselines.tex'}, {a.output / 'gain.tex'}")


if __name__ == "__main__":
    main()
