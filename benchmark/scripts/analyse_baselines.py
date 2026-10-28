#!/usr/bin/env python3
"""
LAMAP against MaxEnt and logistic regression on the cross-validation folds.

MEANS
-----
Mean ROC-AUC per landscape, input, task, buffer and model, with the standard
deviation across folds, and Kvamme's gain at the top 10 and 20 % from the
mean shares, G = 1 - mean(area) / mean(sites). A fold that captures no site
has no gain of its own (1 - area / 0), and dropping such folds would favour
the models that miss whole regions, so the gain is pooled over folds. The rows of
run_baselines.py are already one per distinct spatial fold and one per random
fold, the averaging rule of cv_summary. Spatial folds are scored against
their own region (auc_regional, area_regional_*, sites_regional_*) when the rows carry it, as
in cv_summary.load, and against the whole landscape otherwise.

PAIRED TESTS
------------
LAMAP at all sites against each fitted model, and LAMAP at k = 20 against
each, at the buffers where LAMAP was recomputed: two-sided Wilcoxon
signed-rank tests over distinct spatial folds and over partition means of
random folds (stats_cv.py). Gain is tested through the captured site share,
which is defined on every fold and, with the flagged area fixed at q, ranks
folds as the gain does. Holm adjustment covers LAMAP at all sites against
MaxEnt and LR (two models, landscapes, inputs and tasks: 16 tests), once for
the AUC and once for the site share at the top 20 %. With 10 random partitions the smallest raw p is 0.002, so a larger
family cannot reach 0.05 for random folds; the other rows keep their raw p.

CHECK
-----
The recomputed LAMAP AUC (landscape scoring) is compared with the AUC of the
same fold, buffer and k in run_cv.py's cv_results.csv; the largest absolute
difference is printed.

Usage:
    python benchmark/scripts/analyse_baselines.py --baselines results/cv_baselines \\
        --cv results/cv_v2 --output results/cv_baselines/summary.csv
"""

import argparse
import os
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats_cv import holm, test                                      # noqa: E402

# The frozen results, or the copy PYLAMAP_FROZEN points to.
FROZEN = Path(os.environ.get("PYLAMAP_FROZEN", "PATTERNS/frozen_results"))

MEASURES = ["auc", "sites_10", "sites_20"]
SHARES = ["area_10", "sites_10", "area_20", "sites_20"]
GROUP = ["dataset", "modality", "protocol", "buffer_km"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--baselines", type=Path, default=FROZEN / "reference_models",
                   help="run_baselines.py output (searched recursively)")
    p.add_argument("--cv", type=Path, default=None,
                   help="run_cv.py output, to check the recomputed LAMAP AUC")
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


def load(root):
    files = glob.glob(str(root / "**" / "baseline_results.csv"), recursive=True)
    if not files:
        sys.exit(f"no baseline_results.csv under {root}")
    df = pd.concat(pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in files)
    # A file still being appended can end in a partial row; such values read as NaN.
    num = [c for c in df.columns if c.startswith(("auc", "area_", "sites_", "gain_"))]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    df["label"] = np.where(df["model"] == "lamap",
                           "lamap_" + df["k"].astype(int).astype(str).replace("0", "all"),
                           df["model"])
    df["auc_landscape"] = df["auc"]
    regional = "auc_regional" in df and df["auc_regional"].notna().any()
    if regional:
        spatial = df["protocol"] == "spatial"
        for m in ["auc"] + SHARES:
            src = m.replace("_", "_regional_", 1) if m != "auc" else "auc_regional"
            df.loc[spatial, m] = df.loc[spatial, src]
    return df, regional


def check(df, cv_dir):
    lamap = df[df["model"] == "lamap"].copy()
    ref = []
    for f in glob.glob(str(cv_dir / "*" / "*" / "cv_results.csv")):
        r = pd.read_csv(f, keep_default_na=False, na_values=[""])
        ref.append(r[r["weightfun"] == "none"])
    ref = pd.concat(ref)
    key = ["dataset", "modality", "protocol", "partition", "buffer_km", "fold", "k"]
    for d in (lamap, ref):
        d["partition"] = d["partition"].astype(str)
    m = lamap.merge(ref[key + ["auc"]].rename(columns={"auc": "auc_cv"}), on=key)
    print(f"LAMAP check: {len(m)} of {len(lamap)} rows matched in cv_results")
    if len(m):
        diff = (m["auc_landscape"] - m["auc_cv"]).abs()
        print(f"  max |AUC - cv_results AUC| = {diff.max():.2e} "
              f"({int((diff > 1e-6).sum())} rows above 1e-6)")


def pairs(d, a_label, b_label, measure):
    """(a, b) columns per distinct spatial fold, or per partition mean for random folds."""
    d = d[d["label"].isin([a_label, b_label])]
    if d["protocol"].iloc[0] == "uniform":
        m = d.groupby(["partition", "label"])[measure].mean().unstack("label")
    else:
        m = d.pivot_table(index=["partition", "fold"], columns="label", values=measure)
    return m[[a_label, b_label]].dropna().to_numpy()


def main():
    a = parse_args()
    df, regional = load(a.baselines)
    print(f"{len(df)} rows; spatial folds scored against "
          f"{'their own region' if regional else 'the whole landscape'}\n")

    summary = (df.groupby(GROUP + ["label"])[["auc"] + SHARES]
                 .agg(["mean", "std", "count"]))
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    for q in ("10", "20"):
        summary[f"gain_{q}"] = 1 - summary[f"area_{q}_mean"] / summary[f"sites_{q}_mean"]
    pd.set_option("display.width", 220)
    show = summary[GROUP + ["label", "auc_count", "auc_mean", "auc_std",
                            "area_10_mean", "sites_10_mean", "gain_10", "gain_20"]]
    print(show.round(3).to_string(index=False))

    rows = []
    lamap_buffers = df.loc[df["model"] == "lamap", "buffer_km"].unique()
    for keys, d in df[df["buffer_km"].isin(lamap_buffers)].groupby(GROUP):
        labels = set(d["label"])
        for lamap_label in ("lamap_all", "lamap_20"):
            for other in ("maxent", "lr"):
                if not {lamap_label, other} <= labels:
                    continue
                for measure in MEASURES:
                    p = pairs(d, other, lamap_label, measure)   # test(): (ref, all)
                    if len(p) < 5:
                        continue
                    t = test(p)
                    rows.append(dict(zip(GROUP, keys), lamap=lamap_label, other=other,
                                     measure=measure, n=t["n"], lamap_mean=t["all_mean"],
                                     other_mean=t["ref_mean"], lamap_wins=t["wins"],
                                     p=t["p"]))
    tests = pd.DataFrame(rows)
    if len(tests):
        tests["p_holm"] = np.nan
        for measure in ("auc", "sites_20"):
            family = (tests["lamap"] == "lamap_all") & (tests["measure"] == measure)
            tests.loc[family, "p_holm"] = holm(tests.loc[family, "p"].to_numpy())
        print("\nPaired tests (lamap_mean vs other_mean; wins = folds where LAMAP is higher)")
        print(tests.round(4).to_string(index=False))

    if a.cv is not None:
        print()
        check(df, a.cv)

    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(a.output, index=False)
        if len(tests):
            tests.to_csv(a.output.with_name(a.output.stem + "_tests.csv"), index=False)
        print(f"-> {a.output}")


if __name__ == "__main__":
    main()
