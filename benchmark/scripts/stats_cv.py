#!/usr/bin/env python3
"""
Paired Wilcoxon signed-rank tests of k = all sites against a reference k.

UNITS OF PAIRING
----------------
Spatial folds: one pair per distinct test fold (cv_summary.distinct), 30 on
Cyprus and 17 on Sagalassos. Random folds: one pair per partition (the mean
AUC over its five folds), since random folds of different partitions overlap
in their test clusters and are not independent; this leaves 10 pairs.

The test is two-sided. p-values are Holm-adjusted over the landscape x input x
task tests of one buffer. Scoring follows cv_summary.load. On Cyprus terrain the scattered northern fold
(below chance at k = 5 without a buffer) is also tested without it.

Usage:
    python benchmark/scripts/stats_cv.py --results results/cv \\
        --ref-k 20 --buffer 4 --output results/cv/stats_k20_vs_all.csv
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_summary import distinct, load                                # noqa: E402

# The frozen results, or the copy PYLAMAP_FROZEN points to.
FROZEN = Path(os.environ.get("PYLAMAP_FROZEN", "PATTERNS/frozen_results"))

DATASETS = ["cyprus", "sagalassos"]
MODALITIES = {"dem": "Terrain", "landsat_rns": "Landsat"}
OUTLIER_AUC = 0.35


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results", type=Path, default=FROZEN / "cross_validation")
    p.add_argument("--ref-k", type=int, default=20)
    p.add_argument("--buffer", type=float, nargs="+", default=[4.0])
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


def outlier_folds(df, area):
    """Folds below chance at k = 5 without a buffer, on terrain."""
    b0 = df[(df.dataset == area) & (df.modality == "dem") & (df.protocol == "spatial")
            & (df.buffer_km == 0) & (df.k == 5)]
    return set(map(tuple, b0.loc[b0.auc < OUTLIER_AUC, ["partition", "fold"]].values))


def spatial_pairs(df, area, modality, buffer_km, ref_k, drop=frozenset()):
    """AUC at ref_k and at all sites, one row per distinct spatial test fold
    (df already reduced by cv_summary.distinct)."""
    d = df[(df.dataset == area) & (df.modality == modality) & (df.protocol == "spatial")
           & (df.buffer_km == buffer_km)]
    d = d[~d.set_index(["partition", "fold"]).index.isin(list(drop))]
    m = d[d.k.isin([ref_k, 0])].pivot_table(index=["partition", "fold"], columns="k",
                                            values="auc")
    return m[[ref_k, 0]].to_numpy()


def random_pairs(df, area, modality, ref_k):
    """Partition-mean AUC at ref_k and at all sites, one row per partition."""
    d = df[(df.dataset == area) & (df.modality == modality) & (df.protocol == "uniform")]
    m = d[d.k.isin([ref_k, 0])].groupby(["partition", "k"])["auc"].mean().unstack("k")
    return m[[ref_k, 0]].to_numpy()


def test(pairs):
    # Fold values are means and ratios of counts, so differences that are equal in exact
    # arithmetic can differ in the last bits with the order of summation. Rounding to 12
    # decimals makes such differences tie, as they should, whatever library sums them.
    pairs = np.round(np.asarray(pairs, dtype=float), 12)
    ref, all_sites = pairs[:, 0], pairs[:, 1]
    diff = all_sites - ref
    stat, p = wilcoxon(all_sites, ref, alternative="two-sided")
    return dict(n=len(diff), ref_mean=ref.mean(), all_mean=all_sites.mean(),
                median_diff=float(np.median(diff)), wins=int((diff > 0).sum()),
                statistic=float(stat), p=float(p))


def holm(p):
    """Holm step-down adjustment."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def main():
    a = parse_args()
    df, regional = load(a.results)
    df = distinct(df, a.results)
    rows = []
    for buffer_km in a.buffer:
        block = []
        for area in DATASETS:
            for modality, label in MODALITIES.items():
                base = dict(landscape=area, input=label, buffer_km=buffer_km,
                            ref_k=a.ref_k, scoring="regional" if regional else "landscape")
                block.append({**base, "task": "Extrapolation", "pairing": "distinct fold",
                              **test(spatial_pairs(df, area, modality, buffer_km,
                                                   a.ref_k))})
                block.append({**base, "task": "Survey completion", "pairing": "partition",
                              "buffer_km": np.nan,
                              **test(random_pairs(df, area, modality, a.ref_k))})
        for r, adj in zip(block, holm([r["p"] for r in block])):
            r["p_holm"] = adj
        rows += block
        drop = outlier_folds(df, "cyprus")
        extra = test(spatial_pairs(df, "cyprus", "dem", buffer_km, a.ref_k, drop))
        rows.append(dict(landscape="cyprus", input="Terrain", buffer_km=buffer_km,
                         ref_k=a.ref_k, scoring="regional" if regional else "landscape",
                         task="Extrapolation without outlier fold",
                         pairing="distinct fold", p_holm=np.nan, **extra))

    out = pd.DataFrame(rows)
    # Survey completion does not depend on the buffer; keep one row per test.
    out = out.drop_duplicates(subset=["landscape", "input", "task", "buffer_km", "ref_k",
                                      "n", "statistic", "p"])
    pd.set_option("display.width", 200)
    print(out[["landscape", "input", "task", "buffer_km", "n", "ref_mean", "all_mean",
               "median_diff", "wins", "p", "p_holm"]].round(4).to_string(index=False))
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(a.output, index=False)
        print(f"-> {a.output}")


if __name__ == "__main__":
    main()
