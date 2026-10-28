"""
One averaging rule for every cross-validation table, figure and test.

Spatial folds: K-means converges to the same division from different seeds,
and distinct partitions can still share a fold, the same clusters held out
together. A shared fold has the same test and the same training clusters, so
its surface and AUC are identical; it is kept once, at its first occurrence
in partition order. Random folds never repeat, and all of them are kept.
Means, spreads and paired tests are then taken over these folds.

Spatial folds are scored against their own region's negatives (auc_regional)
when the results carry that column, and against the whole landscape
otherwise; `regional` reports which.
"""

import glob
from pathlib import Path

import pandas as pd

KEY = ["dataset", "modality", "partition", "fold"]


def load(results, weightfun="none"):
    """cv_results rows of one weighting ('none' or 'exponential'), and whether
    spatial folds carry the regional score."""
    results = Path(results)
    df = pd.concat(pd.read_csv(f, keep_default_na=False, na_values=[""])
                   for f in glob.glob(str(results / "*" / "*" / "cv_results.csv")))
    df["wf"] = df["weightfun"].str.split(":").str[0]
    if weightfun is not None:
        df = df[df["wf"] == weightfun].copy()
    regional = "auc_regional" in df.columns and df["auc_regional"].notna().any()
    if regional:
        spatial = df["protocol"] == "spatial"
        df.loc[spatial, "auc"] = df.loc[spatial, "auc_regional"]
    return df, regional


def fold_members(results, protocol, dataset, modality, partition):
    path = next(Path(results).glob(
        f"{protocol}/{dataset}_*_{modality}/folds_{protocol}_{partition}.csv"))
    f = pd.read_csv(path)
    return {fold: frozenset(g["cluster"]) for fold, g in f.groupby("fold")}


def distinct(df, results):
    """Drop spatial rows whose (dataset, modality, test clusters) repeat."""
    keep, first = [], {}
    for (dataset, modality, partition), g in df[df.protocol == "spatial"].groupby(
            ["dataset", "modality", "partition"], sort=True):
        members = fold_members(results, "spatial", dataset, modality, partition)
        for fold in sorted(g["fold"].unique()):
            ident = (dataset, modality, members[fold])
            first.setdefault(ident, (partition, fold))
            if first[ident] == (partition, fold):
                keep.append((dataset, modality, partition, fold))
    keep = pd.MultiIndex.from_tuples(keep, names=KEY)
    sp = df[df.protocol == "spatial"]
    sp = sp[sp.set_index(KEY).index.isin(keep)]
    return pd.concat([df[df.protocol != "spatial"], sp])
