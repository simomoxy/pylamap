#!/usr/bin/env python3
"""
Every cross-validation, reference-model and gain number the paper quotes,
recomputed from the shipped results.

SOURCES
-------
Under PATTERNS/frozen_results (benchmark/scripts/freeze_results.py):
cross_validation/      run_cv.py, the main grid (unweighted and exponential)
reference_models/      run_baselines.py, LAMAP recomputed with MaxEnt and LR
landsat_bands/         run_cv.py, the Landsat band comparison (seed 0, k = 15)
inputs_metadata/       grids, land cells and tags of the input rasters, and
                       the scene metadata of the Landsat composites
environment/           package versions of the reference-model runs
data/cyprus            the Cyprus inputs (counts of sites and cells, the
                       Landsat composite's scene count, curvature's spread)

Means, folds and tests follow the paper's tables: cv_summary.distinct for the
spatial folds, stats_cv.test for the paired Wilcoxon tests with Holm over the
eight k = 20 against all-sites tests, analyse_baselines.load for the reference
models with Holm over the 16 tests of LAMAP with all sites against MaxEnt and
LR, per measure. Each value is rounded to the decimals the paper quotes.

OUTPUT
------
One line per quoted number: section | quoted text | paper | recomputed |
OK, MISMATCH, or NO SOURCE where no shipped file carries the number. The exit
status is 1 when any line is a MISMATCH.

Usage (from the repository root):
    python benchmark/scripts/check_numbers_cv.py
"""

import argparse
import glob
import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_baselines import GROUP, SHARES, load as load_baselines, pairs  # noqa: E402
from cv_summary import distinct, load as load_cv                          # noqa: E402
from stats_cv import holm, outlier_folds, random_pairs, spatial_pairs, test  # noqa: E402
import table_cv_grid                                                      # noqa: E402
from table_baselines import holm_auc                                      # noqa: E402
from table_main import cells as table_cells                               # noqa: E402

AREAS = ["cyprus", "sagalassos"]
INPUTS = ["dem", "landsat_rns"]
DATASET_DIR = {"cyprus": "cyprus_hellenistic", "sagalassos": "sagalassos_roman_imperial"}


# --------------------------------------------------------------------------
# Comparison and report
# --------------------------------------------------------------------------

FROZEN = Path(os.environ.get("PYLAMAP_FROZEN", "PATTERNS/frozen_results"))


def present(r, areas):
    """The landscapes of areas (a list or a dict keyed by landscape) not withheld."""
    if isinstance(areas, dict):
        return {a: v for a, v in areas.items() if a not in r.withheld}
    return [a for a in areas if a not in r.withheld]


def input_meta(name):
    return json.loads((FROZEN / "inputs_metadata" / f"{name}.json").read_text())


class Report:
    """Rows of quoted text, paper value, recomputed value and status.

    withheld names the landscapes absent from the results (the public deposit
    holds no Sagalassos result). Their numbers, and numbers pooled over both
    landscapes (both=True), are reported as WITHHELD instead of computed.
    """

    def __init__(self, withheld=()):
        self.rows = []
        self.withheld = tuple(withheld)

    def add(self, section, text, paper, value, fmt=None, both=False):
        """Compare a quoted string with a recomputed value formatted alike.

        value is a callable, evaluated here. fmt defaults to the paper's
        decimals; a leading + or - in the paper string formats the value with
        its sign.
        """
        if self.withheld and (both or any(w in text.lower() for w in self.withheld)):
            self.rows.append((section, text, paper, "--", "WITHHELD"))
            return
        value = value()
        if value is None:
            self.rows.append((section, text, paper, "--", "NO SOURCE"))
            return
        if isinstance(value, str):
            got = value
        else:
            if fmt is None:
                p = paper.lstrip("+-")
                decimals = len(p.split(".")[1]) if "." in p else 0
                sign = "+" if paper[:1] in "+-" else ""
                fmt = f"{{:{sign}.{decimals}f}}"
            got = fmt.format(value)
            if "," in paper:
                got = f"{int(round(value)):,}"
        self.rows.append((section, text, paper, got, "OK" if got == paper else "MISMATCH"))

    def none(self, section, text, paper, note):
        self.rows.append((section, text, paper, note, "NO SOURCE"))

    def print(self):
        w = [max(len(str(r[i])) for r in self.rows) for i in range(5)]
        for r in self.rows:
            print(" | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))
        n = pd.Series([r[4] for r in self.rows]).value_counts()
        print(f"\n{n.get('OK', 0)} OK, {n.get('MISMATCH', 0)} MISMATCH, "
              f"{n.get('NO SOURCE', 0)} NO SOURCE"
              + (f", {n.get('WITHHELD', 0)} WITHHELD" if self.withheld else ""))
        return n.get("MISMATCH", 0)


def p_text(p, decimals=3):
    return "<0.001" if p < 0.001 else f"{p:.{decimals}f}"


# --------------------------------------------------------------------------
# k = 20 against all sites (Table 1 and the text around it)
# --------------------------------------------------------------------------

def main_cells(df, results, tests_file="table_main_tests.csv"):
    """Table 1 cells keyed (modality, area, task), task 'extrapolation' or 'survey'."""
    task = {"Extrapolation": "extrapolation", "Survey completion": "survey"}
    return {(c["modality"], c["area"], task[c["task"]]): c
            for c in table_cells(df, results, tests_file=tests_file)}


def load_landscape_scored(results):
    """cv_results, unweighted, with spatial folds scored against the whole landscape."""
    df = pd.concat(pd.read_csv(f, keep_default_na=False, na_values=[""])
                   for f in glob.glob(str(Path(results) / "*" / "*" / "cv_results.csv")))
    df["wf"] = df["weightfun"].str.split(":").str[0]
    return distinct(df[df["wf"] == "none"].copy(), results)


def check_main(r, cv):
    df, _ = load_cv(cv)
    df = distinct(df, cv)
    c = main_cells(df, cv)
    s = "Results CV"
    t = c["dem", "cyprus", "extrapolation"]
    r.add(s, "Cyprus spatial all - k20", "+0.020", lambda: t["all"] - t["ref"])
    r.add(s, "Cyprus spatial k20", "0.696", lambda: t["ref"])
    r.add(s, "Cyprus spatial all", "0.717", lambda: t["all"])
    r.add(s, "Cyprus spatial won", "19 of 30", lambda: f"{t['won']} of {t['n']}")
    r.add(s, "Cyprus spatial p", "0.456", lambda: t["p_holm"])
    t = c.get(("dem", "sagalassos", "extrapolation"), {})
    r.add(s, "Sagalassos spatial all - k20", "+0.011", lambda: t["all"] - t["ref"])
    r.add(s, "Sagalassos spatial k20", "0.682", lambda: t["ref"])
    r.add(s, "Sagalassos spatial all", "0.694", lambda: t["all"])
    r.add(s, "Sagalassos spatial won", "10 of 17", lambda: f"{t['won']} of {t['n']}")
    r.add(s, "Sagalassos spatial p", "0.612", lambda: t["p_holm"])
    t = c["dem", "cyprus", "survey"]
    r.add(s, "Cyprus survey all - k20", "-0.004", lambda: t["all"] - t["ref"])
    r.add(s, "Cyprus survey k20", "0.796", lambda: t["ref"])
    r.add(s, "Cyprus survey all", "0.793", lambda: t["all"])
    r.add(s, "Cyprus survey won", "15 of 50", lambda: f"{t['won']} of {t['n']}")
    r.add(s, "Cyprus survey p", "0.258", lambda: t["p_holm"])
    t = c.get(("dem", "sagalassos", "survey"), {})
    r.add(s, "Sagalassos survey all - k20", "-0.033", lambda: t["all"] - t["ref"])
    r.add(s, "Sagalassos survey k20", "0.731", lambda: t["ref"])
    r.add(s, "Sagalassos survey all", "0.698", lambda: t["all"])
    r.add(s, "Sagalassos survey won", "0 of 50", lambda: f"{t['won']} of {t['n']}")
    r.add(s, "Sagalassos survey p", "0.014", lambda: t["p_holm"])
    r.add("Methods tests", "Holm floor, survey completion (Sagalassos terrain)", "0.014", lambda: t["p_holm"])

    # Same spatial folds scored against the whole landscape.
    land = main_cells(load_landscape_scored(cv), cv, "table_main_tests_landscape.csv")
    t = land["dem", "cyprus", "extrapolation"]
    regional_gap = c["dem", "cyprus", "extrapolation"]["all"] - c["dem", "cyprus", "extrapolation"]["ref"]
    r.add(s, "landscape-scored Cyprus terrain all - k20", "+0.047", lambda: t["all"] - t["ref"])
    r.add(s, "landscape-scored Cyprus terrain p", "0.001", lambda: t["p_holm"])
    r.add("Discussion", "landscape scoring more than doubles the advantage", "True",
          lambda: str(bool((t["all"] - t["ref"]) > 2 * regional_gap)))

    # The scattered northern fold.
    drop = outlier_folds(df, "cyprus")
    without = spatial_pairs(df, "cyprus", "dem", 4.0, 20, drop)
    gap = without[:, 1].mean() - without[:, 0].mean()
    # The fold occurs as two distinct variants that share 18 of their 19
    # clusters (Supplement, per-fold figure); both are dropped.
    r.add("Supplement", "variants of the northern fold", "2", lambda: str(len(drop)))
    r.add(s, "without outlier: all - k20", "+0.013", lambda: gap)
    r.add(s, "without outlier: k20", "0.705", lambda: without[:, 0].mean())
    r.add(s, "without outlier: all", "0.718", lambda: without[:, 1].mean())
    share = 1 - gap / regional_gap
    r.add(s, f"share of advantage from the fold, {share:.2f}, is 'about a third' (0.28-0.40)",
          "True", lambda: str(bool(0.28 <= share <= 0.40)))
    sizes = set()
    for partition, fold in drop:
        members = pd.read_csv(next(Path(cv).glob(
            f"spatial/cyprus_*_dem/folds_spatial_{partition}.csv")))
        sizes.add(int((members["fold"] == fold).sum()))
    n_clusters = ",".join(map(str, sorted(sizes)))
    r.add(s, "outlier fold clusters", "19", lambda: n_clusters)
    r.add("Discussion", "outlier fold clusters", "19", lambda: n_clusters)

    # Landsat cells quoted in the text.
    t = c["landsat_rns", "cyprus", "extrapolation"]
    r.add(s, "Cyprus Landsat spatial k20", "0.576", lambda: t["ref"])
    r.add(s, "Cyprus Landsat spatial all", "0.616", lambda: t["all"])
    r.add(s, "Cyprus Landsat spatial won", "24 of 30", lambda: f"{t['won']} of {t['n']}")
    r.add(s, "Cyprus Landsat spatial p", "<0.001", lambda: p_text(t["p_holm"]))
    t = c["landsat_rns", "cyprus", "survey"]
    r.add(s, "Cyprus Landsat survey k20", "0.659", lambda: t["ref"])
    r.add(s, "Cyprus Landsat survey all", "0.689", lambda: t["all"])
    r.add(s, "Cyprus Landsat survey won", "42 of 50", lambda: f"{t['won']} of {t['n']}")
    r.add(s, "Cyprus Landsat survey p", "0.014", lambda: t["p_holm"])
    t = c.get(("landsat_rns", "sagalassos", "survey"), {})
    r.add(s, "Sagalassos Landsat survey k20", "0.605", lambda: t["ref"])
    r.add(s, "Sagalassos Landsat survey all", "0.596", lambda: t["all"])
    r.add(s, "Sagalassos Landsat survey won", "21 of 50", lambda: f"{t['won']} of {t['n']}")
    r.add(s, "Sagalassos Landsat survey p", "0.049", lambda: t["p_holm"])
    return df


# --------------------------------------------------------------------------
# Landsat band comparison
# --------------------------------------------------------------------------

def check_bands(r, bands_dir):
    s = "Results CV (bands)"
    mean = {}
    for area, prefix in present(r, DATASET_DIR).items():
        for variant in ("landsat", "landsat_rns", "landsat_pca3"):
            d = pd.read_csv(Path(bands_dir) / f"{prefix}_{variant}" / "cv_results.csv")
            d = d[(d["seed"] == 0) & (d["k"] == 15) & (d["weightfun"] == "none")]
            mean[area, variant, "survey"] = d.loc[d.protocol == "uniform", "auc"].mean()
            mean[area, variant, "extrapolation"] = d.loc[
                (d.protocol == "spatial") & (d.buffer_km == 4.0), "auc_regional"].mean()
    r.add(s, "Cyprus RNS - all seven, survey", "+0.058",
          lambda: mean["cyprus", "landsat_rns", "survey"] - mean["cyprus", "landsat", "survey"])
    r.add(s, "Cyprus RNS - all seven, extrapolation", "+0.040",
          lambda: mean["cyprus", "landsat_rns", "extrapolation"] - mean["cyprus", "landsat", "extrapolation"])
    r.add(s, "Sagalassos RNS vs all seven: no difference (abs diff < 0.01)", "True",
          lambda: str(bool(max(abs(mean["sagalassos", "landsat_rns", t]
                                   - mean["sagalassos", "landsat", t])
                               for t in ("survey", "extrapolation")) < 0.01)))
    r.add(s, "three PCs below the three-band subset throughout", "True",
          lambda: str(all(mean[a, "landsat_pca3", t] < mean[a, "landsat_rns", t]
                          for a in AREAS for t in ("survey", "extrapolation"))), both=True)

    ev = {}
    for area, prefix in present(r, DATASET_DIR).items():
        tags = input_meta(f"{prefix}_landsat_pca3")["tags"]
        ev[area] = float(tags["EXPLAINED_VARIANCE"].split(",")[0])
        variant = tags["VARIANT"]
    r.add(s, "first PC share of variance, low end (%)", "91", lambda: 100 * min(ev.values()),
          "{:.0f}", both=True)
    r.add(s, "first PC share of variance, high end (%)", "94", lambda: 100 * max(ev.values()),
          "{:.0f}", both=True)
    r.add("Methods Landsat", "PCs scaled to sd", "1,000",
          lambda: float(variant.rsplit("sd ", 1)[1]))
    try:
        from run_cv import landsat_variant
        n_fit = inspect.signature(landsat_variant).parameters["n_fit"].default
        r.add("Methods Landsat", "PCA fitted on land cells", "200,000", lambda: float(n_fit))
    except Exception as exc:                                       # noqa: BLE001
        r.none("Methods Landsat", "PCA fitted on land cells", "200,000", f"run_cv: {exc}")


# --------------------------------------------------------------------------
# Sensitivity: k, buffer and weighting
# --------------------------------------------------------------------------

def check_sensitivity(r, cv):
    s = "Results sensitivity"
    none, _ = table_cv_grid.load(cv, "none")
    expo, _ = table_cv_grid.load(cv, "exponential")
    m0, _ = table_cv_grid.cells(none)
    m1, _ = table_cv_grid.cells(expo)

    def g(m, area, mod, prot, b, k):
        return m[(area, mod, prot, b, k)]

    sp = lambda m, a, mod, k, b=4.0: g(m, a, mod, "spatial", b, k)       # noqa: E731
    un = lambda m, a, mod, k: g(m, a, mod, "uniform", 0.0, k)            # noqa: E731
    r.add(s, "Cyprus terrain spatial k5", "0.650", lambda: sp(m0, "cyprus", "dem", "5"))
    r.add(s, "Cyprus terrain spatial k20", "0.696", lambda: sp(m0, "cyprus", "dem", "20"))
    r.add(s, "Cyprus terrain spatial all", "0.717", lambda: sp(m0, "cyprus", "dem", "0"))
    for area, vals in (("cyprus", ("0.581", "0.576", "0.616")),
                       ("sagalassos", ("0.579", "0.558", "0.574"))):
        for k, v in zip(("5", "20", "0"), vals):
            r.add(s, f"{area} Landsat spatial k={k}", v, lambda: sp(m0, area, "landsat_rns", k))
    flat = lambda: [sp(m0, "sagalassos", "dem", k) for k in ("5", "10", "15", "20")]  # noqa: E731
    r.add(s, "Sagalassos terrain spatial k5..20 low", "0.678", lambda: min(flat()))
    r.add(s, "Sagalassos terrain spatial k5..20 high", "0.689", lambda: max(flat()))
    r.add(s, "Sagalassos terrain spatial all", "0.694", lambda: sp(m0, "sagalassos", "dem", "0"))

    ks = ("5", "10", "15", "20")
    cy = {k: un(m0, "cyprus", "dem", k) for k in ks}
    best = max(cy, key=cy.get)
    r.add(s, "Cyprus terrain random peak k", "10", lambda: best)
    r.add(s, "Cyprus terrain random peak", "0.805", lambda: cy[best])
    r.add(s, "Cyprus terrain random all", "0.793", lambda: un(m0, "cyprus", "dem", "0"))
    sg = lambda: {k: un(m0, "sagalassos", "dem", k) for k in ks}         # noqa: E731
    top = lambda: max(round(v, 3) for v in sg().values())                 # noqa: E731
    r.add(s, "Sagalassos terrain random peak ks", "10-15",
          lambda: "-".join(k for k, v in sg().items() if round(v, 3) == top()))
    r.add(s, "Sagalassos terrain random peak", "0.739", lambda: top())
    r.add(s, "Sagalassos terrain random all", "0.698", lambda: un(m0, "sagalassos", "dem", "0"))
    cl = [un(m0, "cyprus", "landsat_rns", k) for k in ("5", "10", "15", "20", "0")]
    r.add(s, "Cyprus Landsat random rises with k", "True", lambda: str(bool(np.all(np.diff(cl) > 0))))
    r.add(s, "Cyprus Landsat random k5", "0.607", lambda: cl[0])
    r.add(s, "Cyprus Landsat random all", "0.689", lambda: cl[-1])

    for area, k, b, v in (("cyprus", "20", 0.0, "0.679"), ("cyprus", "20", 8.0, "0.666"),
                          ("sagalassos", "20", 0.0, "0.677"), ("sagalassos", "20", 8.0, "0.665"),
                          ("cyprus", "0", 0.0, "0.718"), ("cyprus", "0", 8.0, "0.713"),
                          ("sagalassos", "0", 0.0, "0.696"), ("sagalassos", "0", 8.0, "0.694")):
        r.add(s, f"{area} terrain k={k} buffer {b:g} km", v, lambda: sp(m0, area, "dem", k, b))
    for area in AREAS:
        r.add(s, f"{area} terrain k20 lowest at 8 km", "True",
              lambda: str(min((0.0, 1.0, 2.0, 4.0, 8.0),
                              key=lambda b: sp(m0, area, "dem", "20", b)) == 8.0))

    # Training clusters removed by the 8 km buffer, over the distinct spatial folds.
    df, _ = load_cv(cv)
    df = distinct(df, cv)
    raw = pd.concat(pd.read_csv(f) for f in glob.glob(str(Path(cv) / "*" / "*" / "cv_results.csv")))
    for area, removed, total in (("cyprus", "29", "76"), ("sagalassos", "31", "102")):
        d = df[(df.dataset == area) & (df.modality == "dem")
               & (df.protocol == "spatial") & (df.buffer_km == 8.0)
               & (df.k == 20) & (df.weightfun == "none")]
        r.add(s, f"{area} clusters removed at 8 km, mean over distinct folds", removed,
              lambda: d.n_buffered_clusters.mean(), "{:.0f}")
        r.add(s, f"{area} training clusters before the buffer (mean)", total,
              lambda: (d.n_train_clusters + d.n_buffered_clusters).mean(), "{:.0f}")

    # Exponential weighting against unweighted.
    diff = {}
    for area in present(r, AREAS):
        for mod in INPUTS:
            diff[area, mod, "survey"] = [un(m1, area, mod, k) - un(m0, area, mod, k)
                                        for k in ("5", "10", "15", "20", "0")]
            diff[area, mod, "extrapolation"] = [sp(m1, area, mod, k) - sp(m0, area, mod, k)
                                               for k in ("5", "10", "15", "20", "0")]
    sv = [v for key, d in diff.items() if key[2] == "survey" for v in d]
    r.add(s, "weighting helps survey completion at every k", "True", lambda: str(bool(min(sv) > 0)),
          both=True)
    d = diff["cyprus", "dem", "survey"]
    r.add(s, "Cyprus terrain survey gain, largest", "+0.016", lambda: max(d))
    r.add(s, "Cyprus terrain survey gain at k", "20", lambda: ("5", "10", "15", "20", "all")[int(np.argmax(d))])
    d = diff["cyprus", "landsat_rns", "survey"]
    r.add(s, "Cyprus Landsat survey gain, largest", "+0.059", lambda: max(d))
    r.add(s, "Cyprus Landsat survey gain at k", "20", lambda: ("5", "10", "15", "20", "all")[int(np.argmax(d))])
    d = diff.get(("sagalassos", "dem", "survey"), []) + diff.get(("sagalassos", "landsat_rns", "survey"), [])
    r.add(s, "Sagalassos survey gain, smallest", "+0.001", lambda: min(d))
    r.add(s, "Sagalassos survey gain, largest", "+0.044", lambda: max(d))
    ex = [v for key, d in diff.items() if key[2] == "extrapolation"
          and key[:2] != ("sagalassos", "landsat_rns") for v in d]
    r.add(s, "weighting effect on extrapolation, lowest", "-0.006", lambda: min(ex), both=True)
    r.add(s, "weighting effect on extrapolation, highest", "+0.007", lambda: max(ex), both=True)
    d = diff.get(("sagalassos", "landsat_rns", "extrapolation"), [])
    r.add(s, "Sagalassos Landsat extrapolation, lowest", "+0.004", lambda: min(d))
    r.add(s, "Sagalassos Landsat extrapolation, highest", "+0.030", lambda: max(d))

    for area, v in (("cyprus", "0.815"), ("sagalassos", "0.746")):
        if area in r.withheld:
            for text in ("best AUC of the grid", "best AUC is weighted survey completion at k",
                         "weighted survey best"):
                r.add(s, f"{area} terrain {text}", v, lambda: None)
            continue
        w = {k: un(m1, area, "dem", k) for k in ("5", "10", "15", "20", "0")}
        k = max(w, key=w.get)
        grid = max(max(m.loc[(area, "dem")]) for m in (m0, m1))
        r.add(s, f"{area} terrain best AUC of the grid", v, lambda: grid)
        r.add(s, f"{area} terrain best AUC is weighted survey completion at k", "15", lambda: k)
        r.add(s, f"{area} terrain weighted survey best", v, lambda: w[k])


# --------------------------------------------------------------------------
# Reference models and Kvamme's gain
# --------------------------------------------------------------------------

def check_baselines(r, baselines):
    df, _ = load_baselines(baselines)
    df = df[df["buffer_km"].isin([0.0, 4.0])]
    mean = df.groupby(GROUP + ["label"])[["auc", "auc_landscape"] + SHARES].mean()
    for q in ("10", "20"):
        mean[f"gain_{q}"] = 1 - mean[f"area_{q}"] / mean[f"sites_{q}"]
    auc_t = holm_auc(df, baselines, "auc").set_index(GROUP + ["other"])
    gain_t = holm_auc(df, baselines, "sites_20").set_index(GROUP + ["other"])
    key = {("cyprus", "dem", "spatial"): ("cyprus", "dem", "spatial", 4.0)}

    def k(area, mod, task):
        prot = "spatial" if task == "extrapolation" else "uniform"
        return (area, mod, prot, 4.0 if prot == "spatial" else 0.0)

    s = "Results reference"
    for (area, mod, task), vals, ps in (
            (("sagalassos", "dem", "extrapolation"), ("0.694", "0.639", "0.611"), ("0.001", "0.001")),
            (("sagalassos", "dem", "survey"), ("0.698", "0.678", "0.641"), ("0.027", "0.027")),
            (("cyprus", "dem", "extrapolation"), ("0.717", "0.693", "0.695"), ("0.18", "0.21")),
            (("cyprus", "dem", "survey"), ("0.793", "0.807", "0.808"), ("0.027", "0.027")),
            (("cyprus", "landsat_rns", "survey"), ("0.689", "0.747", "0.706"), ("0.027", "0.027")),
            (("sagalassos", "landsat_rns", "survey"), ("0.596", "0.686", "0.677"), ("0.027", "0.027")),
            (("cyprus", "landsat_rns", "extrapolation"), ("0.616", "0.626", "0.576"), ("0.37", "0.12")),
            (("sagalassos", "landsat_rns", "extrapolation"), ("0.574", "0.657", "0.660"), ("0.027", "0.027"))):
        g = k(area, mod, task)
        tag = f"{area} {mod} {task}"
        for label, v in zip(("lamap_all", "maxent", "lr"), vals):
            r.add(s, f"{tag} AUC {label}", v, lambda: mean.loc[g + (label,), "auc"])
        for other, v in zip(("maxent", "lr"), ps):
            r.add(s, f"{tag} AUC p vs {other}", v, lambda: auc_t.loc[g + (other,), "p_holm"])
    g = k("cyprus", "dem", "survey")
    for other, v in (("maxent", "0.015"), ("lr", "0.015")):
        r.add(s, f"Cyprus terrain survey margin of {other}", v,
              lambda: mean.loc[g + (other,), "auc"] - mean.loc[g + ("lamap_all",), "auc"])
    r.add("Methods tests", "reference comparison won on all 10 partitions (Sagalassos terrain)", "0.027",
          lambda: auc_t.loc[k("sagalassos", "dem", "survey") + ("maxent",), "p_holm"])

    # Ranking under whole-landscape scoring of the spatial folds.
    changed = []
    for area in present(r, AREAS):
        for mod in INPUTS:
            g = k(area, mod, "extrapolation")
            order = lambda col: tuple(sorted(("lamap_all", "maxent", "lr"),       # noqa: E731
                                             key=lambda l: -mean.loc[g + (l,), col]))
            if order("auc") != order("auc_landscape"):
                changed.append(f"{area} {mod}")
    r.add(s, "ranking changes under landscape scoring only on", "cyprus landsat_rns",
          lambda: ", ".join(changed), both=True)
    g = k("cyprus", "landsat_rns", "extrapolation")
    r.add(s, "landscape-scored Cyprus Landsat extrapolation LR", "0.689",
          lambda: mean.loc[g + ("lr",), "auc_landscape"])
    r.add(s, "landscape-scored Cyprus Landsat extrapolation LAMAP", "0.683",
          lambda: mean.loc[g + ("lamap_all",), "auc_landscape"])

    s = "Results gain"
    for (area, mod, task), vals, ps in (
            (("sagalassos", "dem", "extrapolation"), ("0.56", "0.46", "0.33"), ("0.015", "0.008")),
            (("sagalassos", "dem", "survey"), ("0.56", "0.48", "0.40"), ("0.027", "0.027")),
            (("cyprus", "landsat_rns", "survey"), ("0.46", "0.59", "0.49"), ("0.027", "0.027")),
            (("sagalassos", "landsat_rns", "survey"), ("0.30", "0.54", "0.52"), ("0.027", "0.027")),
            (("sagalassos", "landsat_rns", "extrapolation"), ("0.31", "0.48", "0.46"), ("0.093", "0.40")),
            (("cyprus", "landsat_rns", "extrapolation"), ("0.32", "0.41", "0.21"), ("0.087", "0.087")),
            (("cyprus", "dem", "survey"), ("0.64", "0.68", "0.68"), ("0.027", "0.027"))):
        g = k(area, mod, task)
        tag = f"{area} {mod} {task}"
        for label, v in zip(("lamap_all", "maxent", "lr"), vals):
            r.add(s, f"{tag} gain20 {label}", v, lambda: mean.loc[g + (label,), "gain_20"])
        for other, v in zip(("maxent", "lr"), ps):
            r.add(s, f"{tag} gain20 p vs {other}", v, lambda: gain_t.loc[g + (other,), "p_holm"])
    r.add(s, "Cyprus Landsat extrapolation gain20 k=20", "0.08",
          lambda: mean.loc[k("cyprus", "landsat_rns", "extrapolation") + ("lamap_20",), "gain_20"])
    r.add(s, "Cyprus terrain survey gain20 k=20", "0.68",
          lambda: mean.loc[k("cyprus", "dem", "survey") + ("lamap_20",), "gain_20"])

    fitted = df[df["model"].isin(["maxent", "lr"])]
    bg = fitted["n_bg"].unique()
    r.add("Methods reference", "pseudo-absences", "10,000", lambda: float(bg[0]) if len(bg) == 1 else None)
    env = json.loads((FROZEN / "environment/versions.json").read_text())["reference_models"]
    r.add("Methods reference", "elapid version", "1.0.4", lambda: env["elapid"])
    r.add("Methods reference", "scikit-learn version", "1.9.1", lambda: env["scikit-learn"])


# --------------------------------------------------------------------------
# Counts: sites, clusters, cells, folds, surfaces
# --------------------------------------------------------------------------

def land_cells(path):
    from pylamap.utils_common import land_mask
    with rasterio.open(path) as src:
        return int(land_mask(src.read()).sum()), src.shape, src.res


def check_counts(r, cv, data):
    s = "Methods data"
    raw = pd.concat(pd.read_csv(f) for f in glob.glob(str(Path(cv) / "*" / "*" / "cv_results.csv")))
    with rasterio.open(data / "labels/hellenistic_labels_radius=295_with_ids.tif") as src:
        ids = np.unique(src.read(1))
    r.add(s, "cyprus CV sites (Hellenistic label raster)", "167", lambda: str(int((ids > 0).sum())))
    for area, sites, clusters in (("cyprus", "167", "95"), ("sagalassos", "148", "127")):
        if area in r.withheld:
            r.add(s, f"{area} CV sites", sites, lambda: None)
            r.add(s, f"{area} CV clusters", clusters, lambda: None)
            continue
        u = raw[(raw.dataset == area) & (raw.modality == "dem") & (raw.protocol == "uniform")
                & (raw.k == 20) & (raw.weightfun == "none")]
        part = u.partition.iloc[0]
        if area == "sagalassos":
            # No Sagalassos label raster ships; every centre lies on land, so the
            # held-out centres of one random partition count the sites.
            r.add(s, f"{area} CV sites (held-out centres over one partition)", sites,
                  lambda: str(int(u[u.partition == part].n_pos.sum())))
        folds = pd.read_csv(next(Path(cv).glob(f"uniform/{area}_*_dem/folds_uniform_{part}.csv")))
        r.add(s, f"{area} CV clusters", clusters, lambda: str(len(folds)))

    window = data / "multiband/nasadem_bottom_left/bronze_age_multiband_5band.tif"
    n, shape, res = land_cells(window)
    r.add(s, "Cyprus window cells", "2424x2025", lambda: f"{shape[0]}x{shape[1]}")
    r.add(s, "Cyprus window resolution (m)", "26.5", lambda: res[0], "{:.1f}")
    r.add(s, "Cyprus window land cells", "3,154,276", lambda: float(n))
    with rasterio.open(data / "labels/nasadem_bottom_left/bronze_age_labels_radius=295_with_ids.tif") as src:
        ids = np.unique(src.read(1))
    r.add(s, "Bronze Age sites in the window", "105", lambda: str(int((ids > 0).sum())))
    island = data / "multiband/nasadem/bronze_age_multiband_5band.tif"
    n, shape, _ = land_cells(island)
    r.add(s, "island cells", "4847x8101", lambda: f"{shape[0]}x{shape[1]}")
    r.add(s, "island land cells", "13,040,177", lambda: float(n))
    with rasterio.open(data / "labels/nasadem/bronze_age_labels_radius=295_with_ids.tif") as src:
        ids = np.unique(src.read(1))
    r.add(s, "Bronze Age sites on the island", "576", lambda: str(int((ids > 0).sum())))

    sag = {} if "sagalassos" in r.withheld else input_meta("sagalassos_roman_imperial_dem")
    r.add(s, "Sagalassos cells", "1340x2668", lambda: f"{sag['height']}x{sag['width']}")
    r.add(s, "Sagalassos resolution (m)", "30", lambda: sag["resolution"][0], "{:.0f}")
    r.add(s, "Sagalassos land cells", "3,404,859", lambda: float(sag["land_cells"]))

    for area, n_scenes in (("cyprus", "45"), ("sagalassos", "30")):
        r.add("Methods Landsat", f"{area} Landsat scenes", n_scenes,
              lambda: str(len(input_meta(f"{area}_landsat_composite")["scenes"])))

    s = "Methods CV"
    r.add(s, "surfaces in the grid", "8,000", lambda: float(len(raw)), both=True)
    r.add(s, "node-hours of the 8,000 surfaces", "27", lambda: raw.seconds.sum() / 3600, "{:.0f}", both=True)
    r.add("Introduction", "surfaces in the grid", "8,000", lambda: float(len(raw)), both=True)
    r.add("Introduction", "node-hours of the 8,000 surfaces", "27", lambda: raw.seconds.sum() / 3600, "{:.0f}", both=True)
    r.add(s, "random partitions", "10", lambda: str(raw[raw.protocol == "uniform"].groupby("dataset").partition.nunique().max()))
    for area, v in (("cyprus", "8"), ("sagalassos", "4")):
        r.add(s, f"{area} distinct spatial partitions", v,
              lambda: str(raw[(raw.protocol == "spatial") & (raw.dataset == area)].partition.nunique()))
    df, _ = load_cv(cv)
    df = distinct(df, cv)
    for area, v in (("cyprus", "30"), ("sagalassos", "17")):
        d = df[(df.dataset == area) & (df.modality == "dem") & (df.protocol == "spatial")]
        r.add(s, f"{area} distinct spatial folds", v, lambda: str(len(d.groupby(["partition", "fold"]))))
        d = df[(df.dataset == area) & (df.modality == "dem") & (df.protocol == "uniform")]
        r.add(s, f"{area} random folds", "50", lambda: str(len(d.groupby(["partition", "fold"]))))
    r.add(s, "k values", "5,10,15,20,all",
          lambda: ",".join(str(k) if k else "all" for k in sorted(raw.k.unique(), key=lambda k: k or 99)))
    r.add(s, "buffers (km)", "0,1,2,4,8",
          lambda: ",".join(f"{b:g}" for b in sorted(raw[raw.protocol == "spatial"].buffer_km.unique())))
    p_min = wilcoxon(np.arange(1, 11), np.zeros(10), alternative="two-sided").pvalue
    r.add("Methods tests", "smallest two-sided p with 10 pairs (2/1024)", "0.002", lambda: p_min)


# --------------------------------------------------------------------------
# Scaling paragraph: curvature in native units
# --------------------------------------------------------------------------

def check_scaling(r, data):
    from pylamap import LAMAPDataLoader
    from pylamap.utils_common import check_step_resolution, drop_nodata_samples, feature_columns
    stack = data / "multiband/nasadem_bottom_left/bronze_age_multiband_5band.tif"
    labels = data / "labels/nasadem_bottom_left/bronze_age_labels_radius=295_with_ids.tif"
    loader = LAMAPDataLoader(features=None, feature_path=str(stack), label_path=str(labels),
                             dataset="DEM", normalization=None)
    sites = loader.load_data("full")
    bands = feature_columns(sites)
    sites, _ = drop_nodata_samples(sites, bands)
    # Native units: the stack stores curvature x 100; the loader rounds the
    # native values onto the integer grid as it would read them.
    native = np.round(sites["curvature"].to_numpy() / 100)
    e, = check_step_resolution(native[None, :], ["curvature"], warn=False)
    s = "Results scaling"
    r.add(s, "unscaled curvature sd", "0.21", lambda: e["sd"])
    r.add(s, "one-step window in sd", "4.7", lambda: e["window_sd_ratio"])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cv", type=Path, default=FROZEN / "cross_validation")
    p.add_argument("--baselines", type=Path, default=FROZEN / "reference_models")
    p.add_argument("--bands", type=Path, default=FROZEN / "landsat_bands")
    p.add_argument("--data", type=Path, default=Path("data/cyprus"))
    a = p.parse_args()

    found = {d for f in glob.glob(str(a.cv / "*" / "*" / "cv_results.csv"))
             for d in pd.read_csv(f, usecols=["dataset"])["dataset"].unique()}
    r = Report(withheld=[area for area in AREAS if area not in found])
    check_scaling(r, a.data)
    check_main(r, a.cv)
    check_bands(r, a.bands)
    check_sensitivity(r, a.cv)
    check_baselines(r, a.baselines)
    check_counts(r, a.cv, a.data)
    sys.exit(1 if r.print() else 0)


if __name__ == "__main__":
    main()
