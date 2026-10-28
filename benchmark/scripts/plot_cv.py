#!/usr/bin/env python
"""Cross-validation figures for the Patterns manuscript.

    fig_cv_buffer[_landsat].pdf   AUC vs buffer width, one panel per study area;
                                  k = 20 and k = all sites emphasised, with the
                                  interquartile range of fold AUCs as a band;
                                  k = 5, 10, 15 in grey; dashed = random folds.
                                  Panel letters and series names only; the
                                  landscapes, line styles and band are stated
                                  in the caption
    fig_cv_folds.pdf              each distinct spatial test fold, AUC at
                                  k = 20 against k = all sites

Folds follow cv_summary: spatial folds that recur across partitions are kept
once, random folds all. AUC is the mean over these folds, and the band spans
their quartiles.

    python benchmark/scripts/plot_cv.py --results PATTERNS/frozen_results/cross_validation \
        --out PATTERNS/pyLAMAP_Patterns/figures
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_summary import distinct, load as load_cv                      # noqa: E402

# The frozen results, or the copy PYLAMAP_FROZEN points to.
FROZEN = Path(os.environ.get("PYLAMAP_FROZEN", "PATTERNS/frozen_results"))

# Palette and type of the figures. Journal figures use them on white instead
# of the parchment background.
INK, MUTED = "#3D3B30", "#6E6A5A"
TEAL, PERSIMMON, TAUPE = "#2A5D5B", "#EB6424", "#A9A196"
KREF, KALL = TEAL, PERSIMMON
REF_K = 20                         # the largest k R can still compute

MM = 1 / 25.4                      # Cell Press widths: 85, 114, 174 mm
AREAS = [("cyprus", "Cyprus, Hellenistic"),
         ("sagalassos", "Sagalassos, Roman Imperial")]
BUFFERS = [0, 1, 2, 4, 8]


def theme():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "font.family": ["sans-serif", "DejaVu Sans"],
        "font.sans-serif": ["Avenir", "Helvetica Neue", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7.5, "axes.titlelocation": "left",
        "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "legend.frameon": False,
        "pdf.fonttype": 42,
    })


def load(results):
    df, _ = load_cv(results, weightfun=None)
    return distinct(df, results)


def mean_auc(d):
    """Mean over the folds kept by cv_summary.distinct."""
    return d["auc"].mean()


def fig_buffer(df, modality, out):
    d = df[(df.modality == modality) & (df.wf == "none")]
    fig, axes = plt.subplots(1, 2, figsize=(174 * MM, 68 * MM), sharey=True)
    x = np.arange(len(BUFFERS))
    for ax, (area, _), letter in zip(axes, AREAS, "ab"):
        a = d[d.dataset == area]
        ax.set_title(letter)
        ax.set_xticks(x, [str(b) for b in BUFFERS])
        ax.set_xlabel("Buffer (km)")
        if a.empty:
            # Results withheld from the public deposit: the panel stays, empty.
            ax.text(0.5, 0.5, "results withheld\n(protected site locations)", ha="center",
                    va="center", transform=ax.transAxes, color=MUTED)
            ax.set_xlim(axes[0].get_xlim())
            continue
        sp, un = a[a.protocol == "spatial"], a[a.protocol == "uniform"]
        for k in sorted({5, 10, 15, 20} - {REF_K}):
            y = [mean_auc(sp[(sp.k == k) & (sp.buffer_km == b)]) for b in BUFFERS]
            ax.plot(x, y, color=TAUPE, lw=0.8, zorder=1)
        for k, colour, marker, label in ((REF_K, KREF, "^", f"k = {REF_K}"),
                                         (0, KALL, "o", "k = all sites")):
            y = [mean_auc(sp[(sp.k == k) & (sp.buffer_km == b)]) for b in BUFFERS]
            q = np.array([sp[(sp.k == k) & (sp.buffer_km == b)]["auc"]
                          .quantile([0.25, 0.75]).values for b in BUFFERS])
            ax.fill_between(x, q[:, 0], q[:, 1], color=colour, alpha=0.12,
                            lw=0, zorder=0)
            ax.plot(x, y, color=colour, lw=1.4, marker=marker, ms=3.5,
                    zorder=3, label=label)
            ax.axhline(mean_auc(un[un.k == k]), color=colour, lw=0.9, ls=(0, (4, 3)),
                       zorder=2)
    axes[0].set_ylabel("ROC-AUC")
    grey = plt.Line2D([], [], color=TAUPE, lw=0.8)
    h, l = axes[0].get_legend_handles_labels()
    others = ", ".join(str(k) for k in sorted({5, 10, 15, 20} - {REF_K}))
    fig.legend(h + [grey], l + [f"k = {others}"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01),
               handlelength=2.2, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def distinct_folds(df, results, area, buffer_km):
    """One row per distinct spatial test fold: AUC at REF_K and k = all.

    outlier marks the folds that score below chance at k = 5 without a buffer
    (on Cyprus, two near-identical variants of the scattered northern
    clusters); it is decided at B = 0 and carried to every buffer, because a
    buffer changes the training set, not which clusters the fold tests.
    """
    base = df[(df.dataset == area) & (df.modality == "dem") & (df.wf == "none") &
              (df.protocol == "spatial")]
    b0 = base[(base.buffer_km == 0) & (base.k == 5)]
    outliers = set(map(tuple, b0.loc[b0.auc < 0.35, ["partition", "fold"]].values))
    d = base[base.buffer_km == buffer_km]
    rows = []
    for (part, fold), g in d.groupby(["partition", "fold"]):
        auc = g.set_index("k")["auc"]
        rows.append(dict(partition=part, fold=fold, kref=auc[REF_K], kall=auc[0],
                         n_pos=int(g["n_pos"].iloc[0]),
                         outlier=(part, fold) in outliers))
    return pd.DataFrame(rows)


def fig_folds(df, results, buffer_km, out):
    folds = {area: distinct_folds(df, results, area, buffer_km) for area, _ in AREAS
             if (df.dataset == area).any()}
    fig, ax = plt.subplots(figsize=(85 * MM, 80 * MM))
    lim = (0.15, 0.95)
    ax.plot(lim, lim, color=MUTED, lw=0.6, ls=(0, (4, 3)), zorder=1)
    for (area, title), marker in zip(AREAS, ("o", "^")):
        if area not in folds:
            continue
        f = folds[area]
        ax.scatter(f.kref, f.kall, marker=marker, s=14, facecolor="white",
                   edgecolor=INK, linewidth=0.7, zorder=2, label=title)
        o = f[f.outlier]
        ax.scatter(o.kref, o.kall, marker=marker, s=14, facecolor=PERSIMMON,
                   edgecolor=INK, linewidth=0.7, zorder=3)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel(f"ROC-AUC, k = {REF_K}")
    ax.set_ylabel("ROC-AUC, k = all sites")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], ls="none", marker="o", ms=4.5,
                              markerfacecolor=PERSIMMON, markeredgecolor=INK,
                              markeredgewidth=0.7))
    labels.append("Scattered northern fold\n(Cyprus, two variants)")
    ax.legend(handles, labels, loc="lower right", handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return folds


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", default=FROZEN / "cross_validation")
    p.add_argument("--out", type=Path, default=Path("PATTERNS/pyLAMAP_Patterns/figures"))
    p.add_argument("--fold-buffer-km", type=float, default=4.0,
                   help="buffer of the spatial folds in the per-fold figure")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    theme()
    df = load(a.results)
    fig_buffer(df, "dem", a.out / "fig_cv_buffer.pdf")
    fig_buffer(df, "landsat_rns", a.out / "fig_cv_buffer_landsat.pdf")
    folds = fig_folds(df, a.results, a.fold_buffer_km, a.out / "fig_cv_folds.pdf")
    for area, f in folds.items():
        print(f"{area}: {len(f)} distinct folds, {int(f.outlier.sum())} outlier, "
              f"k = all > k = {REF_K} on {(f.kall > f.kref).sum()}")


if __name__ == "__main__":
    main()
