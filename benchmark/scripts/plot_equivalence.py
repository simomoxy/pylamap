#!/usr/bin/env python
"""Equivalence figure for the Patterns manuscript.

    fig_equivalence.pdf  (a) R, (b) Numba, (c) JAX surfaces of one sweep
                         configuration on a shared probability ramp, known
                         sites overlaid; (d) the signed JAX - R difference;
                         (e) the largest absolute difference to R of every
                         configuration in the three equivalence sweeps, against
                         k, for Numba and JAX. Configurations whose Numba
                         surface equals R's sit on the bottom edge.

All surfaces are float32 rasters on the 300x300 crop of the equivalence sweep
(benchmark/scripts/run_lhs_equivalence.py), so differences are resolved to
float32 precision.

    python benchmark/scripts/plot_equivalence.py \
        --out PATTERNS/pyLAMAP_Patterns/figures
"""

import argparse
import os
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import LinearSegmentedColormap

from plot_cv import INK, MUTED, TEAL, PERSIMMON, MM, theme

# The frozen results, or the copy PYLAMAP_FROZEN points to.
FROZEN = Path(os.environ.get("PYLAMAP_FROZEN", "PATTERNS/frozen_results"))

NUMBA, JAX = TEAL, PERSIMMON
OLIVE, SAND, TERRACOTTA, RUST, PAPER = "#7C6A0A", "#D4B896", "#C97B63", "#A3472A", "#F5F0E6"
ENERGY = LinearSegmentedColormap.from_list("energy", [TEAL, OLIVE, SAND, TERRACOTTA, PERSIMMON])
DIVERGING = LinearSegmentedColormap.from_list("diverging", [TEAL, PAPER, RUST])
SWEEPS = [("lhs_equivalence", "o", "weighted"),
          ("lhs_equivalence_steps", "s", "quantile/adaptive windows"),
          ("lhs_equivalence_unweighted", "^", "unweighted")]
FLOOR = 1e-9                        # where a zero difference is drawn on the log axis


def load(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # the crop rasters carry no geotransform
        with rasterio.open(path) as src:
            a = src.read(1).astype(np.float64)
    a[a < -1e35] = np.nan                 # R's background sentinel
    return a


def figure(results, config, out):
    base = results / SWEEPS[0][0] / f"cfg{config:03d}"
    surf = {n: load(f"{base}_{n}.tif") for n in ("r", "numba", "jax")}
    sea = np.isnan(surf["r"])
    for v in surf.values():
        v[sea] = np.nan
    sites = pd.read_csv(f"{base}_sites.csv").drop_duplicates("id")
    vmax = np.nanmax(list(surf.values()))
    diff = surf["jax"] - surf["r"]
    dmax = np.nanmax(np.abs(diff))
    summary = pd.concat(
        pd.read_csv(results / s / "lhs_equivalence_summary.csv").assign(sweep=s)
        for s, _, _ in SWEEPS)
    cfg = summary[(summary.sweep == SWEEPS[0][0]) & (summary.config_id == config)].iloc[0]

    fig = plt.figure(figsize=(174 * MM, 118 * MM))
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.05])
    gs = top.add_gridspec(1, 7, width_ratios=[1, 1, 1, 0.05, 0.32, 1, 0.05],
                          wspace=0.08, left=0.01, right=0.93, bottom=0.04, top=0.88)
    for i, (name, title) in enumerate((("r", "a  R"), ("numba", "b  Numba"),
                                       ("jax", "c  JAX"))):
        ax = top.add_subplot(gs[0, i])
        im = ax.imshow(surf[name], cmap=ENERGY, vmin=0, vmax=vmax, interpolation="nearest")
        ax.scatter(sites["x"], sites["y"], marker="^", facecolor="none",
                   edgecolor=INK, linewidth=0.5, s=7)
        ax.set_title(title)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    cb = top.colorbar(im, cax=top.add_subplot(gs[0, 3]))
    cb.set_label("P(site)", labelpad=2); cb.outline.set_linewidth(0.5)
    ax = top.add_subplot(gs[0, 5])
    im = ax.imshow(diff, cmap=DIVERGING, vmin=-dmax, vmax=dmax, interpolation="nearest")
    ax.set_title("d  JAX $-$ R")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    cb = top.colorbar(im, cax=top.add_subplot(gs[0, 6]))
    cb.set_label(r"$\Delta$ P(site)", labelpad=2); cb.outline.set_linewidth(0.5)
    cb.formatter.set_powerlimits((0, 0))
    cb.ax.yaxis.get_offset_text().set_fontsize(6)

    ax = bottom.add_subplot(1, 1, 1)
    bottom.subplots_adjust(left=0.08, right=0.97, bottom=0.14, top=0.9)
    rng = np.random.default_rng(0)
    for s, marker, label in SWEEPS:
        d = summary[summary.sweep == s]
        jitter = rng.uniform(-0.18, 0.18, len(d))
        for col, colour, shift in (("r_vs_numba_max_abs", NUMBA, -0.2),
                                   ("r_vs_jax_max_abs", JAX, 0.2)):
            y = d[col].clip(lower=FLOOR)
            ax.scatter(d.maxsites + shift + jitter, y, marker=marker, s=9,
                       facecolor="none", edgecolor=colour, linewidth=0.6)
    ax.set_yscale("log")
    ax.set_ylim(FLOOR / 2, 3e-5)
    ax.axhline(FLOOR, color=MUTED, lw=0.5, ls=(0, (2, 2)))
    ax.text(20.6, FLOOR * 1.25, "identical to R", color=MUTED, fontsize=6, ha="right",
            va="bottom")
    ax.set_xticks(range(5, 21))
    ax.set_xlim(4.4, 20.6)
    ax.set_xlabel("k")
    ax.set_ylabel(r"max $|\Delta|$ to R")
    ax.set_title(f"e  Every configuration of the three sweeps ({len(summary)})")
    handles = [plt.Line2D([], [], color=NUMBA, lw=1.4, label="Numba (float64)"),
               plt.Line2D([], [], color=JAX, lw=1.4, label="JAX (float32)")]
    handles += [plt.Line2D([], [], ls="", marker=m, markerfacecolor="none",
                           markeredgecolor=INK, markersize=3.5, label=l)
                for _, m, l in SWEEPS]
    ax.legend(handles=handles, ncol=5, loc="upper left", handlelength=1.6,
              columnspacing=1.2)

    out.mkdir(parents=True, exist_ok=True)
    path = out / "fig_equivalence.pdf"
    fig.savefig(path, dpi=400)
    print(f"cfg{config:03d} (k = {cfg.maxsites}, {cfg.weightfun}): "
          f"max |JAX - R| = {dmax:.2e}; {len(summary)} configurations; {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", type=Path, default=FROZEN / "equivalence")
    p.add_argument("--config", type=int, default=17)
    p.add_argument("--out", type=Path, default=Path("PATTERNS/pyLAMAP_Patterns/figures"))
    a = p.parse_args()
    theme()
    figure(a.results, a.config, a.out)


if __name__ == "__main__":
    main()
