#!/usr/bin/env python
"""Memory and runtime figure for the Patterns manuscript (A3).

    fig_memory[_sagalassos].pdf   (a) peak resident memory of one surface call
                                  vs land cells, Numba and JAX host, 1, 5 and
                                  12 bands; (b) runtime on the full grid vs
                                  band count, Numba at k = 15 and k = all,
                                  JAX at k = 15; (c) JAX lookup tables and
                                  device peak on the full grid vs band count

k does not change memory (k = 15 and k = all agree within 10 MB), so (a) and
(c) show k = 15. Bands 1-5 are terrain; 6-12 add Landsat reflectance, whose
integer range (thousands of levels against hundreds) widens the lookup
tables. Cyprus uses the Bronze Age sites of the k-sweep, so (b) sits on the
same data as the runtime-vs-k figure. JAX in (a) is host memory, in (c) GPU
memory. Panel letters, axis quantities and series names only; band counts,
grid, hardware and the line shading of (a) are stated in the caption.

    python benchmark/scripts/plot_memory.py --results PATTERNS/frozen_results/memory \
        --out PATTERNS/pyLAMAP_Patterns/figures
"""

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_cv import INK, MUTED, TEAL, PERSIMMON, TAUPE, MM, theme

# The frozen results, or the copy PYLAMAP_FROZEN points to.
FROZEN = Path(os.environ.get("PYLAMAP_FROZEN", "PATTERNS/frozen_results"))

NUMBA, JAX = TEAL, PERSIMMON
AREAS = {"cyprus_bronze_age": "fig_memory.pdf",
         "sagalassos_roman_imperial": "fig_memory_sagalassos.pdf"}
BAND_SHADES = {1: 0.35, 5: 0.65, 12: 1.0}     # line alpha per band count
TERRAIN_BANDS = 5


def load(results, area):
    n = pd.read_csv(f"{results}/{area}_numba/memory_results.csv")
    j = pd.read_csv(f"{results}/{area}_jax/memory_results.csv")
    for d in (n, j):
        bad = d[d.status != "ok"]
        if len(bad):
            raise SystemExit(f"{area}: {len(bad)} configurations not ok")
    return n, j


def log_ticks(ax, ticks):
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def landsat_span(ax):
    ax.axvspan(TERRAIN_BANDS + 0.5, 12.5, color=TAUPE, alpha=0.12, lw=0, zorder=0)
    ax.set_xlim(0.5, 12.5)
    ax.set_xticks([1, 3, 5, 8, 12])
    ax.set_xlabel("Bands")


def figure(n, j, out):
    full_cells = n.land_cells.max()
    fig, axes = plt.subplots(1, 3, figsize=(174 * MM, 60 * MM))

    # (a) memory vs raster size
    ax = axes[0]
    for nb, alpha in BAND_SHADES.items():
        for d, colour, col in ((n, NUMBA, "call_peak_mb"), (j, JAX, "call_peak_mb")):
            s = d[(d.k == 15) & (d.n_bands == nb)].sort_values("land_cells")
            ax.plot(s.land_cells / 1e6, s[col] / 1024, color=colour, alpha=alpha,
                    lw=1.2, marker="o", ms=2.5)
        ax.annotate(f"{nb}", (full_cells / 1e6, n[(n.k == 15) & (n.n_bands == nb)]
                    .call_peak_mb.max() / 1024), xytext=(3, 0),
                    textcoords="offset points", va="center", fontsize=6, color=MUTED)
    ax.set_ylim(0, None)
    ax.set_xlabel("Land cells (millions)")
    ax.set_ylabel("Peak memory (GB)")
    ax.set_title("a")

    # (b) runtime vs bands, full grid
    ax = axes[1]
    nf, jf = n[n.land_cells == full_cells], j[j.land_cells == full_cells]
    for d, k, colour, ls, label in ((nf, 0, NUMBA, (0, (4, 2)), "Numba, k = all"),
                                    (nf, 15, NUMBA, "-", "Numba, k = 15"),
                                    (jf, 15, JAX, "-", "JAX, k = 15")):
        s = d[d.k == k].sort_values("n_bands")
        ax.plot(s.n_bands, s.seconds, color=colour, ls=ls, lw=1.4, marker="o",
                ms=3, label=label)
    landsat_span(ax)
    ax.set_yscale("log")
    log_ticks(ax, [2, 5, 10, 20, 50])
    ax.set_ylabel("Runtime (s)")
    ax.set_title("b")

    # (c) JAX tables and device memory, full grid
    ax = axes[2]
    s = jf[jf.k == 15].sort_values("n_bands")
    ax.plot(s.n_bands, s.device_peak_mb, color=JAX, lw=1.4, marker="o", ms=3,
            label="Device peak")
    ax.plot(s.n_bands, s.lut_mb, color=INK, lw=1.0, marker="s", ms=2.8,
            label="Lookup tables")
    for i, (_, r) in enumerate(s.iterrows()):
        first = i == 0                 # left of it is the axis
        ax.annotate(f"{int(r.max_int_range):,}", (r.n_bands, r.lut_mb),
                    xytext=(5, -2) if first else (0, 5), textcoords="offset points",
                    ha="left" if first else "right", va="center" if first else "bottom",
                    fontsize=5.5, color=MUTED)
    landsat_span(ax)
    ax.set_yscale("log")
    log_ticks(ax, [0.1, 1, 10, 100, 1000])
    ax.set_ylim(0.1, 1000)
    ax.set_ylabel("JAX memory (MB)")
    ax.set_title("c")

    handles = [plt.Line2D([], [], color=NUMBA, lw=1.4),
               plt.Line2D([], [], color=NUMBA, lw=1.4, ls=(0, (4, 2))),
               plt.Line2D([], [], color=JAX, lw=1.4),
               plt.Line2D([], [], color=INK, lw=1.0, marker="s", ms=2.8),
               plt.matplotlib.patches.Patch(color=TAUPE, alpha=0.25, lw=0)]
    labels = ["Numba, k = 15", "Numba, k = all", "JAX, k = 15",
              "JAX lookup tables", "Landsat bands"]
    fig.legend(handles, labels, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.01), handlelength=2.2, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", default=FROZEN / "memory")
    p.add_argument("--out", type=Path, default=Path("PATTERNS/pyLAMAP_Patterns/figures"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    theme()
    for area, name in AREAS.items():
        if not Path(a.results, f"{area}_numba").exists():
            print(f"{area}: no results, skipped")
            continue
        n, j = load(a.results, area)
        figure(n, j, a.out / name)
        print(f"{area}: {a.out / name}")


if __name__ == "__main__":
    main()
