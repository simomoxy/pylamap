#!/usr/bin/env python
"""Runtime-vs-k figure for the Patterns manuscript (A2).

    fig_ksweep.pdf   (a) seconds per land cell vs k on one zen5_mpi node:
                     R measured (k = 4-22, parLamap with 16 SNOW workers) and
                     its lower-bound estimate (24-30, all sites), Numba (16
                     cores) and JAX (one A100) end to end; right axis scales
                     to the full Cyprus surface. R at k = all is off the
                     scale and is drawn as an arrow with its estimate.
                     (b) R's subset table (prepCombinations: k*2^(k-1)
                     four-byte integers per worker) across the 16 workers,
                     against the job's 64 GB allocation, with the measured
                     peak resident memory of one Numba and one JAX (host)
                     surface call on the full grid, five bands. That peak
                     is independent of k (k = 15 and k = all agree within
                     3 MB), so it is drawn flat across k.

Panel letters, axis quantities and series names only; hardware, units of the
right axis and the reference lines are stated in the caption.

"all" is every site in the bottom_left labels (105); the Python runs were
launched as k = 108 and clamp to the site count.

    python benchmark/scripts/plot_ksweep.py --sweep PATTERNS/frozen_results/runtime/k_sweep \
        --memory PATTERNS/frozen_results/memory --out PATTERNS/pyLAMAP_Patterns/figures
"""

import argparse
import os
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_cv import INK, MUTED, TEAL, PERSIMMON, TAUPE, MM, theme

# The frozen results, or the copy PYLAMAP_FROZEN points to.
FROZEN = Path(os.environ.get("PYLAMAP_FROZEN", "PATTERNS/frozen_results"))

R, NUMBA, JAX = INK, TEAL, PERSIMMON
ALL_SITES = 105
SECONDS_PER_YEAR = 365.25 * 86400
JOB_MEMORY = 64 * 2**30
DURATIONS = [(1, "1 s"), (60, "1 min"), (3600, "1 h"), (86400, "1 d"),
             (SECONDS_PER_YEAR, "1 y"), (100 * SECONDS_PER_YEAR, "100 y")]


def load(sweep):
    def csv(name):
        d = pd.read_csv(sweep / name / "ksweep_results.csv")
        return d[d.status == "ok"].assign(k=lambda x: x.k.clip(upper=ALL_SITES))
    r = pd.concat(csv(p.name) for p in sweep.glob("r_k*")).sort_values("k")
    numba = pd.concat([csv("numba"), csv("numba_k108")])
    jax = csv("jax_fullchain_chunk0")
    est = json.loads((sweep / "r_estimates.json").read_text())
    return r, numba, jax, est


def peak_memory(memory):
    """Peak resident memory (bytes) of one full-grid, five-band surface call,
    Numba and JAX host, at k = 15."""
    out = {}
    for backend in ("numba", "jax"):
        d = pd.read_csv(memory / f"cyprus_bronze_age_{backend}" / "memory_results.csv")
        full = d[(d.land_cells == d.land_cells.max()) & (d.n_bands == 5) & (d.k == 15)]
        out[backend] = float(full.call_peak_mb.iloc[0]) * 2**20
    return out


def products(k):
    return k * 2.0 ** (k - 1)


def figure(r, numba, jax, est, peaks, out):
    cells = est["land_cells"]
    estimates = pd.DataFrame(est["estimates"])
    fig = plt.figure(figsize=(174 * MM, 72 * MM))
    gs = fig.add_gridspec(1, 4, width_ratios=[5.2, 0.55, 1.75, 2.6], wspace=0.06)
    ax, ax_all, ax_mem = (fig.add_subplot(gs[0, i]) for i in (0, 1, 3))

    # (a) runtime vs k
    ylim = (2e-7, 2e4)
    k_est = estimates[estimates.k < ALL_SITES]
    r_last = r[r.k == r.k.max()]
    ax.plot(pd.concat([r_last.k, k_est.k]),
            pd.concat([r_last.seconds_per_cell, k_est.seconds_per_cell_lower_bound]),
            color=R, lw=1.1, ls=(0, (3, 2)), marker="o", ms=3.2, mfc="white",
            zorder=2, label="R (lower-bound estimate)")
    ax.plot(r.k, r.seconds_per_cell, color=R, lw=1.4, marker="o", ms=3.2,
            zorder=3, label="R (measured)")
    for d, colour, marker, label in ((numba, NUMBA, "s", "Numba"),
                                     (jax, JAX, "^", "JAX")):
        s = d[d.k < ALL_SITES].sort_values("k")
        ax.plot(s.k, s.seconds_per_cell, color=colour, lw=1.4, marker=marker,
                ms=3.2, zorder=3, label=label)
        a = d[d.k == ALL_SITES]
        ax_all.plot([0] * len(a), a.seconds_per_cell, color=colour, marker=marker,
                    ms=3.6, ls="none", zorder=3)
    years = estimates.set_index("k").loc[ALL_SITES, "surface_years_lower_bound"]
    mant, exp = f"{years:.1e}".split("e")
    ax_all.annotate("", xy=(0, ylim[1]), xytext=(0, ylim[1] / 30),
                    arrowprops=dict(arrowstyle="->", color=R, lw=1.1))
    ax_all.text(0.12, ylim[1] / 60, f"≥{mant}×10$^{{{int(exp)}}}$ y",
                color=R, fontsize=6.5, ha="left", va="top", rotation=90)

    ax.set_xlim(2.5, 31)
    ax.set_xticks(range(4, 31, 2))
    ax.set_xlabel("k")
    ax.set_ylabel("Seconds per land cell")
    ax.set_title("a")
    ax_all.set_xlim(-0.6, 0.6)
    ax_all.set_xticks([0], ["all\n(105)"])
    for a in (ax, ax_all):
        a.set_yscale("log")
        a.set_ylim(ylim)
    ax_all.tick_params(left=False, labelleft=False)
    ax_all.spines["left"].set_visible(False)
    # Break marks between the k axis and the all-sites column.
    for a, x in ((ax, 1), (ax_all, 0)):
        a.plot([x, x], [-0.012, 0.012], transform=a.transAxes, color=MUTED,
               lw=0.6, clip_on=False)

    # Right axis: the same times scaled to the full surface.
    ax_dur = ax_all.secondary_yaxis("right", functions=(lambda y: y * cells,
                                                        lambda y: y / cells))
    ax_dur.set_yticks([t for t, _ in DURATIONS], [l for _, l in DURATIONS])
    ax_dur.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax_dur.spines["right"].set_visible(True)

    # (b) subset-table memory
    ks = np.arange(4, 31)
    ax_mem.plot(ks, 4 * products(ks) * est["workers"], color=R, lw=1.4)
    ax_mem.axhline(JOB_MEMORY, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    for backend, colour in (("numba", NUMBA), ("jax", JAX)):
        ax_mem.plot(ks, np.full(len(ks), peaks[backend]), color=colour, lw=1.4)
    ax_mem.axvspan(22.5, 31, color=TAUPE, alpha=0.12, lw=0)
    ax_mem.set_yscale("log")
    gb = [2**20, 2**30, 2**40]
    ax_mem.set_yticks(gb, ["1 MB", "1 GB", "1 TB"])
    ax_mem.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax_mem.set_ylim(1e3, 1e13)
    ax_mem.set_xlim(3, 31)
    ax_mem.set_xticks([4, 10, 16, 22, 28])
    ax_mem.set_xlabel("k")
    ax_mem.set_ylabel("Memory")
    ax_mem.set_title("b")

    h, l = ax.get_legend_handles_labels()
    order = [1, 0, 2, 3]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center",
               ncol=4, bbox_to_anchor=(0.5, -0.01), handlelength=2.4,
               columnspacing=1.6)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.9, bottom=0.27)
    fig.savefig(out)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sweep", type=Path, default=FROZEN / "runtime/k_sweep")
    p.add_argument("--memory", type=Path, default=FROZEN / "memory")
    p.add_argument("--out", type=Path, default=Path("PATTERNS/pyLAMAP_Patterns/figures"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    theme()
    r, numba, jax, est = load(a.sweep)
    figure(r, numba, jax, est, peak_memory(a.memory), a.out / "fig_ksweep.pdf")
    print(f"R k = {sorted(r.k)}; Numba {len(numba)} points; JAX {len(jax)} points; "
          f"{a.out / 'fig_ksweep.pdf'}")


if __name__ == "__main__":
    main()
