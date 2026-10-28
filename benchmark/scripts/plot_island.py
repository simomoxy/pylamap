#!/usr/bin/env python
"""Whole-island figure for the Patterns manuscript.

    fig_island.pdf   LAMAP surface of the whole of Cyprus at full NASADEM
                     resolution (4847x8101 cells, 13.0 M land cells), all 576
                     Bronze Age sites, k = 15, unweighted; known sites as
                     white circles.

    python benchmark/scripts/plot_island.py \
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
import rasterio
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import find_objects

from plot_cv import MM, PERSIMMON, TEAL, theme

OLIVE, SAND, TERRACOTTA, SEA = "#7C6A0A", "#D4B896", "#C97B63", "#E1DACC"
ENERGY = LinearSegmentedColormap.from_list("energy", [TEAL, OLIVE, SAND, TERRACOTTA, PERSIMMON])
DATA = Path(__file__).resolve().parents[2] / "data"


def load(path):
    with rasterio.open(path) as src:
        a = src.read(1).astype(np.float64)
    a[a < -1e35] = np.nan                     # R's background sentinel
    return a


def site_centres(label_path):
    """Bounding-box midpoints, the rule of pylamap's known_site_coords."""
    with rasterio.open(label_path) as src:
        ids = src.read(1).astype(np.int64)
    ids[ids < 0] = 0
    pts = [((c.start + c.stop - 1) / 2, (r.start + r.stop - 1) / 2)
           for r, c in (b for b in find_objects(ids) if b is not None)]
    return np.array(pts).T


def downsample(a, max_px):
    """NaN-aware block mean to bound the embedded image."""
    f = int(np.ceil(max(a.shape) / max_px))
    if f <= 1:
        return a, 1
    ny, nx = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-sea blocks
        return np.nanmean(a[:ny, :nx].reshape(ny // f, f, nx // f, f), axis=(1, 3)), f


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--island", type=Path, default=Path(
        os.environ.get("PYLAMAP_FROZEN", "PATTERNS/frozen_results"), "surfaces/cyprus_island_k15.tif"))
    p.add_argument("--island-labels", type=Path, default=DATA /
                   "cyprus/labels/nasadem/bronze_age_labels_radius=295_with_ids.tif")
    p.add_argument("--max-px", type=int, default=4000)
    p.add_argument("--out", type=Path, default=Path("PATTERNS/pyLAMAP_Patterns/figures"))
    a = p.parse_args()
    theme()

    island = load(a.island)
    sx, sy = site_centres(a.island_labels)
    small, f = downsample(island, a.max_px)

    fig = plt.figure(figsize=(174 * MM, 92 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.018], wspace=0.03,
                          left=0.005, right=0.92, bottom=0.02, top=0.98)
    ax = fig.add_subplot(gs[0, 0])
    cmap = ENERGY.copy()
    cmap.set_bad(SEA)
    im = ax.imshow(np.ma.masked_invalid(small), cmap=cmap, vmin=0, vmax=1,
                   interpolation="nearest")
    ax.scatter(sx / f, sy / f, s=4, facecolors="none", edgecolors="white",
               linewidths=0.35, alpha=0.9)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[0, 1]))
    cb.set_label("P(site)", labelpad=2)
    cb.outline.set_linewidth(0.5)

    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "fig_island.pdf"
    fig.savefig(path, dpi=400)
    print(f"island {island.shape}, {len(sx)} sites, downsampled x{f}; {path}")


if __name__ == "__main__":
    main()
