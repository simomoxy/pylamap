#!/usr/bin/env python3
#
# Render a LAMAP probability surface to a figure.
#
# Reads a single-band GeoTIFF written by any of the three backends and writes a
# PDF and an SVG. Nodata cells (NaN, or R's large negative sentinel) are drawn
# in a neutral colour rather than being mapped onto the probability ramp, so a
# masked surface does not read as "probability zero" over sea.
#
# Usage:
#   python benchmark/scripts/plot_surface.py SURFACE.tif [OPTIONS]
#
# Options:
#   --sites PATH     Overlay known-site centroids from a CSV (id,x,y,...) or a
#                    labelled GeoTIFF of site ids
#   --out PATH       Output basename; .pdf and .svg are written (default: the
#                    input path with its extension replaced)
#   --title STR      Figure title (default: none)
#   --cmap NAME      Matplotlib colormap (default: viridis)
#   --dpi N          Raster DPI for the embedded image (default: 300)
#   --max-px N       Downsample so the longest side is at most N pixels
#                    (default: 4000; 0 disables). A 4847x8101 surface embedded
#                    at full resolution produces a ~150 MB PDF.
# ------------------------------------------------------------------------------

import argparse
import os
import sys

import numpy as np
import rasterio

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# The palette of notebooks/benchmark_analysis.ipynb, which draws the backend
# comparison panels. Kept identical here so a surface rendered by this script
# and one rendered by the notebook read as the same figure family.
PAPER, INK = "#F5F0E6", "#3D3B30"
_ENERGY = ["#2A5D5B", "#7C6A0A", "#D4B896", "#C97B63", "#EB6424"]  # teal -> persimmon
ENERGY_CMAP = LinearSegmentedColormap.from_list("energy", _ENERGY)
matplotlib.colormaps.register(ENERGY_CMAP, name="energy", force=True)


def parse_args():
    p = argparse.ArgumentParser(description="Render a LAMAP surface to PDF/SVG")
    p.add_argument("surface", help="single-band GeoTIFF")
    p.add_argument("--sites",  default=None,
                   help="sites CSV (id,x,y,...) or labelled GeoTIFF to overlay")
    p.add_argument("--out",    default=None)
    p.add_argument("--title",  default=None)
    p.add_argument("--cmap",   default="viridis",
                   help="matplotlib colormap, or 'energy' for the ramp the "
                        "backend comparison panels use")
    p.add_argument("--dpi",    type=int, default=300)
    p.add_argument("--max-px", type=int, default=4000)
    p.add_argument("--nodata-color", default="#d9d9d9")
    p.add_argument("--sites-color",  default="white",
                   help="site marker colour; use the ink of the panels "
                        f"({INK}) over the light end of the energy ramp")
    p.add_argument("--face-color",   default=None,
                   help=f"figure background; {PAPER} matches the panels")
    return p.parse_args()


def read_surface(path):
    with rasterio.open(path) as src:
        a = src.read(1).astype(np.float64)
    # R writes unfilled cells as ~-3.4e38; the Python backends write NaN.
    a[a < -1e35] = np.nan
    return a


def read_sites(path, ny, nx):
    """Return (x, y) centroids in pixel coordinates, or None."""
    if path is None:
        return None
    if path.lower().endswith((".tif", ".tiff")):
        from scipy.ndimage import find_objects
        with rasterio.open(path) as src:
            lab = src.read(1)
        # find_objects returns one bounding-box slice per label in a single
        # pass. Scanning with np.where(lab == sid) per site is O(n_sites *
        # n_cells) and does not finish on the 39M-cell island raster.
        ids = lab.astype(np.int64)
        ids[ids < 0] = 0
        boxes = find_objects(ids)
        xs, ys = [], []
        for sl in boxes:
            if sl is None:          # label value absent from the raster
                continue
            rr, cc = sl
            # Same centroid rule as pylamap.utils_common.known_site_coords and
            # R's knownsiteCoords: midpoint of the bounding box, not the mean.
            ys.append((rr.start + rr.stop - 1) / 2.0)
            xs.append((cc.start + cc.stop - 1) / 2.0)
        return np.array(xs), np.array(ys)

    import pandas as pd
    df = pd.read_csv(path)
    xcol = "x" if "x" in df.columns else "px"
    ycol = "y" if "y" in df.columns else "py"
    g = df.groupby("id").agg(
        x=(xcol, lambda v: (v.min() + v.max()) / 2.0),
        y=(ycol, lambda v: (v.min() + v.max()) / 2.0),
    )
    return g["x"].to_numpy(), g["y"].to_numpy()


def downsample(a, max_px):
    """Block-reduce by an integer factor, ignoring NaN, to bound the file size."""
    if not max_px or max(a.shape) <= max_px:
        return a, 1
    f = int(np.ceil(max(a.shape) / max_px))
    ny, nx = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    blocks = a[:ny, :nx].reshape(ny // f, f, nx // f, f)
    with np.errstate(invalid="ignore"):
        out = np.nanmean(blocks, axis=(1, 3))
    return out, f


def main():
    a = parse_args()
    surface = read_surface(a.surface)
    ny, nx = surface.shape
    sites = read_sites(a.sites, ny, nx)

    small, factor = downsample(surface, a.max_px)
    finite = np.isfinite(small)
    if not finite.any():
        print("ERROR: surface is entirely nodata", file=sys.stderr)
        return 1

    cmap = plt.get_cmap(a.cmap).copy()
    cmap.set_bad(a.nodata_color)

    # Figure sized to the raster's aspect so cells stay square.
    h, w = small.shape
    fig_w = 7.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_w * h / w))
    if a.face_color:
        fig.patch.set_facecolor(a.face_color)
        ax.set_facecolor(a.face_color)
    im = ax.imshow(np.ma.masked_invalid(small), cmap=cmap,
                   vmin=0.0, vmax=1.0, interpolation="nearest")

    if sites is not None:
        ax.scatter(np.asarray(sites[0]) / factor, np.asarray(sites[1]) / factor,
                   s=6, facecolors="none", edgecolors=a.sites_color,
                   linewidths=0.4, alpha=0.9)

    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if a.title:
        ax.set_title(a.title, fontsize=9)

    cb = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.02)
    cb.set_label("LAMAP probability", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    out = a.out or os.path.splitext(a.surface)[0]
    fig.tight_layout()
    for ext in ("pdf", "svg"):
        fig.savefig(f"{out}.{ext}", dpi=a.dpi, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    plt.close(fig)

    n_valid = int(finite.sum())
    print(f"Surface: {ny} x {nx} = {ny * nx:,} cells")
    print(f"  valid (non-nodata) in the plotted image: {n_valid:,} / {small.size:,}")
    print(f"  range: {np.nanmin(small):.6f} - {np.nanmax(small):.6f}")
    if factor > 1:
        print(f"  downsampled {factor}x for the figure (full resolution retained in the TIF)")
    if sites is not None:
        print(f"  sites overlaid: {len(sites[0])}")
    print(f"  wrote {out}.pdf and {out}.svg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
