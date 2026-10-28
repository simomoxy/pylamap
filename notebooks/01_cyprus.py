# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Cyprus: the study window and the whole island
#
# This notebook computes the paper's Cyprus surfaces from the public data: Bronze Age settlements
# (Crawford and Vella 2022) on five terrain bands derived from NASADEM.
#
# 1. Read the five-band stack and the site raster of the study window.
# 2. Build the site table pyLAMAP reads.
# 3. Compute the window's surface with k = 15 and with all 105 sites.
# 4. Compute the whole island at full resolution, 39 million cells and 576 sites.
#
# It needs the inputs built by `benchmark/scripts/build_cyprus_inputs.py` under `data/cyprus/`
# (README, section Data). The window runs take about 40 s and the island about a minute on a
# laptop CPU, and less on a GPU.

# %%
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio

from pylamap import LAMAPDataLoader, par_lamap_jax
from pylamap.utils_common import drop_nodata_samples, feature_columns

ROOT = Path.cwd().parent
DATA = ROOT / "data" / "cyprus"
OUT = ROOT / "results" / "notebooks"
OUT.mkdir(parents=True, exist_ok=True)

WINDOW_STACK = DATA / "multiband/nasadem_bottom_left/bronze_age_multiband_5band.tif"
WINDOW_SITES = DATA / "labels/nasadem_bottom_left/bronze_age_labels_radius=295_with_ids.tif"
ISLAND_STACK = DATA / "multiband/nasadem/bronze_age_multiband_5band.tif"
ISLAND_SITES = DATA / "labels/nasadem/bronze_age_labels_radius=295_with_ids.tif"

missing = [p for p in (WINDOW_STACK, WINDOW_SITES, ISLAND_STACK, ISLAND_SITES) if not p.exists()]
if missing:
    raise FileNotFoundError(
        "Build the Cyprus inputs first (README, section Data). Missing:\n  "
        + "\n  ".join(str(p.relative_to(ROOT)) for p in missing))

# %% [markdown]
# ## 1. The study window
#
# The window is the south-west of the island, 2424 x 2025 cells of 26.5 m in UTM 36N. Its five
# bands are elevation (m), slope and aspect (degrees), curvature and distance to the drainage
# network (m). LAMAP evaluates each site's distribution on bins one unit wide, so a band's unit
# sets its resolution, and curvature is scaled by 100 for that. Sea cells are nodata.
#
# The site raster marks each settlement as a disc of 295 m radius, every cell carrying the site's
# id. These discs are the sites' catchments: LAMAP describes each site by the distribution of
# feature values over its disc.

# %%
with rasterio.open(WINDOW_STACK) as r:
    bands = r.read(masked=True)
    names = list(r.descriptions)
    print(f"{r.count} bands {names}, {r.height} x {r.width} cells, "
          f"{r.res[0]:.1f} x {r.res[1]:.1f} m, {r.crs}, dtype {r.dtypes[0]}")

with rasterio.open(WINDOW_SITES) as r:
    site_ids = r.read(1)

fig, axes = plt.subplots(1, 6, figsize=(18, 3.6))
for ax, band, name in zip(axes, bands, names):
    ax.imshow(band[::4, ::4], cmap="gray")
    ax.set_title(name)
axes[5].imshow(bands[0][::4, ::4], cmap="gray", alpha=0.5)
axes[5].imshow(np.ma.masked_equal(site_ids[::4, ::4] > 0, False), cmap="autumn",
               interpolation="nearest")
axes[5].set_title("site catchments")
for ax in axes:
    ax.set_axis_off()
fig.tight_layout()

# %% [markdown]
# ## 2. The site table
#
# `LAMAPDataLoader` reads the stack and the site raster together and returns one row per catchment
# cell: the site `id`, the cell's column `px` and row `py`, and the five feature values.
#
# A few catchment cells fall on the sea, where every band holds the nodata value. They are not
# observations of the site's environment, and kept in, they would put part of each affected site's
# distribution at the nodata value and widen its integration windows, so they are dropped. All
# backends drop the same rows.

# %%
def site_table(stack, sites):
    loader = LAMAPDataLoader(
        features=None, feature_path=str(stack), label_path=str(sites), meta_patches_path=None,
        period="bronze_age", dataset="DEM", kfold=5, use_pca=False, pca_components=3,
        normalization=None)
    table = loader.load_data("full")
    table, n_dropped = drop_nodata_samples(table, feature_columns(table))
    print(f"{table['id'].nunique()} sites, {len(table):,} catchment cells "
          f"({n_dropped} on nodata dropped)")
    return table


window_sites = site_table(WINDOW_STACK, WINDOW_SITES)
window_sites.head()

# %% [markdown]
# ## 3. The window's surface
#
# The settings are those of the paper: no distance weighting, integration windows from the site
# standard deviation, the features as they are (they are integers already) and a zero score where
# no site supports a cell. The first call compiles the kernel.

# %%
SETTINGS = dict(weightfun=None, nosupport=0.0, steps_method="std", normalization=None,
                save_surface=True)

window = {}
for k in (15, None):
    label = "all" if k is None else str(k)
    t0 = time.perf_counter()
    window[label], _ = par_lamap_jax(
        df=window_sites, raster_path=str(WINDOW_STACK),
        output_path=str(OUT / f"cyprus_window_k{label}.tif"), maxsites=k, **SETTINGS)
    print(f"k = {label}: {np.isfinite(window[label]).sum():,} land cells "
          f"in {time.perf_counter() - t0:.1f} s")

# %% [markdown]
# With k = 15 each cell is scored against its 15 nearest sites, so the surface follows the
# environment of the sites around it. With all sites, every site counts everywhere, and the
# surface marks wherever the terrain resembles any of the 105.

# %%
centres = window_sites.groupby("id")[["px", "py"]].mean()
fig, axes = plt.subplots(1, 2, figsize=(12, 6.5))
for ax, (label, surface) in zip(axes, window.items()):
    im = ax.imshow(np.ma.masked_invalid(surface), cmap="viridis", vmin=0, vmax=1,
                   interpolation="nearest")
    ax.scatter(centres.px, centres.py, s=10, facecolors="none", edgecolors="tab:red", linewidths=0.6)
    ax.set_title(f"k = {label}")
    ax.set_axis_off()
fig.colorbar(im, ax=axes, shrink=0.7, label="LAMAP potential")

# %% [markdown]
# ## 4. The whole island
#
# The island's stack is 4847 x 8101 cells, of which 13 million are land, with 576 Bronze Age sites.
# The call is the same. pyLAMAP processes the cells in chunks of 200,000, so memory stays
# bounded however large the raster.

# %%
island_sites = site_table(ISLAND_STACK, ISLAND_SITES)

t0 = time.perf_counter()
island, _ = par_lamap_jax(
    df=island_sites, raster_path=str(ISLAND_STACK),
    output_path=str(OUT / "cyprus_island_k15.tif"), maxsites=15, **SETTINGS)
print(f"k = 15: {np.isfinite(island).sum():,} land cells in {time.perf_counter() - t0:.1f} s")

# %%
centres = island_sites.groupby("id")[["px", "py"]].mean()
step = 4
fig, ax = plt.subplots(figsize=(14, 8))
im = ax.imshow(np.ma.masked_invalid(island[::step, ::step]), cmap="viridis", vmin=0, vmax=1,
               interpolation="nearest")
ax.scatter(centres.px / step, centres.py / step, s=4, facecolors="none", edgecolors="tab:red",
           linewidths=0.4)
ax.set_axis_off()
fig.colorbar(im, ax=ax, shrink=0.6, label="LAMAP potential")

# %% [markdown]
# The paper's island figure was computed from the same inputs and settings. Where that surface is
# at hand, the cell below compares the two. JAX computes in float32, so on another device the
# cells may differ by float32 rounding, at most about $2\times10^{-7}$.

# %%
PAPER_ISLAND = (Path(os.environ.get("PYLAMAP_FROZEN", ROOT / "PATTERNS/frozen_results"))
                / "surfaces/cyprus_island_k15.tif")
if PAPER_ISLAND.exists():
    with rasterio.open(PAPER_ISLAND) as r:
        paper = r.read(1)
    both = np.isfinite(island) & np.isfinite(paper)
    largest = np.abs(island[both] - paper[both]).max()
    TOLERANCE = 2e-7
    print(f"largest difference to the paper's surface {largest:.2e} over {both.sum():,} cells: "
          f"{'within' if largest <= TOLERANCE else 'OUTSIDE'} the tolerance of {TOLERANCE:.0e}")
    assert np.array_equal(both, np.isfinite(paper)), "the land cells differ from the paper's"
else:
    print(f"{PAPER_ISLAND.relative_to(ROOT)} not found; skipping the comparison")

# %% [markdown]
# ## Next
#
# - **02_settings**: `k`, integration windows, distance weighting and integer scaling.
# - **03_validation**: random and spatial cross-validation of a LAMAP setting.
