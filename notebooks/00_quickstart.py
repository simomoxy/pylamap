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
# # Quickstart: a LAMAP surface from a synthetic landscape
#
# LAMAP (Locally-Adaptive Model of Archaeological Potential) scores every cell of a raster by how
# closely its feature values resemble those of known sites. It needs only the sites themselves:
# no absences, no background sample, no model fitting.
#
# This notebook runs pyLAMAP end to end on a small synthetic landscape, so it needs no data and
# runs in a few seconds on a laptop CPU.
#
# 1. Generate a five-band raster and a set of known sites.
# 2. Look at the two inputs pyLAMAP reads: a multi-band GeoTIFF and a site table.
# 3. Compute a surface with the JAX backend.
# 4. Compute the same surface with the Numba backend and compare.
# 5. See how the number of neighbouring sites `k` changes the surface.
#
# The landscape is analytic, not archaeological. Its sites occupy a compact environmental niche,
# which LAMAP assumes too, so a good score here shows the pipeline is wired up correctly and
# nothing more. Notebook 01 runs on real data.

# %%
import sys
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio

sys.path.insert(0, str(Path.cwd().parent / "examples"))
from synthetic_data import BAND_NAMES, write_example_dataset  # noqa: E402

from pylamap import par_lamap_jax

OUT = Path(tempfile.mkdtemp(prefix="pylamap_quickstart_"))
SEED = 0

# %% [markdown]
# ## 1. A synthetic landscape
#
# An 80 x 80 raster of 30 m cells with five integer bands, and eight known sites, each a patch of
# cells around its centre.

# %%
raster_path, csv_path, sites, potential = write_example_dataset(
    OUT, height=80, width=80, n_sites=8, seed=SEED)

with rasterio.open(raster_path) as r:
    bands = r.read()
    print(f"{r.count} bands {list(r.descriptions)}, {r.height} x {r.width} cells, "
          f"{r.res[0]:.0f} m, {r.crs}, dtype {r.dtypes[0]}")

centres = sites.groupby("id")[["px", "py"]].mean()
fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
for ax, band, name in zip(axes, bands, BAND_NAMES):
    ax.imshow(band, cmap="gray")
    ax.scatter(centres.px, centres.py, s=12, c="tab:orange")
    ax.set_title(name)
    ax.set_axis_off()
fig.tight_layout()

# %% [markdown]
# ## 2. The site table
#
# One row per catchment cell of a known site: the site `id`, the cell's column `px` and row `py`,
# and one column per band, in the raster's band order. LAMAP builds each site's empirical
# distribution per band from these rows. Feature values are integers, because LAMAP integrates
# each distribution over integer windows (notebook 02 shows what goes wrong otherwise).

# %%
print(f"{sites['id'].nunique()} sites, {len(sites)} catchment cells")
sites.head()

# %% [markdown]
# ## 3. A surface with the JAX backend
#
# `maxsites` is `k`, the number of nearest known sites that contribute to each cell. The cell's
# value is the probability that it resembles at least one of them. `None` uses every site.
#
# The first call compiles the kernel, so it is slower than the ones that follow.

# %%
t0 = time.perf_counter()
surface_jax, profile = par_lamap_jax(
    df=sites,
    raster_path=str(raster_path),
    output_path=str(OUT / "surface_jax.tif"),
    maxsites=8,
    weightfun=None,
)
print(f"{surface_jax.shape[0] * surface_jax.shape[1]:,} cells in {time.perf_counter() - t0:.2f} s, "
      f"values in [{np.nanmin(surface_jax):.3g}, {np.nanmax(surface_jax):.3g}]")

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
axes[0].imshow(potential, cmap="viridis")
axes[0].set_title("latent potential the sites were drawn from")
im = axes[1].imshow(surface_jax, cmap="viridis", vmin=0, vmax=1)
axes[1].set_title("LAMAP surface, k = 8")
for ax in axes:
    ax.scatter(centres.px, centres.py, s=12, c="tab:orange")
    ax.set_axis_off()
fig.colorbar(im, ax=axes[1], shrink=0.8)
fig.tight_layout()


# %% [markdown]
# How well does the surface rank the cells of highest latent potential? The top 5 % of cells by
# potential stand in for unknown sites, and the AUC is the probability that one of them outranks a
# random cell (0.5 is chance).

# %%
def rank_auc(scores, truth, top_frac=0.05):
    positive = np.zeros(truth.size, dtype=bool)
    positive[np.argsort(truth.ravel())[-max(1, round(top_frac * truth.size)):]] = True
    ranks = np.empty(scores.size)
    ranks[np.argsort(scores.ravel(), kind="stable")] = np.arange(1, scores.size + 1)
    n_pos, n_neg = positive.sum(), (~positive).sum()
    return (ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


print(f"AUC {rank_auc(np.nan_to_num(surface_jax), potential):.3f}")

# %% [markdown]
# ## 4. The same surface with the Numba backend
#
# Numba is the CPU backend that computes in float64 (`pip install 'pylamap[numba]'`). With the same
# settings it gives the same surface as JAX, up to float32 rounding. Its defaults differ from JAX's,
# so the call below sets them explicitly: integer features as they are (`normalization=None`) and
# windows from the site standard deviation (`steps_method="std"`).

# %%
try:
    from pylamap import par_lamap_numba
except ImportError:
    par_lamap_numba = None
    print("Numba is not installed; skipping. pip install 'pylamap[numba]'")

if par_lamap_numba is not None:
    surface_numba, _ = par_lamap_numba(
        df=sites,
        raster_path=str(raster_path),
        output_path=str(OUT / "surface_numba.tif"),
        maxsites=8,
        weightfun=None,
        nosupport=0.0,
        normalization=None,
        steps_method="std",
        save_surface=True,
    )
    both = np.isfinite(surface_jax) & np.isfinite(surface_numba)
    print(f"largest |JAX - Numba| = {np.abs(surface_jax[both] - surface_numba[both]).max():.2e} "
          f"over {both.sum():,} cells")

# %% [markdown]
# ## 5. The number of neighbouring sites
#
# Each cell looks at its `k` nearest known sites. A small `k` keeps the surface local to the
# sites around each cell, a large `k` lets every site's environment count everywhere. In R, the
# cost grows as $k\,2^{k-1}$, which made large `k` impractical. pyLAMAP's cost grows linearly in `k`,
# so all sites (`maxsites=None`) is as cheap as any other choice.

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, k in zip(axes, [2, 4, None]):
    s, _ = par_lamap_jax(df=sites, raster_path=str(raster_path),
                         output_path=str(OUT / f"surface_k{k}.tif"), maxsites=k, weightfun=None)
    ax.imshow(s, cmap="viridis", vmin=0, vmax=1)
    ax.scatter(centres.px, centres.py, s=12, c="tab:orange")
    ax.set_title(f"k = {'all' if k is None else k}, AUC {rank_auc(np.nan_to_num(s), potential):.3f}")
    ax.set_axis_off()
fig.tight_layout()

# %% [markdown]
# ## Next
#
# - **01_cyprus**: the study window and the whole island of Cyprus, from the public data.
# - **02_settings**: `k`, integration windows, distance weighting and integer scaling.
# - **03_validation**: random and spatial cross-validation of a LAMAP setting.
# - **04_paper**: every table and quoted number of the paper, from the shipped results.
