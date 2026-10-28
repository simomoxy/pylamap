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
# # Settings: scaling, nodata, k, windows, weighting and interpolation
#
# LAMAP has no fitted parameters, but a handful of choices shape its surface. This notebook takes
# them in the order of the paper's table of practical choices, on the Cyprus study window of
# notebook 01:
#
# 1. Feature scaling: a band must vary over several integers.
# 2. Nodata: site samples on nodata cells distort the windows.
# 3. `k`, the number of neighbouring sites.
# 4. Integration windows.
# 5. Distance weighting.
# 6. Interpolation between integers.
#
# Which setting predicts best is a question for cross-validation (notebook 03 and the paper's
# sensitivity tables). Here we look at what each one does to the surface. Every run takes a few
# seconds on a laptop CPU, except those with all sites, which take about 30 s.

# %%
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from pylamap import LAMAPDataLoader, par_lamap_jax
from pylamap.utils_common import (calculate_steps, check_step_resolution, drop_nodata_samples,
                                  feature_columns)

ROOT = Path.cwd().parent
DATA = ROOT / "data" / "cyprus"
OUT = ROOT / "results" / "notebooks" / "settings"
OUT.mkdir(parents=True, exist_ok=True)

STACK = DATA / "multiband/nasadem_bottom_left/bronze_age_multiband_5band.tif"
SITES = DATA / "labels/nasadem_bottom_left/bronze_age_labels_radius=295_with_ids.tif"
if not (STACK.exists() and SITES.exists()):
    raise FileNotFoundError("Build the Cyprus inputs first (README, section Data).")


def load_sites(stack, feature_scales=None):
    """Site table of a stack: one row per catchment cell, samples rounded to integers."""
    loader = LAMAPDataLoader(
        features=None, feature_path=str(stack), label_path=str(SITES), meta_patches_path=None,
        period="bronze_age", dataset="DEM", kfold=5, use_pca=False, pca_components=3,
        normalization=None, feature_scales=feature_scales)
    table = loader.load_data("full")
    return (table, loader.applied_feature_scales) if feature_scales else table


raw_sites = load_sites(STACK)
BANDS = feature_columns(raw_sites)
sites, _ = drop_nodata_samples(raw_sites, BANDS)
centres = sites.groupby("id")[["px", "py"]].mean()

# The paper's settings. Each section changes one of them.
BASE = dict(maxsites=15, weightfun=None, nosupport=0.0, steps_method="std", normalization=None,
            save_surface=True)


def run(name, df=sites, raster=STACK, **changes):
    surface, _ = par_lamap_jax(df=df, raster_path=str(raster),
                               output_path=str(OUT / f"{name}.tif"), **{**BASE, **changes})
    return surface


def show(surfaces, step=2):
    fig, axes = plt.subplots(1, len(surfaces), figsize=(4.6 * len(surfaces), 5.2))
    for ax, (title, surface) in zip(np.atleast_1d(axes), surfaces.items()):
        im = ax.imshow(np.ma.masked_invalid(surface[::step, ::step]), cmap="viridis",
                       vmin=0, vmax=1, interpolation="nearest")
        ax.scatter(centres.px / step, centres.py / step, s=6, facecolors="none",
                   edgecolors="tab:red", linewidths=0.5)
        ax.set_title(title)
        ax.set_axis_off()
    fig.colorbar(im, ax=axes, shrink=0.7, label="LAMAP potential")


def compare(surfaces, reference):
    ref = surfaces[reference]
    rows = []
    for name, s in surfaces.items():
        both = np.isfinite(s) & np.isfinite(ref)
        rows.append({"setting": name, "mean": np.nanmean(s),
                     f"mean |diff| to {reference}": np.abs(s[both] - ref[both]).mean(),
                     "share of cells above 0.5": np.mean(s[np.isfinite(s)] > 0.5)})
    return pd.DataFrame(rows).set_index("setting").round(3)


reference = run("reference")

# %% [markdown]
# ## 1. Feature scaling
#
# LAMAP describes each site by the empirical distribution of its feature values on bins one
# integer wide, and the integration window around a cell's value is at least one bin on either
# side. With the standard-deviation window this is R's rule, `max(1, round(sd))`. A band that
# varies by less than one integer within the sites therefore gets a window several of its
# standard deviations wide, and returns nearly the same probability at every cell.
#
# Curvature is such a band. In its native units its standard deviation over the sites is about 0.2,
# which is why the stack stores it multiplied by 100. To see the effect, we write the stack again
# with curvature in native units and read the site table from it. pyLAMAP warns about the band and
# names the factor that fixes it.

# %%
UNSCALED = OUT / "stack_curvature_native.tif"
curv = BANDS.index("curvature")
with rasterio.open(STACK) as src:
    data, profile, names = src.read(), src.profile, src.descriptions
data[curv] /= 100
with rasterio.open(UNSCALED, "w", **profile) as dst:
    dst.write(data)
    dst.descriptions = names
native_sites, _ = drop_nodata_samples(load_sites(UNSCALED), BANDS)

for label, df in (("scaled x100", sites), ("native units", native_sites)):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = check_step_resolution(df[BANDS].to_numpy().T, BANDS)[curv]
    print(f"curvature, {label}: sd {e['sd']:.3g} over {e['n_levels']} integer levels, "
          f"window +/-{e['step']:.0f}, {e['window_sd_ratio']:.1f} sd wide")

# %%
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    native = run("curvature_native", df=native_sites, raster=UNSCALED)
for w in caught:
    if issubclass(w.category, UserWarning):
        print(w.message)

scaling = {"curvature x100": reference, "curvature in native units": native}
show(scaling)
compare(scaling, "curvature x100")

# %% [markdown]
# In native units, the curvature window spans 4.7 of the band's standard deviations, so almost
# every cell falls within it for every site. The band stops discriminating, the surface rises
# (from 27 % to 40 % of cells above 0.5), and the other four bands alone shape it. The fix is to
# scale the band, raster and site samples alike, when building the stack, and to record the factor.

# %% [markdown]
# pyLAMAP can apply the factor itself. `LAMAPDataLoader(feature_scales="auto")` picks a power of
# ten for each band whose standard deviation is too small for the integer grid and scales the site
# samples by it. Passed to the backend as `feature_scales`, the same factors scale the raster
# cells, and they are written to the output's tags. On the command line this is
# `--feature_scales auto`.

# %%
auto_sites, applied = load_sites(UNSCALED, feature_scales="auto")
auto_sites, _ = drop_nodata_samples(auto_sites, BANDS)
factors = {band: f for band, f in applied.items() if f != 1.0}
print(f"factors applied: {factors}")
auto = run("curvature_auto", df=auto_sites, raster=UNSCALED, feature_scales=factors)
with rasterio.open(OUT / "curvature_auto.tif") as r:
    print(f"output tags: {r.tags()}")
compare({"curvature x100": reference, "native, scaled automatically": auto}, "curvature x100")

# %% [markdown]
# ## 2. Nodata
#
# Site catchments near the coast reach into the sea, and a few cells on flat ground have no
# aspect. How such samples act depends on how the raster encodes nodata:
#
# - As NaN, as in these inputs, a sample stays in its site's sample count but outside its
#   distribution, so the site's distribution sums to less than one on that band, which lowers
#   the site's probability on it.
# - As a sentinel value such as -32768, the sample enters the distribution at that value and
#   stretches it, and with it the band's standard-deviation window.
#
# `drop_nodata_samples` removes both kinds, and the surface itself is computed on land cells only.
# Here the NaN samples change the surface only slightly, while a sentinel would widen every window
# about 25-fold.

# %%
SENTINEL = -32768.0
sentinel_sites = raw_sites.fillna({b: SENTINEL for b in BANDS})
print(f"{len(raw_sites) - len(sites)} of {len(raw_sites):,} site samples lie on nodata")
pd.DataFrame({
    "NaN kept": calculate_steps(raw_sites[BANDS].to_numpy().T, method="std", integer=True),
    "sentinel kept": calculate_steps(sentinel_sites[BANDS].to_numpy().T, method="std",
                                     integer=True),
    "dropped": calculate_steps(sites[BANDS].to_numpy().T, method="std", integer=True),
}, index=BANDS).astype(int)

# %%
nodata = {"dropped": reference, "NaN kept": run("nodata_nan", df=raw_sites)}
show(nodata)
compare(nodata, "dropped")

# %% [markdown]
# ## 3. The number of neighbouring sites `k`
#
# Each cell is scored against its `k` nearest sites. A small `k` keeps the surface local, so the
# cell resembles the sites around it, while all sites let every site's environment count
# everywhere. Since the score is the probability of resembling at least one of the `k` sites, it
# can only grow with `k`.
#
# In the paper's cross-validation, a small `k` (10 to 15) served survey completion on terrain, and
# all sites served extrapolation to unsurveyed regions.

# %%
by_k = {f"k = {k}": run(f"k{k}", maxsites=k) for k in (5, 15)}
by_k["k = 15"] = reference
by_k["all 105 sites"] = run("kall", maxsites=None)
show(by_k)
compare(by_k, "k = 15")

# %% [markdown]
# ## 4. Integration windows
#
# A cell's value counts as resembling a site on a band when it falls within the window around it,
# weighted by how much of the site's distribution the window holds. pyLAMAP offers three rules:
#
# - `std`: the standard deviation of the site samples per band, times `steps_scalar` (R's rule).
# - `quantile`: half the range between the 5th and 95th percentiles.
# - `adaptive`: a tenth of the range of the site samples.
#
# Explicit windows can also be passed as `steps`, one per band, which is how R takes them. Wider
# windows make every cell resemble more sites, so the surface rises overall.

# %%
features = sites[BANDS].to_numpy().T
windows = {
    "std x 0.5": calculate_steps(features, method="std", scalar=0.5, integer=True),
    "std x 1": calculate_steps(features, method="std", scalar=1.0, integer=True),
    "std x 2": calculate_steps(features, method="std", scalar=2.0, integer=True),
    "quantile": calculate_steps(features, method="quantile", integer=True),
    "adaptive": calculate_steps(features, method="adaptive", integer=True),
}
pd.DataFrame(windows, index=BANDS).astype(int)

# %%
by_window = {name: run(f"window_{i}", steps=w) for i, (name, w) in enumerate(windows.items())}
show(by_window)
compare(by_window, "std x 1")

# %% [markdown]
# ## 5. Distance weighting
#
# Each site's probability can be weighted by its distance $d_j$ to the cell before the union,
# relative to the farthest of the cell's `k` sites, $d_{\max}$:
#
# - `exponential`: $w_j = \exp(-\lambda\,d_j/d_{\max})$, with $\lambda$ = `weightparams[0]`.
# - `uniform`: $w_j = 1$ within $\lambda\,d_{\max}$ and 0 beyond it. A second entry in
#   `weightparams` sets an absolute distance in cells instead.
#
# Weighting lowers the contribution of distant sites, so it only lowers the surface. In the paper's
# cross-validation, exponential weighting with $\lambda = 1$ helped survey completion at every `k`
# and barely affected extrapolation.

# %%
by_weight = {
    "none": reference,
    "exponential, lambda = 1": run("w_exp1", weightfun="exponential", weightparams=[1.0]),
    "exponential, lambda = 3": run("w_exp3", weightfun="exponential", weightparams=[3.0]),
    "uniform, within 0.5 d_max": run("w_uni", weightfun="uniform", weightparams=[0.5]),
}
show(by_weight)
compare(by_weight, "none")

# %% [markdown]
# ## 6. Interpolation
#
# By default a site's distribution is read at whole integers. `interpolate=True` evaluates it
# between integers with a monotone cubic spline, as R's interpolation option does, and the window
# is then no longer rounded to whole integers. For bands that span hundreds of integers, as here,
# the two agree closely.

# %%
by_interp = {"integers": reference, "spline": run("spline", interpolate=True)}
show(by_interp)
compare(by_interp, "integers")

# %% [markdown]
# ## Next
#
# - **03_validation**: which of these settings predicts held-out sites best, by random and spatial
#   cross-validation.
