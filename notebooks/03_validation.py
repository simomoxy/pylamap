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
# # Validation: random and spatial cross-validation
#
# How well does a LAMAP setting predict sites it has not seen? This notebook runs the paper's
# cross-validation on the Cyprus study window, with Hellenistic settlements on the five terrain
# bands, for one random and one spatial partition:
#
# 1. Group the sites into clusters of touching catchments, the unit that is held out.
# 2. Partition the clusters into five folds, at random and as contiguous regions.
# 3. For each test fold, compute a surface from the other folds and score it.
# 4. Compare k = 20 with all sites under both tasks.
#
# Random folds hold out sites inside the surveyed area, which asks whether LAMAP completes a survey.
# Spatial folds hold out whole regions, which asks whether it extrapolates into unsurveyed land.
# The 20 surfaces take about 10 minutes on a laptop CPU, most of it the runs with all sites.

# %%
import hashlib
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from pylamap import LAMAPDataLoader, cv, par_lamap_jax
from pylamap.utils_common import drop_nodata_samples, feature_columns

ROOT = Path.cwd().parent
DATA = ROOT / "data" / "cyprus"
STACK = DATA / "multiband/nasadem_bottom_left/bronze_age_lamap5.tif"
DISCS = DATA / "labels/hellenistic_labels_radius=295_with_ids.tif"
CENTRES = DATA / "labels/hellenistic_labels_radius=1.tif"
if not all(p.exists() for p in (STACK, DISCS, CENTRES)):
    raise FileNotFoundError("Build the Cyprus inputs first (README, section Data).")

with rasterio.open(DISCS) as r:
    discs, transform = r.read(1), r.transform
with rasterio.open(CENTRES) as r:
    centres = r.read(1)
with rasterio.open(STACK) as r:
    land = np.isfinite(r.read()).all(axis=0)

# %% [markdown]
# ## 1. Sites and clusters
#
# Each settlement is a disc of 295 m radius, and a separate raster marks its centre pixel. Sites
# whose discs touch form one cluster. A fold always holds out whole clusters: holding out one site
# of a touching pair would leave part of the same footprint in training.

# %%
clusters = cv.site_clusters(discs, transform)
edge = cv.edge_distances(clusters)

loader = LAMAPDataLoader(features=None, feature_path=str(STACK), label_path=str(DISCS),
                         dataset="DEM", normalization=None)
sites = loader.load_data("full")
BANDS = feature_columns(sites)
sites, _ = drop_nodata_samples(sites, BANDS)
sites = sites.reset_index(drop=True)
sample_cluster = sites["id"].astype(int).map(clusters.site_cluster).to_numpy()
print(f"{sites['id'].nunique()} sites in {clusters.n} clusters, {len(sites):,} catchment cells, "
      f"bands {BANDS}")

# %% [markdown]
# ## 2. Random and spatial folds
#
# `uniform_folds` assigns the clusters to five folds at random. `spatial_folds` groups them into
# five contiguous regions by K-means on their centroids, with fold sizes differing by at most one.
# Each seed gives one partition. The paper uses ten random and eight distinct spatial partitions,
# and here we take the first of each.
#
# For spatial folds, every land cell belongs to the fold of its nearest cluster. That region is
# where the held-out sites are scored, against their own surroundings.

# %%
SEED = 0
partitions = {"random": cv.uniform_folds(clusters.n, 5, SEED),
              "spatial": cv.spatial_folds(clusters.centroids, 5, SEED)}
regions = cv.fold_regions(partitions["spatial"], clusters, transform, land)

step = 4
fig, axes = plt.subplots(1, 3, figsize=(15, 6))
cmap = plt.get_cmap("tab10", 5)
for ax, (name, folds) in zip(axes, partitions.items()):
    ax.imshow(np.ma.masked_where(~land, land)[::step, ::step], cmap="Greys", vmin=0, vmax=3)
    fold_of_disc = np.where(clusters.labels >= 0, np.asarray(folds)[clusters.labels], -1)
    ax.imshow(np.ma.masked_less(fold_of_disc, 0)[::step, ::step], cmap=cmap, vmin=-0.5,
              vmax=4.5, interpolation="nearest")
    ax.set_title(f"{name} folds")
axes[2].imshow(np.ma.masked_less(regions, 0)[::step, ::step], cmap=cmap, vmin=-0.5, vmax=4.5,
               interpolation="nearest")
axes[2].set_title("spatial fold regions")
for ax in axes:
    ax.set_axis_off()
fig.tight_layout()

# %% [markdown]
# ## 3. The buffer
#
# Close to a held-out region, training sites share its environment and make extrapolation look
# easier than it is. For each spatial test fold, training clusters whose footprint lies within a
# buffer of the test clusters' footprints are therefore removed from training, for that fold only.
# The paper's main results use 4 km.

# %%
BUFFER_KM = 4.0
rows = []
for fold in range(5):
    train, buffered, test = cv.split(partitions["spatial"], fold, edge, BUFFER_KM * 1000)
    rows.append(dict(fold=fold, test=len(test), buffered=len(buffered), train=len(train)))
pd.DataFrame(rows).set_index("fold").rename(columns=lambda c: f"{c} clusters")

# %% [markdown]
# ## 4. Cross-validation
#
# For each test fold, LAMAP is computed from the training sites with the paper's settings. The
# score is the ROC-AUC of the held-out sites' centre pixels against land cells outside every
# catchment: the probability that a held-out site outranks a random cell.
#
# - Random folds (survey completion) are scored against the whole landscape.
# - Spatial folds (extrapolation) are scored against the land of their own region only.
#
# We compare k = 20 with all sites, the paper's main comparison.
#
# The surfaces are computed with the Numba backend where it is installed, as in the paper, and
# with JAX otherwise. JAX then returns a ranking score instead of the probability, because the
# probability saturates in float32 (section 5).

# %%
SETTINGS = dict(weightfun=None, nosupport=0.0, steps_method="std", normalization=None,
                save_surface=False)
try:
    from pylamap import par_lamap_numba as lamap
    BACKEND = "numba"
except ImportError:
    from functools import partial
    lamap, BACKEND = partial(par_lamap_jax, score="neg_log_complement"), "jax"
print(f"backend: {BACKEND}")
K_VALUES = {"k = 20": 20, "all sites": None}

results = []
for name, folds in partitions.items():
    buffer_km = BUFFER_KM if name == "spatial" else 0.0
    for fold in range(5):
        train, _, test = cv.split(folds, fold, edge, buffer_km * 1000)
        train_sites = sites[np.isin(sample_cluster, train)]
        for label, k in K_VALUES.items():
            t0 = time.perf_counter()
            surface, _ = lamap(df=train_sites, raster_path=str(STACK), output_path="",
                               maxsites=k, **SETTINGS)
            surface = np.asarray(surface, dtype=np.float64).reshape(land.shape)
            region = regions == fold if name == "spatial" else None
            score = cv.score_pu(surface, centres, clusters, test, region=region)
            results.append(dict(task="extrapolation" if name == "spatial" else "survey completion",
                                fold=fold, setting=label, auc=score["auc"],
                                held_out=score["n_pos"], seconds=time.perf_counter() - t0))
        print(f"{name} fold {fold}: " + ", ".join(
            f"{r['setting']} {r['auc']:.3f}" for r in results[-len(K_VALUES):]))

results = pd.DataFrame(results)

# %%
table = results.pivot_table(index=["task", "fold"], columns="setting", values="auc")
table = table[list(K_VALUES)]
summary = table.groupby(level="task").agg(["mean", "std"])
display(table.round(3))
summary.round(3)

# %% [markdown]
# On these partitions, all sites tend to do better at extrapolation and k = 20 at survey completion,
# as in the paper. One partition is not enough to say so. The paper repeats this over all
# partitions and tests the difference fold by fold (paired Wilcoxon tests, Holm-adjusted).

# %% [markdown]
# ## 5. Against the paper's runs
#
# Where the shipped results are at hand, the cell below compares the AUCs fold by fold. With Numba
# they are the paper's, up to the order of floating-point sums.
#
# With JAX they differ for all sites. JAX computes in float32, which cannot tell values apart that
# lie within about $6\times10^{-8}$ of 1. With all sites, many cells come that close to 1 and tie
# at exactly 1, and the AUC counts a tie as half a win. On spatial fold 1, for example, 92,805 of
# the region's 352,941 negative cells and 23 of its 35 held-out sites tie at 1, and the AUC is
# 0.740 instead of 0.725. `score="neg_log_complement"` returns $-\log(1-P)$ instead, which orders
# cells as the probability does but does not saturate. With it, JAX's AUCs on these folds lie
# within 0.002 of the paper's (0.726 on fold 1).

# %%
SHIPPED = Path(os.environ.get("PYLAMAP_FROZEN", ROOT / "PATTERNS/frozen_results")) / "cross_validation"
if (SHIPPED / "spatial/cyprus_hellenistic_dem/cv_results.csv").exists():
    rows = []
    for name, folds in partitions.items():
        protocol = "spatial" if name == "spatial" else "uniform"
        key = hashlib.sha1(repr(cv.partition_key(folds)).encode()).hexdigest()[:10]
        paper = pd.read_csv(SHIPPED / protocol / "cyprus_hellenistic_dem/cv_results.csv")
        paper = paper[(paper["partition"] == key) & (paper["weightfun"] == "none")
                      & (paper["buffer_km"] == (BUFFER_KM if protocol == "spatial" else 0.0))]
        column = "auc_regional" if protocol == "spatial" else "auc"
        task = "extrapolation" if protocol == "spatial" else "survey completion"
        for label, k in K_VALUES.items():
            ours = results[(results["task"] == task) & (results["setting"] == label)]
            theirs = paper[paper["k"] == (k or 0)].set_index("fold")[column]
            diff = np.abs(ours.set_index("fold")["auc"] - theirs)
            rows.append(dict(task=task, setting=label, folds=len(diff),
                             largest_difference=diff.max()))
    # Numba reproduces the paper's float64 runs up to summation order; JAX's
    # ranking score lies within 0.002 of them on these folds.
    TOLERANCE = {"numba": 1e-9, "jax": 0.005}[BACKEND]
    check = pd.DataFrame(rows)
    check["within_tolerance"] = check["largest_difference"] <= TOLERANCE
    display(check)
    print(f"{BACKEND}: all folds within {TOLERANCE:g} of the paper: "
          f"{bool(check['within_tolerance'].all())}")
else:
    print("PATTERNS/frozen_results not found; skipping the comparison")

# %% [markdown]
# ## Next
#
# - **04_paper**: every table and quoted number of the paper, from the shipped results.
