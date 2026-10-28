#!/usr/bin/env python3
"""
Presence-only k-fold cross-validation of LAMAP: uniform vs spatial folds.

WHAT ONE RUN COMPUTES
---------------------
For one dataset, period and input modality, every combination of
    protocol    uniform (random clusters) or spatial (contiguous regions)
    partition   seed of the fold assignment; duplicate partitions are skipped
    buffer      metres, spatial only: training clusters within B of the test
                fold, footprint to footprint, are removed for that fold
    setting     k, weighting, interpolation
gets one LAMAP surface per test fold, scored by pylamap.cv.score_pu: centre
pixels of the test sites against land cells outside every site disc. Uniform
and spatial folds share that population, so their difference is attributable
to which sites are held out. Spatial folds are scored a second time,
auc_regional, against the negatives of the test fold's own region only
(pylamap.cv.fold_regions): whether a surface ranks the held-out sites above
their own surroundings, not above other regions of the landscape. Uniform
folds hold out sites inside the surveyed area, whose region is the landscape,
so they carry no regional score.

Rows are appended to cv_results.csv as each surface finishes, and rows already
present are skipped on restart.

INPUTS
------
Every modality is written once to <output>/inputs/ as a float32 raster on the
label grid, with NaN outside the land mask (the DEM stack's finite cells) and
band names in the descriptions:
    dem       the five terrain bands of the LAMAP-ready stack
    landsat   the dry-season Landsat 8/9 surface-reflectance median composite
              (preprocessing/landsat_composite.py: SR_B1..SR_B7, QA-masked,
              June-September 2020-2024), x10000 to integers because pyLAMAP
              quantizes features on read; band sd is then 300-1,000 levels
"""

import argparse
import csv
import hashlib
import itertools
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from pylamap import cv
from pylamap.dataset import LAMAPDataLoader
from pylamap.utils_common import drop_nodata_samples, feature_columns

# The data root: $PYLAMAP_DATA_ROOT, else the repository's data/.
DATA = Path(os.environ.get("PYLAMAP_DATA_ROOT", Path(__file__).resolve().parents[2] / "data"))

# Paths relative to the data root; {period} is substituted.
DATASETS = {
    "cyprus": dict(
        discs="cyprus/labels/{period}_labels_radius=295_with_ids.tif",
        centres="cyprus/labels/{period}_labels_radius=1.tif",
        # One terrain stack serves every period on this grid; it is named
        # after the period it was first built for.
        dem="cyprus/multiband/nasadem_bottom_left/bronze_age_lamap5.tif",
        landsat="cyprus/multiband/nasadem_bottom_left/landsat_sr_median_jjas_2020_2024.tif",
        landsat_scale=10000.0, landsat_nodata=None, landsat_bands=range(1, 8)),
    "sagalassos": dict(
        discs="sagalassos/labels/{period}_labels_radius=295_with_ids.tif",
        centres="sagalassos/labels/{period}_labels_radius=1_with_ids.tif",
        dem="sagalassos/multiband/{period}_lamap8.tif",
        landsat="sagalassos/features/landsat_sr_median_jjas_2020_2024.tif",
        landsat_scale=10000.0, landsat_nodata=None, landsat_bands=range(1, 8)),
}
# The LAMAP-ready stacks (benchmark/scripts/build_feature_stack.py) start with
# the same five terrain bands on both study areas: dem, slope, aspect,
# curvature x100, dist_to_drainage_m. Flow accumulation and TWI are left out
# there because their sd is below one integer step; curvature is scaled x100
# for the same reason. Sagalassos' lamap8 adds three period-specific distance
# bands after these, which the terrain modality does not use.
TERRAIN_BANDS = 5

FIELDS = ["dataset", "period", "modality", "protocol", "seed", "partition",
          "buffer_km", "fold", "k", "weightfun", "weight_param", "interpolate",
          "n_train_clusters", "n_buffered_clusters", "n_test_clusters",
          "min_train_test_km", "train_samples", "auc", "n_pos", "n_neg",
          "auc_regional", "n_neg_regional", "seconds"]
KEY = ["dataset", "period", "modality", "protocol", "partition", "buffer_km",
       "fold", "k", "weightfun", "weight_param", "interpolate"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    p.add_argument("--period", required=True)
    p.add_argument("--modality", default="dem",
                   choices=["dem", "landsat", "landsat_rns", "landsat_pca3"])
    p.add_argument("--data-dir", type=Path, default=DATA)
    p.add_argument("--protocols", nargs="+", default=["uniform", "spatial"],
                   choices=["uniform", "spatial"])
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--folds", type=int, nargs="+", default=None,
                   help="Test folds to run (default all); for smoke tests")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--buffers-km", type=float, nargs="+", default=[0, 1, 2, 4, 8],
                   help="Spatial protocol only; uniform always runs at 0")
    p.add_argument("--k-values", type=int, nargs="+", default=[15],
                   help="0 = all sites")
    p.add_argument("--weightfun", nargs="+", default=["none"],
                   help="'none' or 'exponential:<lambda>'")
    p.add_argument("--interpolate", action="store_true")
    p.add_argument("--steps-method", default="std")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--save-surfaces", action="store_true",
                   help="Write each fold surface (large: one raster per row)")
    p.add_argument("--output", type=Path, default=Path("results/cv"))
    return p.parse_args()


def read(path, band=1):
    with rasterio.open(path) as src:
        return src.read(band), src.profile, src.transform


def prepare_input(a, spec, out_dir):
    """Write the modality's feature stack on the label grid, NaN off land."""
    path = out_dir / f"{a.dataset}_{a.period}_{a.modality}.tif"
    if path.exists():
        return path
    dem_path = a.data_dir / spec["dem"].format(period=a.period)
    with rasterio.open(dem_path) as src:
        dem = src.read(list(range(1, TERRAIN_BANDS + 1))).astype(np.float32)
        names = list(src.descriptions[:TERRAIN_BANDS])
        profile = src.profile
    land = np.isfinite(dem).all(axis=0)

    if a.modality == "dem":
        stack = dem
        tags = {}
    else:
        bands = list(spec["landsat_bands"])
        with rasterio.open(a.data_dir / spec["landsat"]) as src:
            stack = src.read(bands).astype(np.float32)
            src_names = src.descriptions
        if spec["landsat_nodata"] is not None:
            land &= ~(stack == spec["landsat_nodata"]).all(axis=0)
        stack = np.round(stack * spec["landsat_scale"])
        names = [src_names[b - 1] or f"landsat_b{b}" for b in bands]
        land &= np.isfinite(stack).all(axis=0)
        stack, names, tags = landsat_variant(a.modality, stack, names, land)
    stack[:, ~land] = np.nan

    profile = {k: v for k, v in profile.items()
               if k not in ("blockxsize", "blockysize", "tiled")}
    profile.update(count=stack.shape[0], dtype="float32", nodata=np.nan,
                   compress="deflate")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(stack)
        dst.descriptions = tuple(names)
        dst.update_tags(**tags)
    return path


def landsat_variant(modality, stack, names, land, n_fit=200_000, seed=0):
    """All seven bands, red/NIR/SWIR1, or the first three principal components.

    LAMAP multiplies per-band probabilities as if the bands were independent;
    the seven reflectance bands are strongly correlated, so the subset and the
    PCA test whether that double counting costs accuracy. Components come from
    the z-scored bands over land (fit on n_fit random land cells), and each is
    scaled to sd 1000 and rounded, the integer resolution pyLAMAP needs.
    """
    if modality == "landsat":
        return stack, names, {}
    if modality == "landsat_rns":
        keep = [i for i, n in enumerate(names)
                if any(t in n for t in ("SR_B4", "SR_B5", "SR_B6"))]
        if len(keep) != 3:
            raise ValueError(f"red/NIR/SWIR1 not identifiable in band names {names}")
        return stack[keep], [names[i] for i in keep], {"VARIANT": "SR_B4,SR_B5,SR_B6"}
    x = stack[:, land].T.astype(np.float64)                 # (n_land, n_bands)
    mu, sd = x.mean(0), x.std(0)
    z = (x - mu) / sd
    rng = np.random.default_rng(seed)
    fit = z[rng.choice(len(z), min(n_fit, len(z)), replace=False)]
    _, sv, vt = np.linalg.svd(fit - fit.mean(0), full_matrices=False)
    explained = (sv ** 2 / (sv ** 2).sum())[:3]
    pcs = z @ vt[:3].T
    pcs = np.round(pcs / pcs.std(0) * 1000)
    out = np.full((3,) + stack.shape[1:], np.nan, np.float32)
    out[:, land] = pcs.T
    tags = {"VARIANT": "PCA of z-scored SR_B1..SR_B7 over land, PCs scaled to sd 1000",
            "EXPLAINED_VARIANCE": ",".join(f"{e:.4f}" for e in explained)}
    print(f"  PCA: first three components explain "
          f"{', '.join(f'{100 * e:.1f}%' for e in explained)} of the variance")
    return out, ["PC1", "PC2", "PC3"], tags


def site_table(raster, discs_path):
    """Every disc pixel as a training sample, minus samples off land."""
    loader = LAMAPDataLoader(features=None, feature_path=str(raster),
                             label_path=str(discs_path), dataset="DEM",
                             normalization=None)
    df = loader.load_data("full")
    df, _ = drop_nodata_samples(df, feature_columns(df))
    return df[np.isfinite(df[feature_columns(df)]).all(axis=1)].reset_index(drop=True)


def parse_weight(w):
    if w == "none":
        return None, None
    name, _, param = w.partition(":")
    return name, float(param or 1.0)


def partitions(a, clusters):
    """(protocol, seed, key, folds) for each distinct partition requested."""
    seen = set()
    for protocol in a.protocols:
        for seed in a.seeds:
            folds = (cv.uniform_folds(clusters.n, a.n_folds, seed)
                     if protocol == "uniform"
                     else cv.spatial_folds(clusters.centroids, a.n_folds, seed))
            key = hashlib.sha1(repr(cv.partition_key(folds)).encode()).hexdigest()[:10]
            if (protocol, key) in seen:
                print(f"  {protocol} seed {seed}: same partition as an earlier "
                      f"seed, skipped")
                continue
            seen.add((protocol, key))
            yield protocol, seed, key, folds


def main():
    # Imported here so site_table and the dataset specs load without Numba
    # (profile_memory.py reuses them under the JAX module stack).
    from pylamap.parlamap import par_lamap_numba

    a = parse_args()
    spec = DATASETS[a.dataset]
    out = a.output / f"{a.dataset}_{a.period}_{a.modality}"
    (out / "inputs").mkdir(parents=True, exist_ok=True)

    raster = prepare_input(a, spec, out / "inputs")
    discs_path = a.data_dir / spec["discs"].format(period=a.period)
    discs, _, transform = read(discs_path)
    land = np.isfinite(read(raster)[0])
    centres, _, _ = read(a.data_dir / spec["centres"].format(period=a.period))
    clusters = cv.site_clusters(discs, transform)
    edge = cv.edge_distances(clusters)

    df = site_table(raster, discs_path)
    sample_cluster = df["id"].astype(int).map(clusters.site_cluster).to_numpy()
    n_sites = df["id"].nunique()
    print(f"{a.dataset} {a.period} {a.modality}: {n_sites} sites, "
          f"{clusters.n} clusters, {len(df):,} training samples")

    results = out / "cv_results.csv"
    done = set()
    if results.exists():
        prev = pd.read_csv(results, dtype=str, keep_default_na=False)
        done = set(map(tuple, prev[KEY].to_numpy()))
    new_file = not results.exists()
    fh = open(results, "a", newline="")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    for protocol, seed, key, folds in partitions(a, clusters):
        pd.DataFrame(dict(cluster=np.arange(clusters.n), fold=folds,
                          x=clusters.centroids[:, 0], y=clusters.centroids[:, 1],
                          radius_m=clusters.radii)
                     ).to_csv(out / f"folds_{protocol}_{key}.csv", index=False)
        regions = (cv.fold_regions(folds, clusters, transform, land)
                   if protocol == "spatial" else None)
        buffers = a.buffers_km if protocol == "spatial" else [0.0]
        for fold, buffer_km, k, w in itertools.product(
                a.folds or range(a.n_folds), buffers, a.k_values, a.weightfun):
            wname, wparam = parse_weight(w)
            row_key = tuple(str(v) for v in (
                a.dataset, a.period, a.modality, protocol, key, float(buffer_km),
                fold, k, w, "" if wparam is None else wparam, a.interpolate))
            if row_key in done:
                continue
            train, buffered, test = cv.split(folds, fold, edge, buffer_km * 1000)
            train_df = df[np.isin(sample_cluster, train)]
            t0 = time.perf_counter()
            surface, _ = par_lamap_numba(
                df=train_df, raster_path=str(raster), output_path=str(out),
                maxsites=k or None, weightfun=wname,
                weightparams=None if wparam is None else np.array([wparam]),
                nosupport=0.0, interpolate=a.interpolate,
                steps_method=a.steps_method, normalization=None,
                mask_nodata=True, num_workers=a.workers,
                save_surface=a.save_surfaces)
            seconds = time.perf_counter() - t0
            surface = np.asarray(surface, dtype=np.float64).reshape(discs.shape)
            score = cv.score_pu(surface, centres, clusters, test)
            if regions is not None:
                regional = cv.score_pu(surface, centres, clusters, test,
                                       region=regions == fold)
                score.update(auc_regional=regional["auc"],
                             n_neg_regional=regional["n_neg"])
            row = dict(zip(KEY, row_key), seed=seed,
                       n_train_clusters=len(train),
                       n_buffered_clusters=len(buffered),
                       n_test_clusters=len(test),
                       min_train_test_km=float(edge[np.ix_(train, test)].min()) / 1000,
                       train_samples=len(train_df), seconds=seconds, **score)
            writer.writerow(row)
            fh.flush()
            print(f"  {protocol:7s} {key} B={buffer_km:g} km fold {fold} k={k} "
                  f"{w}: AUC {score['auc']:.4f}"
                  + (f", regional {score['auc_regional']:.4f}"
                     if "auc_regional" in score else "")
                  + f" ({score['n_pos']} pos, "
                  f"{len(train)} train / {len(buffered)} buffered clusters) "
                  f"{seconds:.0f} s", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
