#!/usr/bin/env python3
"""
MaxEnt and logistic regression on the folds of the LAMAP cross-validation,
and LAMAP itself re-scored with Kvamme's gain.

SAME FOLDS, SAME EXAM
---------------------
Partitions are read back from the fold files run_cv.py wrote, so every model
sees the clusters LAMAP saw, with the same buffer rule (pylamap.cv.split).
Every surface is scored by the population of pylamap.cv.score_pu: centre
pixels of the test sites against land cells outside every site disc, and for
spatial folds a second time against the test fold's own region.

TRAINING DATA OF THE FITTED MODELS
----------------------------------
Presences are the centre pixels of the training sites, one per site; disc
pixels would turn the label into a distance-to-site rule. The background is
n_bg land cells drawn uniformly outside the training sites' discs, the usual
MaxEnt background, with a seed fixed per (partition, fold, buffer). Features
are the modality's input stack (the rasters LAMAP read), standardised inside
each model. LAMAP needs no background and trains on all disc pixels of the
training sites, as in run_cv.py.

LAMAP
-----
Recomputed with the Numba backend of run_cv.py, unweighted, at the k values
given, so that its gain is measured on the surfaces the AUC came from; the AUC
is checked against cv_results.csv where that row exists. (JAX's float32 sets a
few hundred all-site cells to exactly 0, and those ties move the AUC in the
third decimal.)

Spatial folds that repeat across partitions (same test and training clusters,
cv_summary.distinct) are computed once, at their first occurrence.

Rows are appended to <output>/<dataset>_<period>_<modality>/baseline_results.csv
and rows already present are skipped on restart.

Usage:
    PYTHONPATH=src python benchmark/scripts/run_baselines.py \\
        --dataset cyprus --period hellenistic --modality dem \\
        --models maxent lr lamap --lamap-k 20 0 --lamap-buffers-km 4
"""

import argparse
import csv
import hashlib
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from baselines import kvamme, logistic, maxent                      # noqa: E402
from run_cv import DATA, DATASETS, read, site_table                 # noqa: E402
from pylamap import cv                                              # noqa: E402

QUANTILES = (0.1, 0.2)
FIELDS = (["dataset", "period", "modality", "protocol", "partition", "buffer_km",
           "fold", "model", "k", "n_train_clusters", "n_train_pos", "n_bg",
           "auc", "n_pos", "n_neg", "auc_regional", "n_neg_regional"]
          + [f"{m}_{s}{int(q * 100)}" for s in ("", "regional_") for q in QUANTILES
             for m in ("area", "sites", "gain")]
          + ["seconds"])
KEY = ["dataset", "period", "modality", "protocol", "partition", "buffer_km",
       "fold", "model", "k"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    p.add_argument("--period", required=True)
    p.add_argument("--modality", default="dem", choices=["dem", "landsat_rns"])
    p.add_argument("--data-dir", type=Path, default=DATA)
    p.add_argument("--cv-dir", type=Path, default=Path("results/cv"),
                   help="run_cv.py output: fold files, inputs, cv_results.csv")
    p.add_argument("--protocols", nargs="+", default=["uniform", "spatial"],
                   choices=["uniform", "spatial"])
    p.add_argument("--buffers-km", type=float, nargs="+", default=[0, 1, 2, 4, 8])
    p.add_argument("--models", nargs="+", default=["maxent", "lr"],
                   choices=["maxent", "lr", "lamap"])
    p.add_argument("--lamap-k", type=int, nargs="+", default=[20, 0], help="0 = all sites")
    p.add_argument("--lamap-buffers-km", type=float, nargs="+", default=[4.0],
                   help="Spatial buffers at which LAMAP is recomputed")
    p.add_argument("--n-bg", type=int, default=10_000)
    p.add_argument("--workers", type=int, default=8, help="Numba threads for LAMAP")
    p.add_argument("--output", type=Path, default=Path("results/cv/baselines"))
    return p.parse_args()


def score(surface, centres, clusters, test, region=None):
    """AUC (pylamap.cv.score_pu) and Kvamme's gain on the same population."""
    out = cv.score_pu(surface, centres, clusters, test, region=region)
    land = np.isfinite(surface)
    pos = land & (centres > 0) & np.isin(clusters.labels, np.asarray(test))
    neg = land & (clusters.labels < 0)
    if region is not None:
        neg &= region
    s_pos, s_pop = surface[pos], np.concatenate([surface[pos], surface[neg]])
    for q in QUANTILES:
        area, sites, gain = kvamme(s_pos, s_pop, q)
        tag = int(q * 100)
        out.update({f"area_{tag}": area, f"sites_{tag}": sites, f"gain_{tag}": gain})
    return out


def seed_of(*parts):
    return int(hashlib.sha1(repr(parts).encode()).hexdigest()[:8], 16)


def main():
    a = parse_args()
    spec = DATASETS[a.dataset]
    name = f"{a.dataset}_{a.period}_{a.modality}"
    out_dir = a.output / name
    out_dir.mkdir(parents=True, exist_ok=True)

    raster = a.cv_dir / "spatial" / name / "inputs" / f"{name}.tif"
    with rasterio.open(raster) as src:
        stack = src.read().astype(np.float64)
    land = np.isfinite(stack).all(axis=0)
    X_land = stack[:, land].T                                     # (n_land, bands)
    land_index = -np.ones(land.shape, np.int64)
    land_index[land] = np.arange(land.sum())

    discs_path = a.data_dir / spec["discs"].format(period=a.period)
    discs, _, transform = read(discs_path)
    centres, _, _ = read(a.data_dir / spec["centres"].format(period=a.period))
    clusters = cv.site_clusters(discs, transform)
    edge = cv.edge_distances(clusters)
    centre_mask = land & (centres > 0) & (clusters.labels >= 0)
    centre_cluster = clusters.labels[centre_mask]
    X_centres = stack[:, centre_mask].T
    land_cluster = clusters.labels[land]                          # -1 off every disc

    lamap_df = sample_cluster = None
    if "lamap" in a.models:
        lamap_df = site_table(raster, discs_path)
        sample_cluster = lamap_df["id"].astype(int).map(clusters.site_cluster).to_numpy()
        from pylamap.parlamap import par_lamap_numba

    reference = {}
    for protocol in a.protocols:
        f = a.cv_dir / protocol / name / "cv_results.csv"
        if f.exists():
            r = pd.read_csv(f, keep_default_na=False, na_values=[""])
            r = r[r["weightfun"] == "none"]
            for row in r.itertuples():
                reference[(protocol, row.partition, float(row.buffer_km),
                           int(row.fold), int(row.k))] = row.auc

    results = out_dir / "baseline_results.csv"
    done = set()
    if results.exists():
        prev = pd.read_csv(results, dtype=str, keep_default_na=False)
        done = set(map(tuple, prev[KEY].to_numpy()))
    new = not results.exists()
    fh = open(results, "a", newline="")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if new:
        writer.writeheader()
    tmp = Path(tempfile.mkdtemp(prefix="baselines_"))

    seen = set()                                      # test-cluster sets done
    for protocol in a.protocols:
        for fold_file in sorted((a.cv_dir / protocol / name).glob(f"folds_{protocol}_*.csv")):
            partition = fold_file.stem.split("_")[-1]
            folds = pd.read_csv(fold_file).sort_values("cluster")["fold"].to_numpy()
            regions = (cv.fold_regions(folds, clusters, transform, land)
                       if protocol == "spatial" else None)
            buffers = a.buffers_km if protocol == "spatial" else [0.0]
            for fold in np.unique(folds):
                members = frozenset(np.flatnonzero(folds == fold))
                if protocol == "spatial":
                    if members in seen:
                        continue
                    seen.add(members)
                for buffer_km in buffers:
                    train, buffered, test = cv.split(folds, fold, edge, buffer_km * 1000)
                    region = regions == fold if regions is not None else None
                    jobs = [(m, 0) for m in a.models if m != "lamap"]
                    if "lamap" in a.models and (protocol == "uniform"
                                                or buffer_km in a.lamap_buffers_km):
                        jobs += [("lamap", k) for k in a.lamap_k]
                    for model, k in jobs:
                        key = tuple(str(v) for v in (a.dataset, a.period, a.modality,
                                    protocol, partition, float(buffer_km), int(fold), model, k))
                        if key in done:
                            continue
                        t0 = time.perf_counter()
                        n_pos = n_bg = 0
                        if model == "lamap":
                            train_df = lamap_df[np.isin(sample_cluster, train)]
                            surface, _ = par_lamap_numba(
                                df=train_df, raster_path=str(raster), output_path=str(tmp),
                                maxsites=k or None, weightfun=None, nosupport=0.0,
                                steps_method="std", normalization=None,
                                mask_nodata=True, num_workers=a.workers,
                                save_surface=False)
                            surface = np.asarray(surface, np.float64).reshape(land.shape)
                            surface[~land] = np.nan
                        else:
                            X_pos = X_centres[np.isin(centre_cluster, train)]
                            pool = np.flatnonzero(~np.isin(land_cluster, train))
                            rng = np.random.default_rng(seed_of(partition, int(fold), buffer_km))
                            bg = rng.choice(pool, min(a.n_bg, len(pool)), replace=False)
                            scorer = (maxent(X_land[bg], X_pos, seed=seed_of(partition, int(fold)))
                                      if model == "maxent" else logistic(X_land[bg], X_pos))
                            surface = np.full(land.shape, np.nan)
                            surface[land] = scorer(X_land)
                            n_pos, n_bg = len(X_pos), len(bg)
                        seconds = time.perf_counter() - t0
                        s = score(surface, centres, clusters, test)
                        row = dict(zip(KEY, key), n_train_clusters=len(train),
                                   n_train_pos=n_pos, n_bg=n_bg, seconds=round(seconds, 2),
                                   auc=s["auc"], n_pos=s["n_pos"], n_neg=s["n_neg"])
                        row.update({k_: v for k_, v in s.items()
                                    if k_.startswith(("area_", "sites_", "gain_"))})
                        if region is not None:
                            r = score(surface, centres, clusters, test, region=region)
                            row.update(auc_regional=r["auc"], n_neg_regional=r["n_neg"])
                            row.update({k_.replace("_", "_regional_", 1): v
                                        for k_, v in r.items()
                                        if k_.startswith(("area_", "sites_", "gain_"))})
                        writer.writerow(row)
                        fh.flush()
                        ref = reference.get((protocol, partition, float(buffer_km), int(fold), k))
                        check = (f" (cv_results {ref:.4f})"
                                 if model == "lamap" and ref is not None else "")
                        print(f"  {protocol:7s} {partition} B={buffer_km:g} fold {fold} "
                              f"{model}{'' if model != 'lamap' else f' k={k}'}: "
                              f"AUC {row['auc']:.4f}{check}"
                              + (f", regional {row['auc_regional']:.4f}"
                                 if region is not None else "")
                              + f", gain@10 {row['gain_10']:.3f} {seconds:.1f} s", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
