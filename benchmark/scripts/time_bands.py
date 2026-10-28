#!/usr/bin/env python3
"""
Full-surface runtime against the number of feature bands, in the k-sweep's
timing scope.

WHAT IS TIMED
-------------
One full Cyprus surface per (band set, k): raster load, lookup-table build,
kernel and TIF write, the scope run_benchmark_jax.py --full-run and the
k-sweep report. One cold call compiles; the reported time is the mean of the
warm repeats after it. The band sets are the first n bands of the memory
profile's stack (benchmark/scripts/profile_memory.py): the five terrain bands,
then the seven Landsat 8/9 surface-reflectance bands stored x10000. The
reflectance bands widen the integer range of the site features, and with it
the width of every lookup table, so time against bands separates the cost of
table width from the cost of raster size, which stays fixed here.

Rows are written to <output>/<backend>/band_timing.csv.

Usage:
    python benchmark/scripts/time_bands.py --backend jax --data-dir DIR \\
        --bands 1 3 5 8 12 --k-values 15 0 --repeats 3
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

FIELDS = ["backend", "dataset", "period", "n_bands", "bands", "k", "land_cells",
          "n_sites", "max_int_range", "cold_seconds", "warm_mean", "warm_std",
          "repeats", "jax_chunk"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--backend", required=True, choices=["numba", "jax"])
    p.add_argument("--dataset", default="cyprus", choices=["cyprus"])
    p.add_argument("--period", default="bronze_age")
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--bands", nargs="+", type=int, default=[1, 3, 5, 8, 12])
    p.add_argument("--k-values", nargs="+", type=int, default=[15, 0],
                   help="0 = all sites")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--workers", type=int, default=16, help="Numba threads")
    p.add_argument("--output", type=Path, default=Path("results/benchmark/bands"))
    return p.parse_args()


def max_int_range(df, feats):
    """Lookup-table width: every site's table per band is padded to the widest
    integer support of any one site's features in any band."""
    g = df.groupby("id")[feats]
    width = np.ceil(g.max()) - np.floor(g.min()) + 1
    return int(width.to_numpy().max())


def surface_fn(backend, workers):
    """One full-surface call with the k-sweep's arguments."""
    if backend == "jax":
        from pylamap.lamap_jax import par_lamap_jax as run
        extra = {}
    else:
        from pylamap.parlamap import par_lamap_numba as run
        extra = dict(num_workers=workers, mask_nodata=True)

    def call(df, raster, out_tif, k):
        run(df=df, raster_path=str(raster), output_path=str(out_tif),
            maxsites=k or None, weightfun=None, nosupport=0.0,
            steps_method="std", normalization=None, save_surface=True, **extra)
    return call


def main():
    import os
    import pandas as pd
    from profile_memory import prepare, write_window
    from pylamap.utils_common import feature_columns

    a = parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    stack_path, sites_path = prepare(a)
    sites = pd.read_csv(sites_path, dtype=np.float64, float_precision="round_trip")
    feats = feature_columns(sites)
    out_dir = a.output / a.backend
    (out_dir / "windows").mkdir(parents=True, exist_ok=True)
    results = out_dir / "band_timing.csv"
    new = not results.exists()
    fh = open(results, "a", newline="")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if new:
        writer.writeheader()
    call = surface_fn(a.backend, a.workers)

    for n in a.bands:
        keep = feats[:n]
        df = sites[[c for c in sites.columns if c not in feats] + keep].copy()
        raster, *_, land = write_window(stack_path, "full", n, out_dir / "windows")
        for k in a.k_values:
            out_tif = out_dir / "windows" / f"surface_b{n}_k{k}.tif"
            t0 = time.perf_counter()
            call(df, raster, out_tif, k)
            cold = time.perf_counter() - t0
            warm = []
            for _ in range(a.repeats):
                t0 = time.perf_counter()
                call(df, raster, out_tif, k)
                warm.append(time.perf_counter() - t0)
            row = dict(backend=a.backend, dataset=a.dataset, period=a.period,
                       n_bands=n, bands=";".join(keep), k=k, land_cells=land,
                       n_sites=int(df["id"].nunique()),
                       max_int_range=max_int_range(df, keep),
                       cold_seconds=round(cold, 3),
                       warm_mean=round(float(np.mean(warm)), 3),
                       warm_std=round(float(np.std(warm, ddof=1)), 3)
                       if len(warm) > 1 else 0.0,
                       repeats=len(warm),
                       jax_chunk=os.environ.get("PYLAMAP_JAX_CHUNK", "200000")
                       if a.backend == "jax" else "")
            writer.writerow(row)
            fh.flush()
            print(f"  {a.backend} {n} bands k={k}: warm {row['warm_mean']:.2f} s "
                  f"(cold {row['cold_seconds']:.2f} s, range {row['max_int_range']})",
                  flush=True)
    fh.close()


if __name__ == "__main__":
    main()
