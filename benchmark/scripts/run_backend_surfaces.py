#!/usr/bin/env python3
"""
Numba against JAX on the full study window, beyond R's reach in k.

The equivalence sweep compares the three implementations on a 300 x 300 crop
up to k = 20. This compares the two pyLAMAP backends on the whole Cyprus study
window (2424 x 2025 cells, 3,154,276 on land, 105 Bronze Age sites), at
k = 4, 12, 22, 30 and all sites, unweighted, with the paper's settings. Each
surface is written as a float32 raster and the pair is compared by
compare_surfaces.compare on the cells finite in both.

Differences of order 1e-7 are float32 rounding (JAX computes in float32,
Numba in float64). A larger difference at a single cell is a near-tie in the
nearest-site ranking: where the k-th and (k+1)-th sites lie closer together
than float32 resolves at that distance, the backends may keep different sites.

Output, under --output:
    numba_k{k}.tif, jax_k{k}.tif      the surfaces
    backend_surfaces.csv              one row of compare() statistics per k,
                                      with the JAX device and the versions

Usage:
    python benchmark/scripts/run_backend_surfaces.py \\
        --data-dir data/cyprus --output results/benchmark/backend_surfaces
"""

import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_surfaces import compare, read  # noqa: E402

K_VALUES = [4, 12, 22, 30, 0]          # 0 = all sites
STACK = "multiband/nasadem_bottom_left/bronze_age_multiband_5band.tif"
DISCS = "labels/nasadem_bottom_left/bronze_age_labels_radius=295_with_ids.tif"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data-dir", type=Path, default=Path("data/cyprus"))
    p.add_argument("--output", type=Path, default=Path("results/benchmark/backend_surfaces"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)

    import jax
    import pylamap
    from pylamap import LAMAPDataLoader, par_lamap_jax, par_lamap_numba
    from pylamap.utils_common import drop_nodata_samples, feature_columns

    stack = a.data_dir / STACK
    loader = LAMAPDataLoader(features=None, feature_path=str(stack),
                             label_path=str(a.data_dir / DISCS), dataset="DEM",
                             normalization=None)
    sites = loader.load_data("full")
    sites, _ = drop_nodata_samples(sites, feature_columns(sites))
    print(f"{sites['id'].nunique()} sites, {len(sites):,} samples")

    settings = dict(df=sites, raster_path=str(stack), weightfun=None, nosupport=0.0,
                    steps_method="std", normalization=None, save_surface=True)
    rows = []
    for k in K_VALUES:
        label = "all" if k == 0 else str(k)
        paths = {b: a.output / f"{b}_k{label}.tif" for b in ("numba", "jax")}
        par_lamap_numba(output_path=str(paths["numba"]), maxsites=k or None,
                        num_workers=a.workers, **settings)
        par_lamap_jax(output_path=str(paths["jax"]), maxsites=k or None, **settings)
        stats = compare(read(paths["numba"]), read(paths["jax"]))
        rows.append(dict(k=label, **stats))
        print(f"k = {label}: max |diff| {stats['max_abs_diff']:.2e}, "
              f"{stats['cells_diff_gt_1e-6']} cells above 1e-6, zero in one only: "
              f"{stats['zero_in_a_only']} / {stats['zero_in_b_only']}", flush=True)

    out = pd.DataFrame(rows).assign(
        jax_device=jax.devices()[0].device_kind, platform=platform.platform(),
        pylamap=pylamap.__version__, jax=jax.__version__)
    out.to_csv(a.output / "backend_surfaces.csv", index=False)
    print(f"wrote {a.output / 'backend_surfaces.csv'}")


if __name__ == "__main__":
    main()
