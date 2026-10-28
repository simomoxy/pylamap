#!/usr/bin/env python
"""Cell-by-cell agreement of two LAMAP surfaces on the same grid.

Compares the cells finite in both rasters (sea is NaN on masked runs) and
reports the differences that matter for a backend comparison: absolute error,
correlation, the cells that are zero in one surface and nonzero in the other
(the nosupport boundary, where float32 vs float64 rounding of the integration
window shows up first), and the ranking agreement that AUC depends on.

    python benchmark/scripts/compare_surfaces.py A.tif B.tif [--json out.json]
"""
import argparse
import json

import numpy as np
import rasterio
from scipy.stats import pearsonr, spearmanr


def read(path):
    with rasterio.open(path) as src:
        a = src.read(1).astype(np.float64)
        if src.nodata is not None:
            a[a == src.nodata] = np.nan
    return a


def compare(a, b):
    if a.shape != b.shape:
        raise ValueError(f"grid mismatch: {a.shape} vs {b.shape}")
    both = np.isfinite(a) & np.isfinite(b)
    x, y = a[both], b[both]
    d = np.abs(x - y)
    zx, zy = x == 0, y == 0
    return {
        "cells_compared": int(both.sum()),
        "finite_only_in_a": int((np.isfinite(a) & ~np.isfinite(b)).sum()),
        "finite_only_in_b": int((np.isfinite(b) & ~np.isfinite(a)).sum()),
        "nonzero_a": int((~zx).sum()),
        "nonzero_b": int((~zy).sum()),
        "zero_in_a_only": int((zx & ~zy).sum()),
        "zero_in_b_only": int((zy & ~zx).sum()),
        "max_abs_diff": float(d.max()),
        "mean_abs_diff": float(d.mean()),
        "p99_abs_diff": float(np.quantile(d, 0.99)),
        "cells_diff_gt_1e-6": int((d > 1e-6).sum()),
        "cells_diff_gt_1e-3": int((d > 1e-3).sum()),
        "max_abs_diff_where_zero_flips": float(d[zx ^ zy].max()) if (zx ^ zy).any() else 0.0,
        "pearson_r": float(pearsonr(x, y)[0]),
        "spearman_rho": float(spearmanr(x, y)[0]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--json", help="also write the statistics here")
    args = p.parse_args()

    stats = {"a": args.a, "b": args.b, **compare(read(args.a), read(args.b))}
    for k, v in stats.items():
        print(f"  {k:32s} {v:.6g}" if isinstance(v, float) else f"  {k:32s} {v}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
