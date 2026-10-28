#!/usr/bin/env python3
"""
Estimate R's cost at neighbourhood sizes it cannot run, from the k-sweep.

WHAT IS EXTRAPOLATED
--------------------
R's per-cell time in the sweep is a k-independent floor (distances to every
site, interpreted ECDF lookups, row shipping to SNOW workers) plus the
inclusion-exclusion union. The union multiplies out every subset of the k
probabilities: sum_i i*C(k,i) = k*2^(k-1) products per cell. The estimate is

    t(k) = floor + excess(k_ref) * [k*2^(k-1)] / [k_ref*2^(k_ref-1)]

anchored at the largest measured k (k_ref). It holds R's cost per product at
its k_ref value. In the sweep that cost per product still rises with k (from
k = 20 to 22 the excess grew 5.0x against 4.4x more products), so the estimate
is a lower bound.

MEMORY
------
prepCombinations(k) stores every subset as integer indices before the union
runs: k*2^(k-1) four-byte integers per SNOW worker. That requirement does not
depend on the fit, and alone rules out k = all sites.

Usage:
    python benchmark/scripts/estimate_r_k.py \\
        --sweep results/benchmark/ksweep/ksweep_merged.csv --k 24 26 28 30 105
"""

import argparse
import json
from pathlib import Path

import pandas as pd

SECONDS_PER_YEAR = 365.25 * 86400


def products(k):
    """Subset products in R's inclusion-exclusion union over k probabilities."""
    return k * 2 ** (k - 1)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sweep", default="results/benchmark/ksweep/ksweep_merged.csv")
    p.add_argument("--k", type=int, nargs="+", default=[24, 26, 28, 30, 105])
    p.add_argument("--floor-k-max", type=int, default=18,
                   help="Largest k whose per-cell time is taken as the floor")
    p.add_argument("--exclude-k", type=int, nargs="*", default=[],
                   help="Measured k left out of the floor")
    p.add_argument("--land-cells", type=int, default=3_154_276,
                   help="Cells in the full surface the estimate is scaled to")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--output", default=None,
                   help="JSON path; default next to the sweep CSV")
    return p.parse_args()


def main():
    a = parse_args()
    df = pd.read_csv(a.sweep)
    r = (df[(df.backend == "r") & (df.status == "ok")]
         .set_index("k").seconds_per_cell.sort_index())

    floor_ks = [k for k in r.index if k <= a.floor_k_max and k not in a.exclude_k]
    floor = float(r.loc[floor_ks].median())
    k_ref = int(r.index.max())
    excess_ref = float(r.loc[k_ref]) - floor

    rows = []
    for k in a.k:
        per_cell = floor + excess_ref * products(k) / products(k_ref)
        surface = per_cell * a.land_cells
        rows.append(dict(
            k=k,
            seconds_per_cell_lower_bound=per_cell,
            surface_seconds_lower_bound=surface,
            surface_years_lower_bound=surface / SECONDS_PER_YEAR,
            combinations_bytes_per_worker=4 * products(k),
            combinations_bytes_total=4 * products(k) * a.workers,
        ))

    out = dict(
        sweep=str(a.sweep), floor_seconds_per_cell=floor, floor_k=floor_ks,
        k_ref=k_ref, excess_seconds_per_cell_at_k_ref=excess_ref,
        land_cells=a.land_cells, workers=a.workers,
        model="floor + excess(k_ref) * k*2^(k-1) / (k_ref*2^(k_ref-1)); lower bound",
        estimates=rows,
    )
    path = Path(a.output) if a.output else Path(a.sweep).with_name("r_estimates.json")
    path.write_text(json.dumps(out, indent=2))

    print(f"floor {floor * 1e3:.1f} ms/cell (median of k = {floor_ks}); "
          f"excess at k = {k_ref}: {excess_ref * 1e3:.1f} ms/cell")
    print(f"{'k':>4} {'s/cell':>10} {'full surface':>14} {'years':>10} "
          f"{'subset table/worker':>20}")
    for e in rows:
        print(f"{e['k']:>4} {e['seconds_per_cell_lower_bound']:>10.3g} "
              f"{e['surface_seconds_lower_bound']:>12.3g} s "
              f"{e['surface_years_lower_bound']:>10.3g} "
              f"{e['combinations_bytes_per_worker']:>18.3g} B")
    print(f"written to {path}")


if __name__ == "__main__":
    main()
