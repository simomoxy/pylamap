#!/usr/bin/env python3
"""
Sweep the neighbourhood size k across all three backends.

WHY THIS EXISTS, SEPARATELY FROM THE RUNTIME TABLE
--------------------------------------------------
The runtime table answers the practitioner's question: how long does one full
surface take, end to end. It is a single point per backend, so it is weak
evidence for the *algorithmic* claim -- a reader can fairly object that a large
speedup is just a faster language plus a GPU.

The algorithmic claim is a claim about scaling: R evaluates all 2^k - 1 subsets
via the inclusion-exclusion principle, while the feature-independence
assumption collapses that to the closed form 1 - prod(1 - p_j), which is O(k).
The evidence for that is the SHAPE of T(k), not its height. R should bend
exponentially and pyLAMAP should stay linear, and no amount of hardware
explains a change in exponent.

DID-NOT-FINISH IS A RESULT
--------------------------
Each run gets --timeout seconds. A backend exceeding it is recorded as
status="dnf" with its limit, rather than dropped or retried, so the reported
range of k is bounded by an explicit criterion. Runtimes for unreached k are
extrapolated from the k values that completed.

SIZING: A TILE, NOT A SMALLER PROBLEM
-------------------------------------
Cost per cell grows as 2^k for R, so the full raster is tractable only at small
k. The sweep therefore runs on a crop, treated as a tile of the full island
(--all-sites) rather than a standalone region: every cell selects its k nearest
from all 105 sites, and only the cell count is reduced. A plain crop discards
the sites outside the window (a 300x300 window keeps a handful), reducing k to
the number of sites present and understating the cost for whichever backend is
sensitive to site count.

The tile's surface is bit-identical to the full surface on that window, so
per-cell times extrapolate to the full grid. Absolute times are still not the
runtime table, which reports one whole surface end to end.

PER-CELL TIME IS THE COMPARABLE QUANTITY
----------------------------------------
Every row records the land cells it computed and seconds per land cell. A fast
backend on a small tile measures only its fixed costs (0.05 s for 900 cells,
flat in k), so its slope is read on a larger tile or the full raster, while R
runs on a tile it can finish; per-cell time puts both on one axis.

All three backends receive the same tile, the same sites and the same k,
through the same harnesses the runtime table uses.

Usage:
    python benchmark/scripts/run_ksweep.py --data-type cyprus --data-dir DIR \\
        --height 300 --width 300 --k-values 5 10 15 20 25 --timeout 7200
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]


def parse_args():
    p = argparse.ArgumentParser(description="k-sweep across backends")
    p.add_argument("--k-values", type=int, nargs="+", default=[5, 10, 15, 20, 25])
    p.add_argument("--backends", nargs="+", default=["jax", "numba", "r"],
                   choices=["jax", "numba", "r"])
    p.add_argument("--data-type", default="cyprus", choices=["mock", "cyprus"])
    p.add_argument("--data-dir", default=None)
    p.add_argument("--height", type=int, default=300)
    p.add_argument("--width", type=int, default=300)
    p.add_argument("--n-sites", type=int, default=0, help="0 = all available")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--chunk-cells", type=int, default=0,
                   help="JAX only: evaluate the kernel over chunks of this many "
                        "cells. Device memory grows with k (each cell gathers k "
                        "site tables), so k = all sites needs it; use the same "
                        "value for every k so the per-chunk overhead is common "
                        "to the whole curve.")
    p.add_argument("--timing-scope", default="kernel", choices=["kernel", "fullchain"],
                   help="What to time. 'kernel' (default) is the per-cell "
                        "computation, which is what T(k) is a claim about; "
                        "'fullchain' adds raster load, LUT build and TIF write. "
                        "Those are k-independent, so on a small tile they "
                        "dominate and flatten the curve.")
    p.add_argument("--timeout", type=float, default=7200.0,
                   help="Per-run limit in seconds; exceeding it records a DNF")
    p.add_argument("--output", default="results/benchmark/ksweep")
    p.add_argument("--python", default=sys.executable)
    return p.parse_args()


def build_cmd(backend, k, a, out_dir):
    """Command for one (backend, k) run, through the shared harnesses."""
    common_data = (["--data-type", a.data_type] +
                   (["--data-dir", a.data_dir] if a.data_dir else []))
    size = ["--height", str(a.height), "--width", str(a.width)]
    # Cyprus crops are tiles of the full island; mock data has no island to
    # tile, and its sites are generated inside the raster already.
    tile = ["--all-sites"] if a.data_type == "cyprus" else []

    if backend == "jax":
        return [a.python, "benchmark/scripts/run_benchmark_jax.py", *common_data, *size, *tile,
                "--maxsites", str(k), "--n-sites", str(a.n_sites),
                "--weightfun", "none", "--no-numba",
                # The end-to-end run (par_lamap_jax) chunks by the
                # PYLAMAP_JAX_CHUNK environment variable, not --chunk-cells;
                # it adds a raster load and TIF write per repeat, so it runs
                # only when that scope is the one reported.
                *(["--full-run"] if a.timing_scope == "fullchain" else []),
                *(["--chunk-cells", str(a.chunk_cells)] if a.chunk_cells else []),
                "--repeats", str(a.repeats), "--output", str(out_dir)]
    if backend == "numba":
        return [a.python, "benchmark/scripts/run_benchmark_numba.py", *common_data, *size, *tile,
                "--maxsites", str(k), "--n-sites", str(a.n_sites),
                "--weightfun", "none", "--workers", str(a.workers),
                "--repeats", str(a.repeats), "--force", "--output", str(out_dir)]
    return ["Rscript", "benchmark/R/run_benchmark.R", *common_data, *size, *tile,
            "--maxsites", str(k), "--n-sites", str(a.n_sites),
            "--weightfun", "none", "--workers", str(a.workers),
            "--output-name", f"ksweep_k{k}", "--force", "--output", str(out_dir)]


def parse_runtime(backend, out_dir, k, scope="kernel"):
    """Pull the runtime out of whichever JSON the harness wrote.

    Returns (mean, std, land_cells). JAX writes both scopes: result["jax"]
    is the kernel and result["jax_fullrun"] the whole chain. R writes
    kernel_seconds (parLamap alone) and runtime_seconds (end to end, incl.
    SNOW start-up, ~20 s and k-independent). Numba times the chain only, so
    'kernel' is approximate for it.
    """
    for path in sorted(Path(out_dir).rglob("*result*.json")):
        try:
            r = json.loads(path.read_text())
        except Exception:
            continue
        if int(r.get("maxsites", -1)) != k:
            continue
        cells = r.get("valid_pixels")
        if backend == "jax":
            block = r.get("jax") if scope == "kernel" else r.get("jax_fullrun")
            if block:
                return (block.get("runtime_mean") or block.get("runtime_seconds"),
                        block.get("runtime_std", 0.0),
                        r.get("jax", {}).get("n_cells_computed", cells))
        elif backend == "r":
            t = r.get("kernel_seconds") if scope == "kernel" else None
            t = t if t is not None else r.get("runtime_seconds")
            if t is not None:
                return t, 0.0, cells
        elif "runtime_mean" in r and "jax" not in r:
            return r["runtime_mean"], r.get("runtime_std", 0.0), cells
    return None, None, None


def main():
    a = parse_args()
    os.chdir(PROJECT_DIR)
    out_root = Path(a.output)
    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("k-sweep — evidence for O(2^k) -> O(k)")
    print("=" * 72)
    print(f"  data     {a.data_type} {a.height}x{a.width} tile, n_sites="
          f"{a.n_sites or 'all'}")
    print(f"  k        {a.k_values}")
    print(f"  backends {a.backends}")
    print(f"  timing   {a.timing_scope}")
    print(f"  timeout  {a.timeout:,.0f} s per run (exceeding => DNF)")
    print("=" * 72)

    results = []
    dnf_backends = set()
    for backend in a.backends:
        for k in a.k_values:
            # Once a backend has blown the limit, larger k only costs more:
            # for R the work grows ~2^k, so record the DNF and move on rather
            # than burning the budget re-proving it.
            if backend in dnf_backends:
                print(f"  [{backend:5s} k={k:2d}] skipped — DNF at smaller k")
                results.append(dict(backend=backend, k=k, status="dnf",
                                    limit_seconds=a.timeout, inferred=True))
                continue

            out_dir = out_root / backend
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = build_cmd(backend, k, a, out_dir)
            print(f"  [{backend:5s} k={k:2d}] running...", flush=True)

            t0 = time.perf_counter()
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True,
                                      timeout=a.timeout)
                wall = time.perf_counter() - t0
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                print(f"  [{backend:5s} k={k:2d}] DNF — exceeded "
                      f"{a.timeout:,.0f} s")
                dnf_backends.add(backend)
                results.append(dict(backend=backend, k=k, status="dnf",
                                    limit_seconds=a.timeout, inferred=False))
                continue

            if rc != 0:
                print(f"  [{backend:5s} k={k:2d}] FAILED rc={rc}")
                print("    " + (proc.stderr or proc.stdout or "")[-500:].replace("\n", "\n    "))
                results.append(dict(backend=backend, k=k, status="failed",
                                    returncode=rc))
                continue

            mean, std, cells = parse_runtime(backend, out_dir, k, a.timing_scope)
            if mean is None:
                print(f"  [{backend:5s} k={k:2d}] no runtime in the result JSON")
                results.append(dict(backend=backend, k=k, status="failed",
                                    returncode=rc, wall_seconds=wall))
                continue
            per_cell = mean / cells if cells else None
            print(f"  [{backend:5s} k={k:2d}] {mean:10.3f} s"
                  + (f"  {per_cell * 1e6:10.2f} us/cell over {cells:,} cells"
                     if per_cell else ""))
            results.append(dict(backend=backend, k=k, status="ok",
                                runtime_mean=mean, runtime_std=std,
                                land_cells=cells, seconds_per_cell=per_cell,
                                wall_seconds=wall))

    annotate_estimates(results, a)
    (out_root / "ksweep_results.json").write_text(json.dumps(results, indent=2))
    write_csv(results, out_root / "ksweep_results.csv")
    report(results, a)
    return 0


def annotate_estimates(results, a):
    """Extrapolate runtimes for unreached k from the k values that completed.

    A DNF row carries no measurement and would otherwise be absent from
    downstream tables. Each such row instead receives runtime_estimated and the
    fit parameters it derives from, and retains status="dnf" with
    measured=False so it cannot be read as a timing.
    """
    for backend in a.backends:
        rows = [r for r in results if r["backend"] == backend]
        ok   = [r for r in rows if r["status"] == "ok"]
        pend = [r for r in rows if r["status"] == "dnf"]
        if not pend or len(ok) < 2:
            continue
        ks = np.array([r["k"] for r in ok], dtype=float)
        ts = np.array([r["runtime_mean"] for r in ok], dtype=float)
        slope, intercept = np.polyfit(ks, np.log2(ts), 1)
        for r in pend:
            r["runtime_estimated"] = float(2 ** (slope * r["k"] + intercept))
            r["estimate_basis"]    = {"model": "log2(T) ~ a*k + b",
                                      "a": float(slope), "b": float(intercept),
                                      "fitted_k": [int(x) for x in ks]}
            r["measured"] = False


def write_csv(results, path):
    """Flat table: one row per (backend, k), measured and estimated alike."""
    cols = ["backend", "k", "status", "measured", "runtime_mean", "runtime_std",
            "land_cells", "seconds_per_cell", "runtime_estimated", "limit_seconds"]
    lines = [",".join(cols)]
    for r in results:
        measured = r.get("measured", r["status"] == "ok")
        row = {**r, "measured": measured}
        lines.append(",".join(
            "" if row.get(c) is None else
            (f"{row[c]:.6g}" if isinstance(row.get(c), float) else str(row.get(c, "")))
            for c in cols))
    path.write_text("\n".join(lines) + "\n")


def report(results, a):
    print("\n" + "=" * 72)
    print("T(k) by backend")
    print("=" * 72)
    for backend in a.backends:
        rows = [r for r in results if r["backend"] == backend]
        ok = [r for r in rows if r["status"] == "ok"]
        line = "  ".join(
            f"k={r['k']}:{r['runtime_mean']:.3g}s" for r in ok)
        dnf = [r["k"] for r in rows if r["status"] == "dnf"]
        print(f"  {backend:6s} {line}")
        if dnf:
            print(f"  {'':6s} DNF at k={dnf} (limit {a.timeout:,.0f} s)")

        # Ratio between successive k tells the shape apart: doubling k should
        # multiply an O(2^k) cost by ~2^(dk) and an O(k) cost by ~dk/k.
        if len(ok) >= 2:
            growth = []
            for prev, cur in zip(ok, ok[1:]):
                dk = cur["k"] - prev["k"]
                ratio = cur["runtime_mean"] / max(prev["runtime_mean"], 1e-12)
                growth.append(f"{prev['k']}->{cur['k']}: {ratio:5.2f}x "
                              f"(2^dk={2**dk:g})")
            print(f"  {'':6s} " + " | ".join(growth))

        # What a DNF would have cost, from the k that did finish (annotate_estimates).
        for r in rows:
            if "runtime_estimated" in r:
                pred = r["runtime_estimated"]
                a_ = r["estimate_basis"]["a"]
                print(f"  {'':6s} k={r['k']} NOT RUN, estimated {pred:,.0f} s "
                      f"= {pred/3600:,.1f} h = {pred/86400:,.1f} d "
                      f"(log2 T grows {a_:.2f}/k)")
    print("\n  Absolute times are for the swept tile and are NOT the runtime")
    print("  table; the shape of T(k) is the result. Rows marked NOT RUN are")
    print("  extrapolations and are written to the CSV as runtime_estimated,")
    print("  never as runtime_mean.")


if __name__ == "__main__":
    sys.exit(main())
