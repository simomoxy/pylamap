#!/usr/bin/env python3
#
# R vs Python equivalence on the shared mock fixture
#
# Runs all three backends on one generated dataset and compares the surfaces.
# Requires only this repository and an Rscript on PATH; no external data.
#
# Design notes:
#   * n_sites > maxsites is enforced (see build_fixture). If k equals the number
#     of loaded sites, every cell uses every site and the k-nearest selection --
#     the step most likely to differ between languages -- is never compared.
#   * Per-harness mock generators are not comparable across languages (numpy
#     randn + gaussian_filter in Python, rnorm + an iterated box blur in R).
#     This script uses make_mock_dataset.py to write the fixture once; all
#     three backends read the same file via --raster-path/--sites-csv.
#
# Runtime: R evaluates 2^k subsets per cell on a single machine. 100x100 at
# k=5 with 4 workers takes a few minutes and scales as 2^k. --skip-r restricts
# the comparison to JAX vs Numba and completes in under a second.
#
# Usage:
#   python benchmark/scripts/validate_mock_equivalence.py
#   python benchmark/scripts/validate_mock_equivalence.py --skip-r
#   python benchmark/scripts/validate_mock_equivalence.py --maxsites 8 --workers 8
# ------------------------------------------------------------------------------

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio

PROJECT_DIR = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(Path(__file__).parent))

_SCRIPTS  = PROJECT_DIR / "benchmark" / "scripts"
_R_SCRIPT = PROJECT_DIR / "benchmark" / "R" / "run_benchmark.R"

# Agreement thresholds. Reference values on the default 100x100/k=5 fixture:
#
#   numba vs R     r = 1.00000000   MAE = 0.0       max|d| = 0.0    (bit-identical)
#   jax   vs R     r = 1.00000000   MAE = 2.0e-08   max|d| = 1.2e-07
#   jax   vs numba r = 1.00000000   MAE = 2.0e-08   max|d| = 1.2e-07
#
# JAX's residual is float32 rounding: it carries cell and site coordinates as
# float32 where R and Numba use float64.
#
# Two failure modes have distinguishable signatures, useful for diagnosis:
#   r ~ 0.9985, ~950/10,000 cells, R differing from both Python backends by the
#     same amount   -> coordinate-frame mismatch between the sites CSV (0-based)
#     and R's cell indices (1-based); see run_benchmark.R's --sites-csv branch.
#   r ~ 0.99999, ~6/10,000 cells, only Numba differing
#     -> unstable tie-break among equidistant sites; see order_sites in utils.py.
#
# Thresholds are set below the reference values so the check fails on breakage
# rather than on platform variation.
R_THRESHOLD   = 0.998
MAE_THRESHOLD = 1e-3


def parse_args():
    p = argparse.ArgumentParser(
        description="Compare JAX, Numba and R on one shared mock dataset")
    p.add_argument("--height",   type=int, default=100)
    p.add_argument("--width",    type=int, default=100)
    p.add_argument("--n-sites",  type=int, default=20,
                   help="Sites to GENERATE. Must exceed --maxsites, or the "
                        "k-nearest selection is vacuous and untested.")
    p.add_argument("--maxsites", type=int, default=5,
                   help="Neighbourhood size k. R costs O(2^k) per cell, so "
                        "this is the knob that decides how long the run takes.")
    p.add_argument("--workers",  type=int, default=4)
    p.add_argument("--weightfun", type=str, default="none",
                   choices=["none", "exponential", "uniform"])
    p.add_argument("--interpolate", action="store_true", default=False)
    p.add_argument("--seed",     type=int, default=42)
    p.add_argument("--output",   type=str,
                   default=str(PROJECT_DIR / "benchmark" / "results" / "mock_equivalence"))
    p.add_argument("--skip-r",   action="store_true",
                   help="JAX vs Numba only. Seconds instead of minutes.")
    p.add_argument("--keep",     action="store_true",
                   help="Keep the generated fixture and per-backend outputs")
    p.add_argument("--no-clear-numba-cache", dest="clear_numba_cache",
                   action="store_false", default=True,
                   help="Do not clear Numba's on-disk cache first. The default "
                        "is to clear it; see clear_numba_cache() for why.")
    p.add_argument("--no-spline-check", dest="spline_check",
                   action="store_false", default=True,
                   help="Skip validate_interpolation_r_python.py, which compares "
                        "the Hyman spline against R's splinefun directly.")
    return p.parse_args()


def run_spline_check():
    """Compare the Hyman spline against R's splinefun(method='hyman').

    Surface comparison alone does not isolate the interpolation path: an
    end-to-end run with interpolate=True exercises it, but compensating errors
    can still produce an agreeing surface, and a disagreement does not say
    which of the six interval-mass boundary cases is at fault.
    validate_interpolation_r_python.py tests the spline point by point on
    synthetic CDFs and enumerates those cases. It needs no external data and
    runs in seconds. tests/test_backends.py compares the same spline against
    scipy's PCHIP, not against R, so this is the only R-vs-Python check of it.
    """
    if shutil.which("Rscript") is None:
        print("\n>>> Spline vs R\n  SKIPPED: no Rscript on PATH")
        return None
    print("\n>>> Spline vs R (validate_interpolation_r_python.py)")
    result = subprocess.run(
        [sys.executable, str(_SCRIPTS / "validate_interpolation_r_python.py")],
        capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  FAILED (rc={result.returncode})")
        print(result.stdout[-1500:])
        print(result.stderr[-800:])
        return False
    print("  OK  Hyman spline matches R's splinefun within tolerance")
    return True


def clear_numba_cache():
    """Delete Numba's on-disk cache before running the backends.

    par_lamap_caller_numba is declared @njit(parallel=True, cache=True). Numba
    invalidates that cache on the source of the defining module (parlamap.py)
    only, not on functions it calls from other modules. order_sites, which
    performs the neighbour selection, lives in utils.py, so edits there leave
    the cached parallel kernel in place and the next run executes the previously
    compiled code with no indication in its output.

    Clearing the cache costs a few seconds of recompilation and removes the
    possibility of validating a stale binary.
    """
    removed = 0
    for pattern in ("*.nbi", "*.nbc"):
        for p in (PROJECT_DIR / "src").rglob(pattern):
            p.unlink()
            removed += 1
    print(f"Cleared {removed} Numba cache file(s)")


def build_fixture(a):
    """Write the one dataset every backend reads."""
    from make_mock_dataset import generate, write_raster

    if a.n_sites <= a.maxsites:
        raise ValueError(
            f"--n-sites ({a.n_sites}) must exceed --maxsites ({a.maxsites}): "
            f"with k >= the site count every cell uses every site, so the "
            f"k-nearest selection is never exercised and the comparison cannot "
            f"detect a divergence in it.")

    raster, sites = generate(a.height, a.width, a.n_sites, seed=a.seed)
    raster_path = os.path.join(a.output, "fixture.tif")
    csv_path    = os.path.join(a.output, "fixture_sites.csv")
    write_raster(raster, raster_path)
    sites.to_csv(csv_path, index=False)

    print(f"Fixture: {a.height}x{a.width}, {sites['id'].nunique()} sites, "
          f"{len(sites)} samples, k={a.maxsites}")
    print(f"  {raster_path}")
    print(f"  {csv_path}")
    return raster_path, csv_path


def _read_surface(path):
    with rasterio.open(path) as src:
        surface = src.read(1).astype(np.float64)
    # R writes an enormous negative sentinel for cells it never filled.
    surface[surface < -1e35] = np.nan
    return surface


def run_jax(a, raster_path, csv_path):
    name = "eq_jax"
    cmd = [sys.executable, str(_SCRIPTS / "run_benchmark_jax.py"),
           "--raster-path", raster_path, "--sites-csv", csv_path,
           "--maxsites", str(a.maxsites), "--weightfun", a.weightfun,
           "--no-numba", "--full-run", "--repeats", "1",
           "--output-name", name, "--output", a.output]
    if a.interpolate:
        cmd.append("--interpolate")
    # --full-run is what writes a TIF; the kernel-only path returns an array.
    return _run(cmd, "JAX", os.path.join(a.output, f"{name}_jax_fullrun.tif"))


def run_numba(a, raster_path, csv_path):
    name = "eq_numba"
    cmd = [sys.executable, str(_SCRIPTS / "run_benchmark_numba.py"),
           "--raster-path", raster_path, "--sites-csv", csv_path,
           "--maxsites", str(a.maxsites), "--weightfun", a.weightfun,
           "--workers", str(a.workers), "--repeats", "1", "--force",
           "--output-name", name, "--output", a.output]
    if a.interpolate:
        cmd.append("--interpolate")
    return _run(cmd, "Numba", os.path.join(a.output, f"{name}_python.tif"))


def run_r(a, raster_path, csv_path):
    name = "eq_r"
    cmd = ["Rscript", str(_R_SCRIPT),
           "--raster-path", raster_path, "--sites-csv", csv_path,
           "--maxsites", str(a.maxsites), "--weightfun", a.weightfun,
           "--workers", str(a.workers),
           "--output-name", name, "--output", a.output]
    if a.interpolate:
        cmd.append("--interpolate")
    return _run(cmd, "R", os.path.join(a.output, f"{name}_r.tif"))


def _run(cmd, label, tif_path):
    print(f"\n>>> {label}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  FAILED (rc={result.returncode})")
        print(result.stdout[-1500:])
        print(result.stderr[-1500:])
        return None
    if not os.path.exists(tif_path):
        # Exit code 0 with no output file is a silent failure; say so rather
        # than reporting the backend as skipped.
        print(f"  FAILED: exited 0 but wrote no surface at {tif_path}")
        print(result.stdout[-1500:])
        return None
    surface = _read_surface(tif_path)
    print(f"  OK  min {np.nanmin(surface):.6f}  max {np.nanmax(surface):.6f}  "
          f"finite {int(np.isfinite(surface).sum()):,}")
    return surface


def compare(name_a, a_surf, name_b, b_surf):
    from scipy.stats import pearsonr, spearmanr

    mask = np.isfinite(a_surf) & np.isfinite(b_surf)
    if mask.sum() < 2:
        return dict(pair=f"{name_a} vs {name_b}", error="no overlapping finite cells")
    av, bv = a_surf[mask], b_surf[mask]
    # A constant surface has undefined correlation; report it rather than
    # letting pearsonr emit a nan that reads as a failure.
    if np.ptp(av) == 0 or np.ptp(bv) == 0:
        return dict(pair=f"{name_a} vs {name_b}", error="a surface is constant")
    r, _   = pearsonr(av, bv)
    rho, _ = spearmanr(av, bv)
    diff   = np.abs(av - bv)
    return dict(
        pair=f"{name_a} vs {name_b}",
        pearson_r=float(r), spearman_rho=float(rho),
        mae=float(diff.mean()), rmse=float(np.sqrt((diff ** 2).mean())),
        max_abs_diff=float(diff.max()),
        n_compared=int(mask.sum()),
        n_over_1e6=int((diff > 1e-6).sum()),
        passed=bool(r >= R_THRESHOLD and diff.mean() <= MAE_THRESHOLD),
    )


def main():
    a = parse_args()
    os.makedirs(a.output, exist_ok=True)

    print("=" * 70)
    print("Mock equivalence: JAX vs Numba vs R on one shared dataset")
    print("=" * 70)

    if a.clear_numba_cache:
        clear_numba_cache()

    raster_path, csv_path = build_fixture(a)

    surfaces = {}
    surfaces["jax"]   = run_jax(a, raster_path, csv_path)
    surfaces["numba"] = run_numba(a, raster_path, csv_path)
    if not a.skip_r:
        if shutil.which("Rscript") is None:
            print("\n>>> R\n  SKIPPED: no Rscript on PATH")
        else:
            surfaces["r"] = run_r(a, raster_path, csv_path)

    spline_ok = run_spline_check() if (a.spline_check and not a.skip_r) else None

    available = {k: v for k, v in surfaces.items() if v is not None}
    pairs = [("jax", "numba"), ("jax", "r"), ("numba", "r")]
    comparisons = [compare(x, available[x], y, available[y])
                   for x, y in pairs if x in available and y in available]

    print("\n" + "=" * 70)
    print(f"{'pair':<16} {'pearson r':>12} {'MAE':>11} {'max|d|':>11} {'cells':>9}  verdict")
    print("-" * 70)
    for c in comparisons:
        if "error" in c:
            print(f"{c['pair']:<16} {c['error']}")
            continue
        print(f"{c['pair']:<16} {c['pearson_r']:>12.8f} {c['mae']:>11.3e} "
              f"{c['max_abs_diff']:>11.3e} {c['n_compared']:>9,}  "
              f"{'PASS' if c['passed'] else 'FAIL'}")
    print("=" * 70)

    missing = [k for k, v in surfaces.items() if v is None]
    if missing:
        print(f"Backends that failed to produce a surface: {', '.join(missing)}")

    out = {
        "config": dict(height=a.height, width=a.width, n_sites=a.n_sites,
                       maxsites=a.maxsites, weightfun=a.weightfun,
                       interpolate=a.interpolate, seed=a.seed,
                       workers=a.workers, skip_r=a.skip_r),
        "thresholds": dict(pearson_r=R_THRESHOLD, mae=MAE_THRESHOLD),
        "comparisons": comparisons,
        "spline_vs_r": spline_ok,      # None = not run
        "failed_backends": missing,
        "timestamp": datetime.now().isoformat(),
    }
    json_path = os.path.join(a.output, "mock_equivalence.json")
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved: {json_path}")

    if not a.keep:
        for f in ("fixture.tif", "fixture_sites.csv"):
            p = os.path.join(a.output, f)
            if os.path.exists(p):
                os.remove(p)

    # Non-zero exit when a comparison fails or a backend produced nothing, so
    # this is usable as a gate rather than something whose output must be read.
    ok = (bool(comparisons)
          and all(c.get("passed") for c in comparisons)
          and not missing
          and spline_ok is not False)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
