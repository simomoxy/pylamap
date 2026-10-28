#!/usr/bin/env python3
"""
Isolated validation: Python Hyman (1983) spline vs R splinefun(method="hyman").

No real Cyprus data required — synthetic CDF data only.

Two levels of comparison:
  Level 1 — pure spline point evaluation: Python Hyman(x) vs R Hyman(x) at
             continuous query points within support.
  Level 2 — interval mass with boundary handling: the full jdensity logic
             (partial=TRUE equivalent) used in LAMAP. Tests that Python and R
             produce the same CDF(obs+step) - CDF(obs-step) including cases
             where obs±step extends outside support.

R boundary logic (partial=TRUE, nosupport=0):
  obs interval a = [obs-step, obs+step], support b = [min_val, max_val]
  Case 1 [()]  a wraps b entirely:  lo=0.0,      hi=1.0
  Case 2 [(])  a starts below b:    lo=0.0,      hi=spline(obs_max)
  Case 3 []()  a entirely below b:  lo=0.0,      hi=0.0
  Case 4 ([])  a inside b:          lo=spline(lo), hi=spline(hi)
  Case 5 ([)]  a ends above b:      lo=spline(obs_min), hi=1.0
  Case 6 ()[]  a entirely above b:  lo=0.0,      hi=0.0

Test cases:
  smooth  — near-Gaussian, smooth CDF
  bimodal — two peaks, high curvature regions
  sparse  — many flat segments (densdf_new style: ~70% zero-density bins)
  skewed  — exponential tail (like slope or distance-to-water)

Expected accuracy:
  All CDFs (including sparse): |Δ| < 1e-7 (machine precision level).

  Python (utils_common.hyman_coefficients) ports R's fmm_spline() and
  hyman_filter(). The synthetic supports span ~200 knots, where the FMM end
  conditions barely reach the interior; tests/test_hyman_r_reference.py covers
  short supports (3-13 knots).

  Default tolerance (--tolerance) is 1e-7.

Usage:
    python benchmark/scripts/validate_interpolation_r_python.py [--tolerance 1e-7]

Requirements:
    R installed and on PATH
"""

import argparse
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.parent  # benchmark/scripts/ -> benchmark/ -> project root
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))


# The package's numpy implementation is tested directly; it needs neither
# numba nor JAX.
from pylamap.utils_common import hyman_coefficients as _hyman_coefficients_np  # noqa: E402


# =============================================================================
# Synthetic CDF test cases
# =============================================================================

def make_smooth_cdf():
    """Near-Gaussian, smooth CDF."""
    values = np.arange(100, 301, dtype=np.int32)
    center = 200
    pdf = np.exp(-0.5 * ((values - center) / 30.0) ** 2)
    pdf /= pdf.sum()
    cdf = np.cumsum(pdf)
    cdf[-1] = 1.0
    return values, cdf.astype(np.float64)


def make_bimodal_cdf():
    """Two peaks — high curvature in two regions."""
    values = np.arange(100, 301, dtype=np.int32)
    pdf = (np.exp(-0.5 * ((values - 140) / 15.0) ** 2) +
           np.exp(-0.5 * ((values - 260) / 20.0) ** 2))
    pdf /= pdf.sum()
    cdf = np.cumsum(pdf)
    cdf[-1] = 1.0
    return values, cdf.astype(np.float64)


def make_sparse_cdf():
    """densdf_new style: ~70% of bins have zero density."""
    rng = np.random.default_rng(42)
    values = np.arange(50, 251, dtype=np.int32)
    pdf = np.zeros(len(values), dtype=np.float64)
    observed_idx = rng.choice(len(values), size=60, replace=False)
    pdf[observed_idx] = rng.exponential(1.0, size=60)
    pdf /= pdf.sum()
    cdf = np.cumsum(pdf)
    cdf[-1] = 1.0
    return values, cdf.astype(np.float64)


def make_skewed_cdf():
    """Exponential tail (like slope or distance-to-water)."""
    values = np.arange(0, 301, dtype=np.int32)
    pdf = np.exp(-values / 40.0)
    pdf /= pdf.sum()
    cdf = np.cumsum(pdf)
    cdf[-1] = 1.0
    return values, cdf.astype(np.float64)


TEST_CASES = {
    "smooth":  make_smooth_cdf,
    "bimodal": make_bimodal_cdf,
    "sparse":  make_sparse_cdf,
    "skewed":  make_skewed_cdf,
}


# =============================================================================
# Query points — one per boundary case + several interior cases
# =============================================================================

def make_queries(values):
    """
    Return list of (obs, step, label) pairs covering all R overlap cases.
    steps are float (std-based), as used in actual experiments.
    """
    lo, hi = float(values[0]), float(values[-1])
    mid = (lo + hi) / 2.0
    span = hi - lo

    return [
        # Case 4 ([]) — obs interval fully inside support
        (mid,              span * 0.05,  "case4_interior_small_step"),
        (mid,              span * 0.15,  "case4_interior_med_step"),
        (lo + span * 0.25, span * 0.08,  "case4_lower_quarter"),
        (lo + span * 0.75, span * 0.08,  "case4_upper_quarter"),
        # Non-integer obs (float std steps — main use case)
        (mid + 0.3,        span * 0.07,  "case4_noninteger_obs"),
        (mid - 0.7,        span * 0.12,  "case4_noninteger_obs2"),

        # Case 5 ([)] — obs_max extends above support
        (hi - 3.0,         8.5,          "case5_near_upper"),
        (hi - 1.0,         5.0,          "case5_just_above"),

        # Case 2 [(]) — obs_min extends below support
        (lo + 3.0,         8.5,          "case2_near_lower"),
        (lo + 1.0,         5.0,          "case2_just_below"),

        # Case 1 [()] — obs interval wraps entire support
        (mid,              span * 0.6,   "case1_wraps_support"),

        # Case 3 []() — entirely below support
        (lo - 20.0,        5.0,          "case3_below_support"),

        # Case 6 ()[] — entirely above support
        (hi + 20.0,        5.0,          "case6_above_support"),
    ]


# =============================================================================
# Python Hyman spline evaluation (Level 1: point, Level 2: interval mass)
# =============================================================================

def hyman_eval_point(cdf_vals, min_val, x):
    """Evaluate Hyman spline at a single continuous point x."""
    n       = len(cdf_vals)
    max_val = min_val + n - 1

    if x <= min_val:
        return float(cdf_vals[0]) if x == min_val else 0.0
    if x >= max_val:
        return 1.0

    coeffs = _hyman_coefficients_np(cdf_vals)
    idx    = int(np.floor(x)) - int(min_val)
    idx    = min(idx, n - 2)
    t      = x - np.floor(x)
    a, b, c, d = coeffs[idx]
    return float(np.clip(a + t * (b + t * (c + t * d)), 0.0, 1.0))


def hyman_interval_mass(cdf_vals, min_val, obs, step):
    """
    Compute CDF(obs+step) - CDF(obs-step) with R-matching boundary handling.

    Boundary rules (partial=TRUE, nosupport=0):
      obs_max > max_val → cdf_hi = 1.0
      obs_min < min_val → cdf_lo = 0.0
      obs_max < min_val → cdf_hi = 0.0  (case 3)
      obs_min > max_val → mass = 0.0    (case 6)
    """
    n       = len(cdf_vals)
    max_val = min_val + n - 1
    x_hi    = obs + step
    x_lo    = obs - step

    # Case 3: entirely below
    if x_hi < min_val:
        return 0.0
    # Case 6: entirely above
    if x_lo > max_val:
        return 0.0

    # Upper CDF
    if x_hi > max_val:
        cdf_hi = 1.0
    else:
        cdf_hi = hyman_eval_point(cdf_vals, min_val, x_hi)

    # Lower CDF — below support → 0.0 (matches R multicdf nosupport=0)
    if x_lo < min_val:
        cdf_lo = 0.0
    else:
        cdf_lo = hyman_eval_point(cdf_vals, min_val, x_lo)

    return max(0.0, cdf_hi - cdf_lo)


# =============================================================================
# Embedded R script
# =============================================================================

R_SCRIPT = textwrap.dedent(r"""
    args <- commandArgs(trailingOnly=TRUE)
    input_csv  <- args[1]
    output_csv <- args[2]

    df <- read.csv(input_csv)

    out <- data.frame(
        case      = character(),
        label     = character(),
        obs       = numeric(),
        step      = numeric(),
        r_point_lo = numeric(),
        r_point_hi = numeric(),
        r_mass     = numeric(),
        stringsAsFactors = FALSE
    )

    for (case_name in unique(df$case)) {
        sub    <- df[df$case == case_name, ]
        values <- sort(unique(sub$value))
        cdfs   <- sub$cdf[match(values, sub$value)]

        min_val <- min(values)
        max_val <- max(values)

        # Hyman monotone cubic spline
        spline_fn <- splinefun(values, cdfs, method = "hyman")

        queries <- unique(sub[, c("label", "obs", "step")])

        for (i in seq_len(nrow(queries))) {
            obs  <- queries$obs[i]
            step <- queries$step[i]
            lab  <- queries$label[i]

            x_hi <- obs + step
            x_lo <- obs - step

            # Level 1: point evaluation (for x_hi and x_lo clamped to support)
            x_hi_clamp <- pmin(pmax(x_hi, min_val), max_val)
            x_lo_clamp <- pmin(pmax(x_lo, min_val), max_val)
            r_pt_hi <- pmin(1.0, pmax(0.0, spline_fn(x_hi_clamp)))
            r_pt_lo <- pmin(1.0, pmax(0.0, spline_fn(x_lo_clamp)))

            # Level 2: interval mass with R partial=TRUE, nosupport=0 logic
            # multicdf returns 0 (nosupport) when out of support
            if (x_hi > max_val) {
                cdf_hi <- 0.0   # out of support — partial will override to 1.0
            } else if (x_hi < min_val) {
                cdf_hi <- 0.0
            } else {
                cdf_hi <- pmin(1.0, pmax(0.0, spline_fn(x_hi)))
            }
            if (x_lo < min_val) {
                cdf_lo <- 0.0
            } else if (x_lo > max_val) {
                cdf_lo <- 0.0
            } else {
                cdf_lo <- pmin(1.0, pmax(0.0, spline_fn(x_lo)))
            }
            jdens <- c(cdf_lo, cdf_hi)

            # findOverlap: a = obs interval, b = support
            a1 <- x_lo; a2 <- x_hi
            b1 <- min_val; b2 <- max_val
            if      (a1 < b1 & a2 > b2)                          { jdens[1] <- 0; jdens[2] <- 1 }  # 1 [()]
            else if (a1 < b1 & a2 <= b2 & a2 >= b1)              { jdens[1] <- 0 }                  # 2 [(])
            else if (a2 < b1)                                     { jdens[1] <- 0; jdens[2] <- 0 }  # 3 []()
            else if (a1 >= b1 & a2 <= b2)                        {  }                               # 4 ([])
            else if (a1 >= b1 & a1 < b2 & a2 >= b2)              { jdens[2] <- 1 }                  # 5 ([)]
            else if (a1 >= b2)                                    { jdens[1] <- 0; jdens[2] <- 0 }  # 6 ()[]
            r_mass <- max(0.0, jdens[2] - jdens[1])

            out <- rbind(out, data.frame(
                case       = case_name,
                label      = lab,
                obs        = obs,
                step       = step,
                r_point_lo = r_pt_lo,
                r_point_hi = r_pt_hi,
                r_mass     = r_mass,
                stringsAsFactors = FALSE
            ))
        }
    }

    write.csv(out, output_csv, row.names = FALSE)
    cat("R: wrote", nrow(out), "rows to", output_csv, "\n")
""")


# =============================================================================
# Main
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tolerance", type=float, default=1e-7,
                   help="Maximum allowed absolute difference (default: 1e-7). "
                        "Python Hyman matches R splinefun(method='hyman') to machine "
                        "precision across all CDF types including sparse landscapes.")
    return p.parse_args()


def run():
    args = parse_args()
    tol  = args.tolerance

    # Build records for R input and Python results
    cdf_rows   = []
    py_results = []

    for case_name, make_fn in TEST_CASES.items():
        values, cdf_vals = make_fn()
        min_val = int(values[0])
        queries = make_queries(values)

        for obs, step, label in queries:
            # Python Level 1: point evaluation (clamped, for direct comparison with R)
            max_val = min_val + len(cdf_vals) - 1
            x_hi_c  = float(np.clip(obs + step, min_val, max_val))
            x_lo_c  = float(np.clip(obs - step, min_val, max_val))
            py_pt_hi = hyman_eval_point(cdf_vals, min_val, x_hi_c)
            py_pt_lo = hyman_eval_point(cdf_vals, min_val, x_lo_c)

            # Python Level 2: interval mass
            py_mass = hyman_interval_mass(cdf_vals, min_val, obs, step)

            py_results.append({
                "case":       case_name,
                "label":      label,
                "obs":        obs,
                "step":       step,
                "py_point_lo": py_pt_lo,
                "py_point_hi": py_pt_hi,
                "py_mass":    py_mass,
            })

        # CDF data rows for R (one row per integer value)
        for obs, step, label in queries:
            for v, c in zip(values.tolist(), cdf_vals.tolist()):
                cdf_rows.append({
                    "case": case_name, "value": v, "cdf": c,
                    "label": label, "obs": obs, "step": step,
                })

    df_input = pd.DataFrame(cdf_rows)
    py_df    = pd.DataFrame(py_results)

    # Run R
    with tempfile.TemporaryDirectory() as tmpdir:
        input_csv  = Path(tmpdir) / "spline_input.csv"
        output_csv = Path(tmpdir) / "spline_r_output.csv"
        r_script   = Path(tmpdir) / "validate_spline.R"

        df_input.to_csv(input_csv, index=False)
        r_script.write_text(R_SCRIPT)

        proc = subprocess.run(
            ["Rscript", str(r_script), str(input_csv), str(output_csv)],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            print("R FAILED\nstdout:", proc.stdout, "\nstderr:", proc.stderr)
            sys.exit(1)
        print(proc.stdout.strip())

        r_df = pd.read_csv(output_csv)

    merged = pd.merge(py_df, r_df, on=["case", "label", "obs", "step"])
    merged["diff_pt_lo"] = (merged["py_point_lo"] - merged["r_point_lo"]).abs()
    merged["diff_pt_hi"] = (merged["py_point_hi"] - merged["r_point_hi"]).abs()
    merged["diff_mass"]  = (merged["py_mass"]      - merged["r_mass"]     ).abs()

    # ---- Level 1 report: point evaluation ----
    print(f"\n{'='*90}")
    print("Level 1 — Point CDF evaluation (Python Hyman vs R Hyman, clamped to support)")
    print(f"{'='*90}")
    print(f"  {'Case':<10} {'Label':<35} {'Py lo':>8} {'R lo':>8} {'|Δlo|':>8}"
          f"  {'Py hi':>8} {'R hi':>8} {'|Δhi|':>8}")
    print(f"  {'-'*88}")
    for _, row in merged.iterrows():
        flag = " ***" if max(row["diff_pt_lo"], row["diff_pt_hi"]) > tol else ""
        print(f"  {row['case']:<10} {row['label']:<35}"
              f" {row['py_point_lo']:8.5f} {row['r_point_lo']:8.5f} {row['diff_pt_lo']:8.1e}"
              f"  {row['py_point_hi']:8.5f} {row['r_point_hi']:8.5f} {row['diff_pt_hi']:8.1e}{flag}")

    max_pt = max(merged["diff_pt_lo"].max(), merged["diff_pt_hi"].max())
    n_fail_pt = ((merged["diff_pt_lo"] > tol) | (merged["diff_pt_hi"] > tol)).sum()
    print(f"\n  Max |Δ| point: {max_pt:.2e}   Failures: {n_fail_pt}/{len(merged)}")

    # ---- Level 2 report: interval mass ----
    print(f"\n{'='*90}")
    print("Level 2 — Interval mass CDF(obs+step) - CDF(obs-step), with boundary handling")
    print(f"{'='*90}")
    print(f"  {'Case':<10} {'Label':<35} {'Py mass':>10} {'R mass':>10} {'|Δmass|':>10}")
    print(f"  {'-'*75}")
    for _, row in merged.iterrows():
        flag = " ***" if row["diff_mass"] > tol else ""
        print(f"  {row['case']:<10} {row['label']:<35}"
              f" {row['py_mass']:10.6f} {row['r_mass']:10.6f} {row['diff_mass']:10.2e}{flag}")

    max_mass  = merged["diff_mass"].max()
    n_fail_m  = (merged["diff_mass"] > tol).sum()
    print(f"\n  Max |Δ| mass:  {max_mass:.2e}   Failures: {n_fail_m}/{len(merged)}")

    # ---- Summary ----
    print(f"\n{'='*90}")
    n_total = len(merged)
    n_fail  = n_fail_pt + n_fail_m
    if n_fail == 0:
        print(f"PASS  ({n_total} queries × 4 test cases, tolerance={tol:.0e})")
        print("Python Hyman spline is identical to R splinefun(method='hyman') within tolerance.")
    else:
        print(f"FAIL  {n_fail} discrepancies found (tolerance={tol:.0e}) — see rows marked ***")
        sys.exit(1)


if __name__ == "__main__":
    run()
