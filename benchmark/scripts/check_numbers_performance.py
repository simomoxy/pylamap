#!/usr/bin/env python3
"""
Check the equivalence, runtime and memory numbers quoted in the manuscript.

Every number of the Equivalence and Performance subsections of the Results,
and the runtime, memory and equivalence numbers of the Summary, Highlights,
Introduction, Supplemental information and figure captions, is recomputed
from the stored result files and rounded as the text rounds it. One line per
number:

    section | quoted text | paper value | recomputed | OK / MISMATCH / NO SOURCE

SOURCES, under PATTERNS/frozen_results (benchmark/scripts/freeze_results.py)
    equivalence/lhs_equivalence*/   96-configuration sweep: summaries and the
                                    R, Numba, JAX surfaces
    backend_surfaces/               Numba against JAX, full window
    runtime/k_sweep/                k-sweep (R rerun on the 100 x 100 tile,
                                    Numba, JAX end to end and kernel only)
                                    and r_estimates.json
    runtime/r_tile_first_run/       first R run, for the run-to-run spread at
                                    k = 22
    runtime/r_window/               five R runs on the window, k = 15
    runtime/numba_window/           Numba on the window, k = 15
    runtime/bands/                  runtime against the band set
    runtime/island/                 whole island, laptop CPU
    memory/                         peak memory per surface call
    cross_validation/               the cross-validation grid

R writes cells outside the window's land as float32's maximum; such values
are excluded from the equivalence statistics, as compare() excludes NaN.

Usage:
    python benchmark/scripts/check_numbers_performance.py
Exits with 1 if any number does not match.
"""

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_ksweep import load as load_sweep                            # noqa: E402

# The frozen results, or the public deposit (which holds no Sagalassos result).
RESULTS = Path(os.environ.get("PYLAMAP_FROZEN", "PATTERNS/frozen_results"))
SWEEPS = ["lhs_equivalence", "lhs_equivalence_steps", "lhs_equivalence_unweighted"]
ALL_SITES = 105
HOUR = 3600.0
DAY = 86400.0

ROWS = []
MEMORY_AREAS = ("cyprus_bronze_age", "sagalassos_roman_imperial")


def withheld():
    """True for the public deposit, which holds no Sagalassos result."""
    return not (RESULTS / "memory/sagalassos_roman_imperial_numba").exists()


def check(section, quote, paper, recomputed, ok=None, both=False):
    """Record one quoted number. Equal strings match unless ok says otherwise.

    both marks a number pooled over the two landscapes, reported as WITHHELD
    when the results hold only one.
    """
    if both and withheld():
        ROWS.append((section, quote, paper, "-", "WITHHELD"))
        return
    if recomputed is None:
        status = "NO SOURCE"
    else:
        status = "OK" if (paper == recomputed if ok is None else ok) else "MISMATCH"
    ROWS.append((section, quote, paper, "-" if recomputed is None else recomputed, status))


def sci(x, digits=1):
    """2.2e-06 -> '2.2e-6', the text's a x 10^b."""
    m, e = f"{x:.{digits}e}".split("e")
    return f"{m}e{int(e)}"


def thousands(x):
    return f"{round(x, -3):,.0f}"


def read_band(path):
    with rasterio.open(path) as src:
        a = src.read(1).astype(np.float64)
    a[(a < 0) | (a > 1)] = np.nan
    return a


# --------------------------------------------------------------------------
# Equivalence
# --------------------------------------------------------------------------

def equivalence():
    s = "Results, Equivalence"
    root = RESULTS / "equivalence"
    summary = pd.concat(pd.read_csv(root / d / "lhs_equivalence_summary.csv").assign(sweep=d)
                        for d in SWEEPS)
    check(s, "96 configurations", "96", str(len(summary)))
    sites = pd.read_csv(root / SWEEPS[0] / "cfg000_sites.csv")
    check(s, "crop of Cyprus with 27 sites", "27", str(sites["id"].nunique()))
    with rasterio.open(root / SWEEPS[0] / "cfg000_r.tif") as src:
        check(s, "a 300x300 crop", "300x300", f"{src.height}x{src.width}")
    r_min = min(summary["r_vs_numba_pearson_r"].min(), summary["r_vs_jax_pearson_r"].min())
    check(s, "Pearson's r >= 0.999999999998", "0.999999999998",
          f"{np.floor(r_min * 1e12) / 1e12:.12f}")
    check(s, "Numba's largest difference", "3.6e-7",
          sci(summary["r_vs_numba_max_abs"].max()))
    check(s, "Numba identical to R in 25 of the 96", "25",
          str(int((summary["r_vs_numba_max_abs"] == 0).sum())))
    check(s, "JAX's largest difference", "2.2e-6", sci(summary["r_vs_jax_max_abs"].max()))

    mae, zeros = [], 0
    for d in SWEEPS:
        for jax_tif in sorted(glob.glob(str(root / d / "cfg*_jax.tif"))):
            r = read_band(jax_tif.replace("_jax.tif", "_r.tif"))
            j = read_band(jax_tif)
            n = read_band(jax_tif.replace("_jax.tif", "_numba.tif"))
            both = np.isfinite(r) & np.isfinite(j) & np.isfinite(n)
            mae.append(np.abs(j[both] - r[both]).mean())
            zr, zj, zn = r[both] == 0, j[both] == 0, n[both] == 0
            zeros += int((zr != zj).sum() + (zr != zn).sum())
    check(s, "JAX's mean absolute error", "7.7e-9", sci(np.mean(mae)))
    check("Results, Equivalence (sweep)", "all three assign exactly zero to the same cells",
          "0", str(zeros))

    k_cover = {d: summary.loc[summary["sweep"] == d, "maxsites"].value_counts() for d in SWEEPS}
    covered = all(set(c.index) == set(range(5, 21)) and c.min() >= 1 and c.max() <= 3
                  for c in k_cover.values())
    check("Supplement, Equivalence sweeps", "every integer k from 5 to 20, each 1-3 times",
          "5-20, 1-3", "5-20, 1-3" if covered else "not covered", ok=covered)

    s = "Results, Equivalence (k > 20)"
    b = pd.read_csv(RESULTS / "backend_surfaces" / "backend_surfaces.csv")
    check(s, "k = 4, 12, 22, 30 and all sites", "4,12,22,30,all", ",".join(b["k"].astype(str)))
    check(s, "agree to r = 1", "1", f"{b['pearson_r'].min():.6f}".rstrip("0").rstrip("."))
    # One cell at k = 30 is a near-tie in the nearest-site ranking, quoted
    # separately; the bound holds for every other cell and k.
    tie = b[b["cells_diff_gt_1e-6"] > 0]
    check(s, "largest difference 1.8e-7", "1.8e-7",
          sci(b.loc[b["cells_diff_gt_1e-6"] == 0, "max_abs_diff"].max()))
    check(s, "apart from one cell at k = 30", "30 (1)",
          f"{', '.join(tie['k'].astype(str))} ({int(tie['cells_diff_gt_1e-6'].sum())})")
    check(s, "near-tie difference 2.3e-3", "2.3e-3", sci(tie["max_abs_diff"].max()))

    s = "Methods, Implementation"
    check(s, "float32 cannot separate values closer than 6e-8 to one", "6e-8",
          sci(1 - np.nextafter(np.float32(1), np.float32(0)), digits=0))
    with rasterio.open(RESULTS / "backend_surfaces/jax_kall.tif") as src:
        surface = src.read(1)
    land = np.isfinite(surface)
    check(s, "7% of the study window saturates with all sites", "7",
          f"{100 * np.mean(surface[land] == 1):.0f}")
    check(s, "exactly zero in the same cells (Numba, JAX)", "0",
          str(int((b["zero_in_a_only"] + b["zero_in_b_only"]).sum())))


# --------------------------------------------------------------------------
# Performance
# --------------------------------------------------------------------------

def r_window_runs():
    files = sorted(glob.glob(str(RESULTS / "runtime/r_window/run_*.json")))
    return np.array([json.load(open(f))["runtime_seconds"] for f in files]) / HOUR


def performance():
    s = "Results, Performance"
    r, numba, jax, est = load_sweep(RESULTS / "runtime/k_sweep")
    rk = r.set_index("k")["seconds_per_cell"]
    nk = numba.set_index("k")["seconds_per_cell"]
    jk = jax.set_index("k")["runtime_mean"]
    cells = est["land_cells"]

    check(s, "3.15 M land cells", "3.15", f"{cells / 1e6:.2f}")
    check(s, "R on a 100x100 tile (9,766 land cells)", "9,766", f"{int(r['land_cells'].iloc[0]):,}")
    check(s, "R up to k = 22", "22", str(int(r["k"].max())))
    check(s, "R flat at about 54.5 ms per cell", "54.5", f"{est['floor_seconds_per_cell'] * 1e3:.1f}")
    for k, paper in ((18, "65"), (20, "175"), (22, "652")):
        check(s, f"R {paper} ms at k = {k}", paper, f"{rk[k] * 1e3:.0f}")

    lin = numba[numba["k"] < ALL_SITES]
    x, y = lin["k"].to_numpy(float), lin["seconds_per_cell"].to_numpy() * 1e6
    slope, intercept = np.polyfit(x, y, 1)
    r2 = 1 - ((y - (intercept + slope * x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    check(s, "Numba 0.589 + 0.122 k us per cell", "0.589 + 0.122k",
          f"{intercept:.3f} + {slope:.3f}k")
    check(s, "R^2 = 0.996", "0.996", f"{r2:.3f}")

    speed = rk / nk.reindex(rk.index)
    low = speed[speed.index <= 18]
    check(s, "x22,000-52,000 up to k = 18", "22,000-52,000",
          f"{thousands(low.min())}-{thousands(low.max())}")
    check(s, "x58,000 at k = 20", "58,000", thousands(speed[20]))
    check(s, "x192,000 at k = 22", "192,000", thousands(speed[22]))

    mem = pd.read_csv(RESULTS / "memory/cyprus_bronze_age_numba/memory_results.csv")
    full5 = mem[(mem["land_cells"] == mem["land_cells"].max()) & (mem["n_bands"] == 5)]
    check(s, "with all sites, Numba peaks at 1.19 GB", "1.19",
          f"{full5.loc[full5['k'] == 0, 'call_peak_mb'].iloc[0] / 1000:.2f}")
    e = pd.DataFrame(est["estimates"]).set_index("k")
    check(s, "R table 15 GB per worker at k = 28", "15",
          f"{e.loc[28, 'combinations_bytes_per_worker'] / 1e9:.0f}")
    # 16 x 15.03 GB = 240.5 GB: the text multiplies the rounded per-worker size.
    total = e.loc[28, "combinations_bytes_total"] / 1e9
    check(s, "or 240 GB across 16 workers", "240", f"{total:.1f}", ok=abs(total - 240) < 1)

    runs = r_window_runs()
    check(s, "R 81 hours at k = 15 (mean)", "81", f"{runs.mean():.0f}" if len(runs) else None)
    check(s, "71-94 h over five runs", "71-94 (5)",
          f"{runs.min():.0f}-{runs.max():.0f} ({len(runs)})" if len(runs) else None)
    nb15 = json.load(open(RESULTS / "runtime/numba_window/2424x2025_sitesall_k15_workers16_"
                          "cyprus_floor_wfnone_sc1.00_nmnone_pca0_python_result.json"))
    check(s, "6.6 seconds for Numba on 16 threads", "6.6", f"{nb15['runtime_mean']:.1f}")
    check(s, "about x45,000", "45,000", thousands(runs.mean() * HOUR / nb15["runtime_mean"]))

    check(s, "all sites: Numba 36 seconds", "36",
          f"{numba.loc[numba['k'] == ALL_SITES, 'runtime_mean'].iloc[0]:.0f}")
    years = e.loc[ALL_SITES, "surface_years_lower_bound"]
    check(s, "R at least 2.8e24 years", "2.8e24", sci(years))

    tile_hours = est["floor_seconds_per_cell"] * cells / HOUR
    check(s, "tile rate scaled to the window: about 48 h", "48", f"{tile_hours:.0f}")
    factor = runs.mean() / tile_hours
    check(s, "the tile underestimates by about x1.7", "1.7", f"{factor:.1f}")
    weeks22 = rk[22] * cells * factor / (7 * DAY)
    check(s, "extrapolated R runtimes: weeks at k = 22", "weeks", f"{weeks22:.1f} weeks",
          ok=1 <= weeks22 < 52)

    check(s, "JAX 1.7-1.8 s at every k", "1.7-1.8",
          f"{jax['runtime_mean'].min():.1f}-{jax['runtime_mean'].max():.1f}")
    numba_s = numba.set_index("k")["runtime_mean"]
    check(s, "twice as fast as Numba at k = 4", "2", f"{numba_s[4] / jk[4]:.0f}")
    check(s, "21 times as fast with all sites", "21",
          f"{numba_s[ALL_SITES] / jk[ALL_SITES]:.0f}")

    full_k = {}
    for area in MEMORY_AREAS[:1 if withheld() else 2]:
        for b in ("numba", "jax"):
            d = pd.read_csv(RESULTS / f"memory/{area}_{b}/memory_results.csv")
            d = d[d["status"] == "ok"]
            p = d.pivot_table(index=["land_cells", "n_bands"], columns="k", values="call_peak_mb")
            full = p.loc[p.index.get_level_values(0).max()]
            full_k[(area, b)] = full.loc[5]
    diff5 = max(abs(f[0] - f[15]) for f in full_k.values())
    check(s, "k = 15 and all sites within 5 MB (full grid, five bands)", "5",
          f"{diff5:.1f}", ok=diff5 <= 5, both=True)
    jmem = pd.read_csv(RESULTS / "memory/cyprus_bronze_age_jax/memory_results.csv")
    j5 = jmem[(jmem["land_cells"] == jmem["land_cells"].max()) & (jmem["n_bands"] == 5)
              & (jmem["k"] == 15)].iloc[0]
    n5 = full5[full5["k"] == 15].iloc[0]
    check(s, "1.2 GB Numba", "1.2", f"{n5['call_peak_mb'] / 1000:.1f}")
    check(s, "2.2 GB JAX on the host", "2.2", f"{j5['call_peak_mb'] / 1000:.1f}")
    check(s, "both under 3 GB with five bands", "<3",
          f"{max(n5['call_peak_mb'], j5['call_peak_mb']) / 1000:.2f}",
          ok=max(n5["call_peak_mb"], j5["call_peak_mb"]) < 3000)
    check(s, "at most 446 MB on the GPU", "446", f"{jmem['device_peak_mb'].max():.0f}")

    first = pd.read_csv(RESULTS / "runtime/r_tile_first_run/r_k22/ksweep_results.csv")
    drop = 1 - rk[22] / first["seconds_per_cell"].iloc[-1]
    check(s, "rerun at k = 22 came in 24% below", "24", f"{drop * 100:.0f}")

    # Summary, Highlights, Introduction
    s = "Summary/Highlights"
    check(s, "k = 105 on a western Cyprus study window", "105",
          str(int(numba.loc[numba["k"] == ALL_SITES, "k"].iloc[0])))
    check(s, "at least 2.8e24 years", "2.8e24", sci(years))
    check(s, "36 s in Numba", "36", f"{numba_s[ALL_SITES]:.0f}")
    check(s, "1.7 s in JAX on a GPU", "1.7", f"{jk[ALL_SITES]:.1f}")

    s = "Introduction"
    check(s, "81 h per surface in R at k = 15 on 16 cores", "81", f"{runs.mean():.0f}")
    days20 = rk[20] * cells * factor / DAY
    check(s, "over a week at k = 20 (tile rate x1.7)", ">7 d", f"{days20:.1f} d", ok=days20 > 7)
    check(s, "about six weeks at k = 22 (tile rate x1.7)", "6", f"{weeks22:.0f}")
    check(s, "652 ms per land cell", "652", f"{rk[22] * 1e3:.0f}")
    cv = pd.concat(pd.read_csv(f) for f in glob.glob(str(RESULTS / "cross_validation/*/*/cv_results.csv")))
    check(s, "experimental grid of 8,000 surfaces", "8,000", f"{len(cv):,}", both=True)
    check(s, "which took 27 node-hours", "27", f"{cv['seconds'].sum() / HOUR:.0f}", both=True)


# --------------------------------------------------------------------------
# Supplemental information, island and captions
# --------------------------------------------------------------------------

def supplement():
    s = "Supplement, Memory and lookup tables"
    above = []
    for area in MEMORY_AREAS[:1 if withheld() else 2]:
        for b in ("numba", "jax"):
            d = pd.read_csv(RESULTS / f"memory/{area}_{b}/memory_results.csv")
            d = d[d["status"] == "ok"]
            p = d.pivot_table(index=["land_cells", "n_bands"], columns="k", values="call_peak_mb")
            above.append(((p[0] - p[15]).max(), area, b))
    worst = max(above)
    check(s, "all sites never needs more than 6 MB above k = 15", "6",
          f"{worst[0]:.1f} ({worst[1]}, {worst[2]})", ok=worst[0] <= 6, both=True)

    def full(backend, bands, k=15, area="cyprus_bronze_age"):
        d = pd.read_csv(RESULTS / f"memory/{area}_{backend}/memory_results.csv")
        return d[(d["land_cells"] == d["land_cells"].max()) & (d["n_bands"] == bands)
                 & (d["k"] == k)].iloc[0]

    check(s, "Numba 1.19 GB with five terrain bands", "1.19",
          f"{full('numba', 5)['call_peak_mb'] / 1000:.2f}")
    check(s, "to 2.01 GB with twelve bands", "2.01", f"{full('numba', 12)['call_peak_mb'] / 1000:.2f}")
    j = pd.read_csv(RESULTS / "memory/cyprus_bronze_age_jax/memory_results.csv")
    j = j[j["status"] == "ok"]
    runtime_host = (j["call_peak_mb"] - j["baseline_rss_mb"]).min()
    check(s, "JAX holds about 1.5 GB for its runtime on the host (smallest call)", "1.5",
          f"{runtime_host / 1000:.1f}")
    check(s, "reaching 3.0 GB with twelve bands", "3.0", f"{full('jax', 12)['call_peak_mb'] / 1000:.1f}")
    check(s, "at most 446 MB on the GPU", "446", f"{j['device_peak_mb'].max():.0f}")

    _, _, _, est = load_sweep(RESULTS / "runtime/k_sweep")
    kern = pd.read_csv(RESULTS / "runtime/k_sweep/jax/ksweep_results.csv")
    kern = kern[kern["status"] == "ok"]["runtime_mean"]
    check(s, "kernel itself takes 0.04-0.07 s", "0.04-0.07",
          f"{kern.min():.3f}-{kern.max():.3f}",
          ok=0.04 <= kern.min() and kern.max() <= 0.075)
    lut = [json.load(open(f))["jax"]["lut_build_seconds"]
           for f in glob.glob(str(RESULTS / "runtime/k_sweep/jax/jax/*_result.json"))]
    check(s, "building the lookup tables takes about 1.0 s", "1.0", f"{np.mean(lut):.1f}")

    bands = pd.concat(pd.read_csv(RESULTS / f"runtime/bands/{b}/band_timing.csv")
                      for b in ("jax", "numba"))
    warm = bands.set_index(["backend", "n_bands", "k"])["warm_mean"]
    width = bands.drop_duplicates("n_bands").set_index("n_bands")["max_int_range"]
    check(s, "integer range from 583 to 4,413", "583-4,413", f"{width[5]:,}-{width[12]:,}")
    check(s, "time 1.6 -> 11.7 s", "1.6-11.7",
          f"{warm[('jax', 5, 15)]:.1f}-{warm[('jax', 12, 15)]:.1f}")
    check(s, "its time grows x7.3", "7.3", f"{warm[('jax', 12, 15)] / warm[('jax', 5, 15)]:.1f}")
    check(s, "lookup tables 5.8 -> 106 MB", "5.8-106",
          f"{full('jax', 5)['lut_mb']:.1f}-{full('jax', 12)['lut_mb']:.0f}")
    check(s, "lookup tables x18", "18", f"{full('jax', 12)['lut_mb'] / full('jax', 5)['lut_mb']:.0f}")
    check(s, "Numba computes the twelve bands in 8.2 s at k = 15", "8.2",
          f"{warm[('numba', 12, 15)]:.1f}")
    check(s, "faster than JAX", "numba<jax",
          "numba<jax" if warm[("numba", 12, 15)] < warm[("jax", 12, 15)] else "numba>=jax")

    s = "Caption Fig. island / Introduction / Highlights"
    isl = json.load(open(RESULTS / "runtime/island/"
                         "cyprus_full_4847x8101_sites576_k15_jax_none_floor_result.json"))
    check(s, "4847x8101 cells", "4847x8101", f"{isl['height']}x{isl['width']}")
    check(s, "13.0 M land cells", "13.0", f"{isl['jax']['n_cells_computed'] / 1e6:.1f}")
    check(s, "all 576 Bronze Age sites", "576", str(isl["n_sites"]))
    check(s, "computed in 50 s on a laptop CPU", "50 (cpu)",
          f"{isl['jax_fullrun']['runtime_mean']:.0f} ({isl['jax_backend']})")

    s = "Caption Fig. runtime and memory"
    check(s, "3.15 M land cells", "3.15", f"{est['land_cells'] / 1e6:.2f}")
    check(s, "R with all 105 sites >= 2.8e24 years", "2.8e24",
          sci(pd.DataFrame(est["estimates"]).set_index("k").loc[ALL_SITES,
                                                             "surface_years_lower_bound"]))
    check(s, "R's 16 workers", "16", str(est["workers"]))


def main():
    equivalence()
    performance()
    supplement()
    width = [max(len(str(r[i])) for r in ROWS) for i in range(5)]
    for row in ROWS:
        print(" | ".join(str(v).ljust(w) for v, w in zip(row, width)).rstrip())
    counts = pd.Series([r[4] for r in ROWS]).value_counts()
    print("\n" + ", ".join(f"{n} {k}" for k, n in counts.items()))
    sys.exit(1 if "MISMATCH" in counts else 0)


if __name__ == "__main__":
    main()
