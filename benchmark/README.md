# LAMAP Benchmark & Validation Scripts

This directory contains clean, self-contained scripts for benchmarking and validating the LAMAP implementation.

## Structure

```
benchmark/
├── R/
│   ├── run_benchmark.R              # R benchmark harness
│   ├── jecdf.R                      # LAMAP functions, the reference
│   ├── lamap.R                      #   implementation the equivalence
│   ├── parlamap.R                   #   claim is made against
│   ├── utils.R
│   ├── weight.R
│   └── unionIndependent.R
├── scripts/
│   │   # Cyprus inputs
│   ├── build_cyprus_inputs.py       # every Cyprus input from the public sources
│   ├── build_feature_stack.py       # stack per-band tifs, with scale factors
│   │   # equivalence
│   ├── make_mock_dataset.py         # one shared fixture; all backends read it
│   ├── validate_mock_equivalence.py # R vs Python on that fixture (no Cyprus)
│   ├── validate_interpolation_r_python.py  # Hyman spline vs R's splinefun
│   ├── run_lhs_equivalence.py       # 32-configuration sweep across backends
│   ├── run_backend_surfaces.py      # Numba vs JAX on the study window, k beyond R
│   ├── compare_surfaces.py          # cell-by-cell agreement of two surfaces
│   │   # performance
│   ├── run_benchmark_jax.py         # JAX harness
│   ├── run_benchmark_numba.py       # Numba harness
│   ├── run_ksweep.py                # runtime vs k, all three backends
│   ├── estimate_r_k.py              # R's cost at k it cannot run
│   ├── time_bands.py                # runtime vs the band set
│   ├── profile_memory.py            # peak memory vs raster size, bands and k
│   ├── run_full_island.sh           # the whole island at full resolution
│   │   # cross-validation and reference models
│   ├── run_cv.py, make_cv.sh        # random and spatial folds, buffer
│   ├── cv_summary.py                # one averaging rule for every CV result
│   ├── stats_cv.py                  # paired Wilcoxon tests
│   ├── baselines.py, run_baselines.py, analyse_baselines.py  # MaxEnt, logistic regression, gain
│   │   # the paper
│   ├── freeze_results.py            # the frozen result set and the Zenodo deposit
│   ├── build_paper_assets.sh        # tables, figures and number checks from it
│   ├── table_*.py, plot_*.py        # one script per table or figure
│   └── check_numbers_*.py           # every number the text quotes
├── slurm/                           # cluster jobs, one per experiment (paths default to the repository root)
├── environment-data.yml             # conda env for the Cyprus inputs
└── cyprus_inputs.values.sha256      # value hashes of the inputs the results used
```

All three harnesses accept `--raster-path` / `--sites-csv`, which bypass data
generation entirely and make them read identical bytes. That pair is what makes
cross-language comparison possible; without it each harness generated its own
data and "mock" could not compare R against Python.

## Quick Start

### Local Testing

```bash
# THE check to run before/after touching a kernel or the data path.
# Generates one fixture, runs JAX + Numba + R on it, compares the surfaces.
# Needs only this repo and an Rscript — no Cyprus data. A few minutes.
python scripts/validate_mock_equivalence.py

# Same, JAX vs Numba only — under a second. Use this in a tight loop.
python scripts/validate_mock_equivalence.py --skip-r

# Build the shared fixture by hand, then drive any backend with it
python scripts/make_mock_dataset.py --height 100 --width 100 --n-sites 20
Rscript R/run_benchmark.R --raster-path <fixture>.tif --sites-csv <fixture>_sites.csv \
  --maxsites 5 --workers 4
```

`--n-sites` (how many sites exist) and `--maxsites` (k, how many nearest ones
each cell uses) are different knobs. Keep `--n-sites` comfortably above
`--maxsites`, or every cell uses every site and the k-nearest selection — the
part most likely to differ between languages — is never exercised.

Note that `--data-type mock` does **not** give comparable data across
languages: each harness has its own generator (numpy `randn` + Gaussian blur on
one side, R `rnorm` + a box blur on the other). It is fine for timing a single
backend, and JAX and Numba do agree with each other, but only the shared
fixture above is valid for R-vs-Python comparison.

### ⚠ Numba's on-disk cache can serve stale code

`par_lamap_caller_numba` and `par_lamap_caller_numba_ie` in
`src/pylamap/parlamap.py` are declared `@nb.njit(parallel=True, cache=True)`.
Numba keys that cache on the **source of the defining file only** — it does not
track functions called from other modules. `order_sites`, the neighbour
selection, lives in `src/pylamap/utils.py`.

Editing `utils.py` therefore does not invalidate the cached parallel kernel: the
next run executes the previously compiled code, with no indication in its
output. Benchmark numbers produced this way reflect the code as of the last
cache write, not the working tree.

After changing anything under `src/pylamap/`, clear it:

```bash
find src -name "*.nbi" -delete -o -name "*.nbc" -delete
```

`validate_mock_equivalence.py` does this automatically (`--no-clear-numba-cache`
to opt out). The other harnesses do not — clear it by hand before regenerating
any number that goes into a paper.

### HPC Execution

Each experiment has one submission script. Every job sets its own
`NUMBA_CACHE_DIR`, so no manual cache clearing is needed on the cluster.

```bash
# Reported runtime table — one row each. Submit the R job first: it is the
# long pole, and every speedup in the table divides by it.
sbatch slurm/run_timing_r.sh          # masked R baseline
sbatch slurm/run_timing_numba.sh
sbatch slurm/run_timing_jax.sh        # GPU

# Equivalence sweep: 32 configurations, 4 phases (R -> Numba -> JAX -> summary)
bash slurm/run_lhs_equivalence.sh
INCLUDE_IE=1 bash slurm/run_lhs_equivalence.sh   # + IE-union backends

# Whole island at full resolution (4847x8101)
sbatch slurm/run_full_island.sh
```

The timing scripts skip work whose output already exists, so a resubmission
after a partial failure only reruns what is missing.

## Script Details

### R Benchmark (`R/run_benchmark.R`)

Self-contained R script that:
- Sources all required LAMAP functions from `R/` directory
- Generates mock data or loads Cyprus data (with smart cropping to ensure sites are present)
- Runs LAMAP using SNOW parallelization
- Saves output TIF and JSON result with timing metrics

**Usage:**
```bash
Rscript R/run_benchmark.R [OPTIONS]

Options:
  --height N            Raster height in pixels (default: 100)
  --width N             Raster width in pixels (default: 100)
  --maxsites N          Maximum number of sites (default: 10)
  --workers N           Number of SNOW workers (default: 4)
  --data-type TYPE      Data type: "mock" or "cyprus" (default: mock)
  --output DIR          Output directory (default: results/benchmark)
  --rows START END      Process rows START to END (default: all)
```

### Python Benchmark (`scripts/run_benchmark_numba.py`)

Self-contained Python script that:
- Uses `LAMAPDataLoader` and `par_lamap_numba` from pylamap
- Generates mock data or loads Cyprus data (with smart cropping to ensure sites are present)
- Runs LAMAP using Numba JIT compilation
- Saves output TIF and JSON result with timing metrics

**Usage:**
```bash
python scripts/run_benchmark_numba.py [OPTIONS]

Options:
  --height N            Raster height in pixels (default: 100)
  --width N             Raster width in pixels (default: 100)
  --maxsites N          Maximum number of sites (default: 10)
  --workers N           Number of Numba workers (default: 4)
  --data-type TYPE      Data type: "mock" or "cyprus" (default: mock)
  --output DIR          Output directory (default: results/benchmark)
  --rows START END      Process rows START to END (default: all)
```

### Equivalence coverage

Three checks, at increasing scope:

| Check | Data | Backends | Cost |
|---|---|---|---|
| `tests/test_backends.py` | synthetic, in-memory | JAX, Numba, numpy reference | seconds |
| `scripts/validate_mock_equivalence.py` | shared fixture on disk | JAX, Numba, R | minutes |
| `slurm/run_lhs_equivalence.sh` | real Cyprus, 32 configurations | JAX, Numba, R | HPC |

`validate_mock_equivalence.py` also runs
`scripts/validate_interpolation_r_python.py`, which compares the Hyman spline
against R's `splinefun(method="hyman")` point by point and enumerates the six
interval-mass boundary cases. That path is exercised end to end by the
configurations with `interpolate=True`, but only this check isolates it:
`tests/test_backends.py` compares the spline against scipy's PCHIP rather than
against R. It uses synthetic CDFs and needs no external data, so it can be run
on its own:

```bash
python scripts/validate_interpolation_r_python.py [--tolerance 1e-7]
```

### Mock Equivalence (`scripts/validate_mock_equivalence.py`)

Runs JAX, Numba and R on one shared generated fixture and compares the
surfaces. Requires no external data, so it works from a bare checkout.

**Usage:**
```bash
python scripts/validate_mock_equivalence.py [OPTIONS]

Options:
  --height N            Raster height in pixels (default: 100)
  --width N             Raster width in pixels (default: 100)
  --n-sites N           Sites to GENERATE (default: 20); must exceed --maxsites
  --maxsites N          Neighbourhood size k (default: 5); R costs O(2^k)/cell
  --workers N           Workers for R and Numba (default: 4)
  --skip-r              JAX vs Numba only (seconds instead of minutes)
  --keep                Keep the fixture and per-backend outputs
  --output DIR          Output directory (default: results/mock_equivalence)
```

Gates on Pearson r ≥ 0.998 and MAE ≤ 1e-3, and exits non-zero on failure so it
can be used as a check rather than something whose output must be read.

A healthy run agrees to floating-point exactness:

```
pair              pearson r         MAE       max|d|
jax vs numba     1.00000000   1.996e-08   1.192e-07
jax vs r         1.00000000   1.996e-08   1.192e-07
numba vs r       1.00000000   0.000e+00   0.000e+00     <- bit-identical
```

JAX's residual is float32 rounding: it carries coordinates as float32 while R
and Numba use float64. The thresholds are looser than these numbers so the
check fails on real breakage rather than platform noise.

## SLURM Wrappers

The SLURM scripts are minimal wrappers that only:
1. Set up resources, modules, and environment
2. Map array task IDs to configurations (36 tasks for R, 37 for Python)
3. Call the respective self-contained script with appropriate parameters
4. Report completion status

**Array Task Structure (36/37 tasks):**

| Tasks | Description |
|-------|-------------|
| 1-18 | Mock data scaling: 100×100, 500×500, 1000×1000 × workers 1,2,4,8,16,64 |
| 19-24 | Fair comparison (mock): varying maxsites with 4 workers |
| 25-28 | Cyprus core scaling: full 2424×2025, workers 4,8,16,64 |
| 29-32/33 | Cyprus site scaling: full raster, 64 workers, maxsites 5,10,15,20 (25 for Python) |
| 33-36/34-37 | Cyprus fair comparison: small subsets with 4 workers |

## Data Files

**Grids.** All four harnesses (`run_benchmark_jax.py`, `run_benchmark_numba.py`,
`run_benchmark.R`, `run_lhs_equivalence.py`) take `--grid`, and their grid
tables must stay in step or their wall-clocks are not comparable:

| `--grid` | Feature raster (relative to `--data-dir`) | Extent | Bands |
|---|---|---|---|
| `bottom_left` | `multiband/nasadem_bottom_left/bronze_age_multiband_5band.tif` | 2424×2025 | 5 |
| `full` | `multiband/nasadem/bronze_age_multiband_5band.tif` | 4847×8101 | 5 |
| `bottom_left_7band` | `multiband/nasadem_bottom_left/bronze_age_multiband.tif` | 2424×2025 | 7 |
| `full_7band` | `multiband/nasadem/bronze_age_multiband.tif` | 4847×8101 | 7 |

**The band count is never hardcoded.** Feature names and their number are read
from the raster's band descriptions (`pylamap.io.read_band_names`), so a raster
with any number of bands loads without a code change; bands with no description
become `band_1..band_n`. R derives the same names from `names(stack(...))`,
including the `band_N` fallback, so all three backends agree on the variable
set and its order.

### The canonical stack

`dem, slope, aspect, curvature, dist_to_drainage_m`, built by
`build_feature_stack.py` from the per-band tifs in
`data/cyprus/features/<tile>/`, with **curvature ×100**.

Two of the seven available bands are excluded:

- **`twi_Dinf`** — `twi = ln(flow_accum / tanβ)` is a deterministic function of
  two bands that would already be in the stack. LAMAP multiplies per-band
  probabilities under conditional independence, so including it re-multiplies
  evidence already counted. (Measured: reconstructing twi from slope and
  flow_accum gives R² = 0.74 even with a crude reconstruction — a floor on the
  true determinism.)
- **`log1p_flow_accum_D8`** — dropped for parsimony, *not* redundancy: it
  measures r = −0.15 against `dist_to_drainage_m`, so it does carry separate
  information. D8 flow accumulation is spiky by construction, and
  `dist_to_drainage_m` is the smoothed, directly interpretable form of the same
  signal.

The remaining set is not independent either (dem–slope r = 0.50; slope, aspect
and curvature are all DEM derivatives). Excluding `twi_Dinf` removes the one
*exact functional* redundancy, not the assumption violation. The O(2^k)→O(k)
reduction is exact under the same assumption R makes, so cross-backend
equivalence is unaffected by the band choice.

The 7-band grids are kept registered so the covariate choice stays
reproducible. Note they order bands `dem, slope, aspect, curvature, ...` while
the pre-correction 5-band raster used `dem, aspect, slope, curvature, water` —
slope and aspect are transposed, so old and new surfaces are not comparable
band by band.

**Curvature ×100 is a bug fix, not a preference.** See the invariant in the
top-level README: `max(1, round(sd))` is R's own clamp, and curvature's sd of
0.21 over the sites makes it integrate over ±4.7 sd. `build_feature_stack.py --dry-run`
reports `win/sd` per band; anything above ~1.5 needs a factor.

**Labels:**
`data/cyprus/labels/nasadem_bottom_left/bronze_age_labels_radius=295_with_ids.tif`

**Cyprus data specifications:**
- Full raster: 2424 rows × 2025 columns
- Validation crop: 300×300 pixels from top-right corner (cols 1725-2025, rows 0-300)
- Contains ~15-20 Bronze Age sites in the full raster
- Top-right region is site-abundant (ensures validation has meaningful data)
- Nodata is `NaN`. Earlier builds encoded sea as `-32768` while declaring
  `-9999`; `pylamap.utils_common.nodata_mask` treats both sentinels and any
  non-finite value as nodata, so either encoding is handled.
- Masking the `bottom_left` grid leaves 3,154,276 of 4,908,600 cells and
  33,850 of 34,739 site samples across all 108 sites.

**Mock data:** Generated automatically with:
- Smoothed random terrain features (DEM, slope, aspect, curvature, water)
- Random site locations with proportional margins for small rasters
- Integer values [0, 100] matching R's densdf format

## Output Files

**Benchmark outputs:**
- `{CONFIG_NAME}_r.tif` - R probability surface
- `{CONFIG_NAME}_python.tif` - Python probability surface
- `{CONFIG_NAME}_r_result.json` - R runtime and statistics
- `{CONFIG_NAME}_python_result.json` - Python runtime and statistics

Example config name: `100x100_sites10_workers4_mock`

**Validation output:**
- `validation_results.json` - Comparison metrics and verdict
- `bronze_age_multiband_rounded.tif` - Cropped and rounded raster (for reference)
- `bronze_age_knownsites.csv` - Known sites used for validation
- `lamap_python.tif` - Python LAMAP output surface
- `lamap_r.tif` - R LAMAP output surface

## Validation Metrics

The validation script computes:

| Metric | Description |
|--------|-------------|
| Pearson r | Linear correlation coefficient |
| Spearman ρ | Rank correlation coefficient |
| RMSE | Root mean squared error |
| MAE | Mean absolute error |
| Max diff | Maximum absolute difference |
| Non-zero % | Percentage of pixels > 0 |

**Verdict levels:**
- **EXCELLENT** (r ≥ 0.999): Numerical equivalence confirmed
- **VERY GOOD** (r ≥ 0.99): Implementations closely agree
- **GOOD** (r ≥ 0.95): Small differences, investigate
- **PARTIAL** (r ≥ 0.5): Significant differences
- **POOR** (r < 0.5): Implementations disagree

## Background Values

**Important:** R uses `-3.4×10³⁸` (near float32 minimum) as a background/no-data value. The validation scripts automatically filter these values (threshold: -1.0×10³⁵) before computing metrics. Without this filtering, comparisons show spurious poor correlation.

## Key Features & Safeguards

### Site-Aware Cropping
Both benchmark and validation scripts use intelligent cropping strategies to ensure sites are present:

**Mock data:** Sites are generated at random locations within safe margins (no empty crops possible)

**Cyprus data:**
- Small crops (< full size) use **top-right corner** where Bronze Age sites are concentrated
- Crop formula: `col_offset = full_width - width, row_offset = 0`
- **Fail-fast checks** stop execution with clear error if no sites found
- Example: 300×300 crop covers cols 1725-2025, rows 0-300 (site-abundant region)

### Rounding for R Compatibility
All Cyprus data processing rounds values to integers before saving:
- Critical for R's `densdf` function compatibility
- Applied in both Python and R benchmarks
- Ensures numerical equivalence between implementations

### Deterministic Random Generation
Mock data uses fixed random seed (42) for reproducibility:
- Same raster values across runs
- Same site locations (for comparison purposes)
- Different smoothing methods between R/Python cause minor numerical differences

## Troubleshooting

### "No sites found in label raster"
**Cause:** Cyprus crop region doesn't contain any labeled sites

**Solutions:**
- Use larger crop size (e.g., 500×500 instead of 100×100)
- Use top-right corner (already default in scripts)
- Use full raster (2424×2025) for maximum sites

### "Numba needs NumPy 1.24 or less"
**Cause:** Local environment has incompatible NumPy/Numba versions

**Solution:** This is a local environment issue only. Scripts work correctly on HPC where modules are properly configured.

### R LAMAP much slower than Python
**Cause:** R's SNOW parallelization has overhead; Python's Numba is JIT-compiled

**Expected behavior:** R is typically 2-10× slower than Python for identical configurations. This is normal and doesn't affect correctness validation.
