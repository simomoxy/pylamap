# pyLAMAP: frozen results

The result files every table, figure and quoted number of the paper is computed from. Tables
and figures are named by their files in `PATTERNS/pyLAMAP_Patterns/tables/` and `figures/`. They are
built from the working `results/` directory by `benchmark/scripts/freeze_results.py`, which also
writes `MANIFEST.sha256`. Check the files with

    cd PATTERNS/frozen_results && shasum -a 256 -c MANIFEST.sha256

and rebuild the paper's tables and figures, and check every quoted number, with

    benchmark/scripts/build_paper_assets.sh

or interactively in `notebooks/04_paper.py`. Both look for the files here, or where the
environment variable `PYLAMAP_FROZEN` points.

## Contents

| Folder | What it holds | Written by | Used for |
|---|---|---|---|
| `cross_validation/` | one row per surface and test fold: `uniform/` (random folds) and `spatial/`, per landscape and input; fold assignments | `run_cv.py` | tables `cv_main`, `cv_grid`, `cv_grid_exp`; `fig_cv_buffer`, `fig_cv_buffer_landsat`, `fig_cv_folds` |
| `landsat_bands/` | the same for all seven Landsat bands, red/NIR/SWIR1 and three principal components (seed 0, k = 15) | `run_cv.py` | table `bands` |
| `reference_models/` | LAMAP, MaxEnt and logistic regression on the cross-validation folds: AUC and the shares behind Kvamme's gain | `run_baselines.py` | tables `baselines`, `gain` |
| `equivalence/` | the three 32-configuration sweeps against R on a 300 x 300 crop: configurations, summaries and the R, Numba and JAX surfaces | `run_lhs_equivalence.py` | `fig_equivalence`, Results (Equivalence) |
| `backend_surfaces/` | Numba against JAX on the whole study window at k = 4, 12, 22, 30 and all sites: surfaces and statistics | `run_backend_surfaces.py` | Results (Equivalence) |
| `runtime/k_sweep/` | runtime against k for R (100 x 100 tile), Numba and JAX, and the extrapolated R runtimes | `run_ksweep.py`, `estimate_r_k.py` | `fig_ksweep`, Results (Performance) |
| `runtime/r_tile_first_run/` | the first R run at k = 22, for the run-to-run spread | `run_ksweep.py` | Results (Performance) |
| `runtime/r_window/` | R on the study window at k = 15 with 16 workers: the five runs (`runs.csv`, `run_*.json`) | `run_benchmark.R` | Results (Performance), Introduction |
| `runtime/numba_window/` | Numba on the study window at k = 15 against threads | `run_benchmark_numba.py` | Results (Performance) |
| `runtime/bands/` | JAX and Numba runtime against the band set | `time_bands.py` | table `backends`, Supplement |
| `runtime/island/` | the whole island at k = 15 on a laptop CPU | `run_benchmark_jax.py` | `fig_island` caption |
| `memory/` | peak memory per surface call against land cells, bands and k | `profile_memory.py` | `fig_memory`, `fig_ksweep`, Supplement |
| `surfaces/` | the LAMAP surface of the whole island, k = 15, all 576 Bronze Age sites | `par_lamap_jax` | `fig_island` |
| `inputs_metadata/` | grid, resolution, land cells, band names and tags of every cross-validation input raster, and the scene metadata of the Landsat composites (no pixel values) | `freeze_results.py` | Methods |
| `environment/` | package versions of the reference-model runs | | Methods |

Inner folder and file names are those the runs wrote. They follow the columns of the result
tables: protocol (`uniform`, `spatial`), dataset, period and input (`dem` for the five terrain
bands, `landsat_rns` for red, NIR and SWIR1).

## Sagalassos

The Sagalassos site locations are protected and available from Ralf Vandam on reasonable request.
This deposit holds no Sagalassos result: no cross-validation, reference-model, band or memory
result, no fold assignment, site table, raster or surface. The paper's Sagalassos numbers are
therefore not reproducible from it, and the tables, figures and number checks show them as
withheld.

Holm's adjustment in the paper runs over the tests of both landscapes. The Cyprus adjusted
p-values are therefore carried as computed from the complete results
(`cross_validation/table_main_tests*.csv`, `reference_models/summary_tests.csv`), and the
scripts check that the Cyprus raw p-values recomputed from this deposit agree with them.

## Cyprus

The Cyprus inputs are rebuilt from the public sources by `benchmark/scripts/build_cyprus_inputs.py`
(see the repository README), bit for bit equal to those the results were computed from.
