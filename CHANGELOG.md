# Changelog

All notable changes to pyLAMAP are listed here. Versions follow [Semantic Versioning](https://semver.org).

## 1.0.0

First public release, accompanying the Patterns article.

### Model

- `par_lamap_jax`: LAMAP in JAX (float32) on the CPU, CUDA or Metal, with the ECDF lookup by
  integer index and the noisy-OR union in O(k).
- `par_lamap_numba`: the reference backend (float64), installed with `pylamap[numba]`.
- Both reproduce the R implementation's surfaces: floor-based integration (R's default) or the
  Hyman monotone spline, stable tie-breaking of equidistant sites, nearest `k` sites or all.
- `score="neg_log_complement"` (JAX) returns -log(1 - P), which orders cells as the probability
  does without saturating at 1 in float32. Cells without support are exactly 0 in every backend.
- Weighting by distance: exponential, or uniform within a relative or an absolute distance.
- `mask_nodata` excludes nodata cells, which become NaN in the output.

### Inputs

- Feature names from the raster's band descriptions, for any number of bands.
- `feature_scales` (a factor per band, or `"auto"`) scales the site samples and the raster cells
  alike, and records the factors in the output's tags. `check_step_resolution` warns when a band's
  spread is too small for the integer grid. Site samples that disagree with the raster cells are
  reported.

### Validation

- `pylamap.cv`: site clusters as the unit of hold-out, random and spatial folds, a buffer in metres
  per test fold, and presence-only scoring (`score_pu`).
- `pylamap.metrics.compute_metrics`: AUC, average precision and lift.

### Command line

- `pylamap`: one surface or k-fold surfaces from a raster and a label raster. `--backend auto`
  uses JAX (GPU if visible) and Numba only when JAX is absent. `--feature_scales` and `--score`
  expose the options above.

### Reproduction

- Notebooks 00 to 04: a synthetic quickstart, Cyprus, the settings, cross-validation, and the
  paper's tables, figures and quoted numbers from the frozen results.
- `benchmark/`: the scripts and SLURM jobs behind the paper, the patched R reference, and the
  build of the Cyprus inputs from public sources.
