# pyLAMAP

Python implementation of LAMAP, the Locally-Adaptive Model of Archaeological Potential, a
presence-only model of archaeological site potential built on empirical CDF similarity. A JAX
backend runs on the CPU or a GPU, and a Numba backend serves as the float64 reference. Both
reproduce the surfaces of the R implementation.

## Contents

```
src/pylamap/     the package
tests/           unit, equivalence, scaling and precision tests
examples/        quickstart on a synthetic landscape, no data needed
notebooks/       00 quickstart, 01 Cyprus, 02 settings, 03 validation, 04 the paper's numbers
benchmark/       the scripts and SLURM jobs behind the paper, and the R reference
scripts/         clip and check helpers for the Cyprus inputs
preprocessing/   terrain, hydrology, labels and the Landsat composite for the Cyprus inputs
PATTERNS/frozen_results/   where the paper's result files go (see Reproducing the paper)
```

## Structure

```
src/pylamap/
├── lamap.py            # Core LAMAP algorithm (Numba JIT)
├── lamap_jax.py        # JAX backend: ECDF lookup by integer index, vmap/JIT
├── parlamap.py         # Numba entry points + data helpers
├── jecdf.py            # ECDF computation (jdensity, densdf_new)
├── utils.py            # known_site_pcdfs_numba, prepare_data, ...
├── utils_common.py     # shared by both backends: nodata, steps, feature scaling
├── dataset.py          # LAMAPDataLoader: raster + label loading
├── io.py               # band names, site points
├── cv.py               # site clusters, random and spatial folds, presence-only scoring
├── metrics.py          # evaluation metrics (AUC, average precision, lift)
├── spatial.py          # spatial utilities
├── union_independent.py# union-of-independent-events probability
└── run_parlamap.py     # CLI entry point (`pylamap` console script)

tests/
├── test_backends.py    # Numba, JAX and a numpy reference agree
├── test_hyman_r_reference.py  # Hyman spline against R's splinefun
├── test_scaling.py     # rounding and feature scaling of sites and cells
├── test_saturation.py  # float32 saturation and the ranking score
└── test_cv.py          # clusters, folds, buffer, scoring
```

## Install

```bash
pip install pylamap              # JAX backend (CPU)
pip install 'pylamap[cuda]'      # NVIDIA GPU
pip install 'pylamap[metal]'     # Apple Silicon
pip install 'pylamap[numba]'     # + Numba reference backend
pip install 'pylamap[paper]'     # + the notebooks and the paper's scripts

# from a checkout
pip install -e '.[test]'        && pytest   # JAX only, the Numba tests are skipped
pip install -e '.[test,numba]'  && pytest   # all 36, including equivalence
```

## Quickstart

No data required — generates a synthetic landscape, runs LAMAP, scores the
result:

```bash
python examples/quickstart.py
```

Requires Python >= 3.12. Numba is optional: the JAX backend never imports it,
and `pylamap.par_lamap_numba` resolves lazily with a clear error if absent.

## Entry points

### Numba backend (CPU, multi-threaded)

```python
from pylamap.parlamap import par_lamap_numba

surface, profile = par_lamap_numba(
    df=knownsite_df,        # DataFrame: [id, px, py, features...]
    raster_path="...",      # Multi-band GeoTIFF
    output_path="out.tif",
    maxsites=15,            # k: nearest sites per cell (None = all)
    weightfun=None,         # None | 'exponential' | 'uniform'
    weightparams=np.array([0.5]),   # see "Weighting" below
    interpolate=False,      # False = floor-based (matches R); True = Hyman spline
    nosupport=0.0,
    steps_method='std',     # 'std' | 'adaptive' | 'quantile'
    normalization=None,     # None (integers, matches R) | 'minmax' | 'standard'
    mask_nodata=True,       # Exclude nodata cells; they become NaN in the output
    save_surface=True,
)
```

### JAX backend (GPU or CPU, vmap/JIT)

```python
from pylamap.lamap_jax import par_lamap_jax

surface, profile = par_lamap_jax(
    df=knownsite_df,
    raster_path="...",
    output_path="out.tif",
    maxsites=15,
    weightfun=None,
    weightparams=np.array([0.5]),
    interpolate=False,
    normalization=None,
    mask_nodata=True,
    save_surface=True,
)
```

Both functions share the same DataFrame and raster format. `par_lamap_jax` absorbs
unused Numba-only kwargs (`num_workers`, `pca`, etc.) for drop-in compatibility.

JAX computes in float32, which cannot tell probabilities apart within about 6e-8 of 1. When
many sites support a cell, as with `maxsites=None`, large parts of the surface round to exactly
1 and tie. `score="neg_log_complement"` returns -log(1 - P) instead, which orders cells as the
probability does without saturating. Rank by it (AUC, gain, top-q maps), or use Numba (float64).

### Weighting

`weightparams` selects between two forms, by length:

| `weightfun` | `weightparams` | Meaning |
|---|---|---|
| `'exponential'` | `[rate]` | $w_j \propto \exp(-\text{rate}\cdot d_j)$ |
| `'uniform'` | `[frac]` | $w_j = \mathbf{1}\{d_j \le \text{frac}\cdot\max_l d_l\}$, the max taken over the cell's own $k$ nearest |
| `'uniform'` | `[0.0, dist]` | $w_j = \mathbf{1}\{d_j \le \text{dist}\}$, an absolute distance |

The relative form is dimensionless and transfers across landscapes of different
extent. The absolute form is the one the R implementation provides, and is
therefore what the R-equivalence benchmark uses.

### Nodata handling

`mask_nodata=True` (default) excludes cells carrying a nodata sentinel
(`-32768`, `-9999`, or non-finite) in any band. Such cells otherwise index into
the ECDFs like any other and return a finite probability, so an unmasked
surface assigns archaeological potential to sea. Masked cells are `NaN` in the
output.

Sentinel values also distort the ECDFs if they reach the known-site samples;
use `pylamap.utils_common.drop_nodata_samples` on the site DataFrame first.

### CLI

```bash
python -m pylamap.run_parlamap \
  --raster_path path/to/multiband.tif \
  --label_path path/to/labels.tif \
  --output_dir results/ \
  --sites 15
```

`--backend auto`, the default, uses JAX, on a GPU if one is visible and otherwise on the CPU, and
Numba only when JAX is not installed. `--backend jax` and `--backend numba` choose explicitly (`gpu`
and `cpu` are accepted as their former names). `--score neg_log_complement` writes -log(1 - P) from
JAX (see above), and `--feature_scales` scales bands (see the invariants below). JAX's runtime grows with the width of its lookup
tables (bands x widest integer range) and barely with `k`; Numba's grows with `k`. Numba can be
faster only with small `k` and wide-range bands such as unscaled reflectance; pyLAMAP logs a hint
when that case arises.

## Backends

| Feature | Numba (`lamap.py`) | JAX (`lamap_jax.py`) |
|---------|-------------------|----------------------|
| Parallelism | OMP threads (`OMP_NUM_THREADS`) | vmap + JIT (GPU/CPU) |
| ECDF lookup | `searchsorted` O(log n) | Integer index O(1) |
| Interpolation | `np.interp` | Hyman (1983) monotone cubic spline (matches R's `splinefun(method="hyman")`) |
| Compile cost | Per-run Numba JIT | One-time `jax.jit` warmup |

## Key design invariants

**Integer steps (R compatibility):** `calculate_steps(..., method='std')` returns
`std` of training features. With `normalization=None` the features stay as
rounded integers throughout — this matches R's `sd()` and `densdf` exactly.

**`densdf_new` guarantee:** Training ECDFs cover every integer in `[min, max]`
(zero-density entries filled in). This enables the JAX O(1) index lookup and
ensures cumulative sums are correct at every query point.

**`normalization=None`:** Required for R equivalence. The data loader rounds
features to integers (`np.round`, `dataset.py::_load_features`). R's
`getObservedData` does `round(values)` for the same reason.

**Features come from the raster.** The variable set is read from the feature
raster's band descriptions (`pylamap.io.read_band_names`), so a single-band DEM
and a 40-band stack use the same code path; bands without a description become
`band_1..band_n`. Pass `features=` to `LAMAPDataLoader` only to override the
names, and then one name per band — a length mismatch is an error rather than a
silent truncation. Band *order* is the variable order of the ECDFs, the steps
vector and the LUT axis, so all backends must read the same file.

**One integer unit must be a meaningful increment.** The ECDF is defined on a
contiguous integer grid, and the floor-based path integrates each band over
`observed ± max(1, round(sd))`. That clamp is R's own (`run_benchmark.R`), so
it cannot be relaxed without breaking equivalence — which makes the *units a
band arrives in* part of the model. A band whose sd is below ~0.5 in its
native units gets a step of 1, integrating over several standard deviations,
and returns nearly the same probability at every cell: it contributes a
constant factor instead of discriminating.

Cyprus curvature is the worked example: its sd over the sites is 0.21, so step 1
integrates over ±4.7 sd, and 86% of land cells fall in one of only 12 integer
levels. At ×100 the window is ±1 sd across 633 levels (notebook 02).

pyLAMAP **detects this and tells you, but never rescales silently**:

```python
from pylamap.utils_common import check_step_resolution
check_step_resolution(features.T, feature_names=cols)   # warns, names the factor
```

The warning fires automatically from both backends. To act on it, bake the
factor into the feature stack so every backend reads the same values:

```bash
python benchmark/scripts/build_feature_stack.py \
    --features-dir data/cyprus/features/<tile> \
    --scales curvature=100 --output <stack>.tif      # --dry-run to inspect first
```

The factors are written into the GeoTIFF tags and a sidecar JSON, because a
surface cannot be reproduced without them.

Without rebuilding the stack, `LAMAPDataLoader(feature_scales={'curvature': 100})`
scales the site samples and passing the same factors as `feature_scales=` to
`par_lamap_jax` or `par_lamap_numba` scales the raster cells; `'auto'` in the
loader derives a power of ten per band and logs it, and the CLI's
`--feature_scales` does both. Neither is the default. For comparison with R,
bake the factor into the stack: R computes its steps from the raster it reads.

**`interpolate=False`:** R's `parLamapCaller` hardcodes `interpolate=FALSE`, so
use `False` to match R's production output. `True` uses the Hyman (1983)
monotone cubic spline, which matches R's `splinefun(method="hyman")` exactly
(max |Δ| < 1e-7) — but R's pipeline never calls it that way by default.

**Stable tie-breaking in neighbour selection:** when two sites are exactly
equidistant from a cell, the k-nearest set is ambiguous. All backends resolve
the tie to the lower site index — R via `order()`, JAX via `lax.top_k`, and
Numba via `np.argsort(..., kind='mergesort')`. NumPy's default quicksort is
unstable and must not be substituted here; doing so changes the selected
neighbourhood for a small fraction of cells.

**Numba's compiled cache is not invalidated by edits to `utils.py`.**
`par_lamap_caller_numba` is declared `@njit(parallel=True, cache=True)`, and
Numba keys that cache on the defining module (`parlamap.py`) only. Since
`order_sites` lives in `utils.py`, changes there leave the cached kernel in
place and the next run executes the previously compiled code. After editing
anything under `src/pylamap/`, run
`find src -name "*.nbi" -delete -o -name "*.nbc" -delete`.

## Tests

```bash
# From a checkout; add [numba] to also run the equivalence tests
pip install -e '.[test,numba]'
pytest -v
```

Tests cover:
- Numba output in `[0, 1]` on synthetic data
- JAX's lookup by integer index against a numpy exact-match reference
- the Hyman spline against scipy's PCHIP and against R's `splinefun`
- cells without support are exactly 0, and no NaN in spline coefficients of flat CDFs
- Numba and JAX surfaces agree on identical input
- float32 saturation: the ranking score orders cells as Numba's probability does
- feature scaling: sites and cells scaled alike, the step cache, the agreement warning
- cross-validation: clusters, random and spatial folds, the buffer and the scoring population

## Data

The paper's experiments run on two landscapes. The Cyprus data are open and are rebuilt here from
the public sources, bit for bit equal to the inputs the shipped results were computed from. The
Sagalassos site locations are protected and available from Ralf Vandam on reasonable request, so its
inputs and fold files are not shipped.

### Cyprus

Everything goes into `data/` at the root of this repository, where the benchmark and
cross-validation scripts look by default. The build needs about 1 GB of disk, of which the
downloads are 15 MB, and takes about 10 minutes on a laptop with the Landsat composite, most of it
the island's hydrology.
All commands run from the root of this repository.

1. Download the settlement table (Crawford and Vella 2022, CC BY 4.0) and the six NASADEM tiles
   that cover Cyprus (NASA JPL 2020, public domain, served by OpenTopography). No account is needed.

       mkdir -p data/cyprus_sources && cd data/cyprus_sources
       wget -O settlements.zip "https://zenodo.org/records/7271681/files/K-A-Crawford/Cyprus_Settlements-v1.0.0.zip?download=1"
       unzip -j settlements.zip '*/Cyprus_Settlements.csv' -d .
       for t in n34e032 n34e033 n34e034 n35e032 n35e033 n35e034; do
           wget "https://opentopography.s3.sdsc.edu/raster/NASADEM/NASADEM_be/NASADEM_HGT_$t.tif"
       done
       echo "e41a3044b55b2ef6b95ef4c03191b2e702a46b569f2e97cc82d224c646101009  Cyprus_Settlements.csv" | shasum -a 256 -c -
       cd ../..

   The last command prints `Cyprus_Settlements.csv: OK`.

2. Create the build environment. richdem and the GDAL command line tools come from conda-forge, so
   it is a conda environment, separate from the pip install of pyLAMAP.

       conda env create -f benchmark/environment-data.yml
       conda activate pylamap-data

3. Build the inputs.

       python benchmark/scripts/build_cyprus_inputs.py --downloads data/cyprus_sources --data-root data

   This merges the tiles onto the grid of our clip and checks the result against it, reprojects the
   island to EPSG:32636 (8101 x 4847 cells of 26.46 m), cuts the study window (2025 x 2424 cells),
   computes terrain and hydrology on both, stacks the five bands the paper uses (`dem`, `slope`,
   `aspect`, `curvature` x100, `dist_to_drainage_m`), and places the Bronze Age and Hellenistic
   sites. The script's header lists the three choices an exact rebuild depends on. Two of them
   concern the settlement table: its `Longitude` and `Latitude` columns hold UTM 36N metres, not
   degrees, and the Hellenistic sites are placed on the island grid and then cropped to the window.

   Add `--landsat` to build the Landsat 8/9 composite (June to September 2020 to 2024, 45 scenes,
   from the Microsoft Planetary Computer, no account needed). It reads the scenes over the network
   and takes about 5 minutes. On a Python whose OpenSSL does not use the system store (python.org
   builds on macOS, or behind a TLS-inspecting network), set
   `SSL_CERT_FILE=/etc/ssl/cert.pem CURL_CA_BUNDLE=/etc/ssl/cert.pem` first.

4. Check the result against the inputs of the shipped results.

       python scripts/check_store.py data benchmark/cyprus_inputs.values.sha256 cyprus

   The check compares each raster by its values and grid, so a different GDAL version or compression
   does not matter. It prints `OK` for each of the 12 files, or `MISSING` for the Landsat composite
   when it was not built.

## Reproducing the paper

The paper's tables, figures and quoted numbers are computed from a set of result files, archived on
Zenodo (DOI: TBD) together with this release. Download and unzip it into
`PATTERNS/frozen_results/` (or point `PYLAMAP_FROZEN` at it), then check it and rebuild:

    cd PATTERNS/frozen_results && shasum -a 256 -c MANIFEST.sha256 && cd ../..
    jupyter lab notebooks/04_paper.ipynb

`PATTERNS/frozen_results/README.md` lists which script wrote each folder and which table or figure
reads it. The Sagalassos site locations are protected, so the archive holds no Sagalassos result,
and the notebook reports those numbers as withheld.

Notebooks 01 to 03 recompute Cyprus results from the inputs built under Data and compare them with
the frozen ones: the island surface (01), the settings the paper discusses (02), and the
cross-validation folds (03).

## Contributing

Bug reports, feature requests, and PRs are welcome — see
[CONTRIBUTING.md](CONTRIBUTING.md). This project follows the
[Contributor Covenant](CODE_OF_CONDUCT.md).

## License

GPL-3.0-or-later — see [LICENSE](LICENSE).
