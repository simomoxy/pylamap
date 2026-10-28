#!/usr/bin/env python3
"""
LHS Equivalence Test: R vs Numba vs JAX

Generates N configurations via Latin Hypercube Sampling over the LAMAP
hyperparameter space, runs all applicable backends on *identical*
pre-processed data, and reports pixel-wise equivalence metrics.

Backend compatibility per config:
  - Numba:   always
  - R:       always
  - JAX:     always — PCA features are floor()-quantized to integers so JAX's
             integer LUT infrastructure works.
             All three backends receive the same preprocessed data.

Data flow per config:
  1. Load raw Cyprus 300×300 crop (integer-rounded, 5 bands) once.
  2. Apply PCA in Python → preprocessed raster TIF + sites CSV.
     PCA components are floor()-quantized to integers so JAX's integer LUT
     infrastructure works. R and Numba receive the same quantized data.
  3. Compute steps from preprocessed training features: std × scalar, or
     the quantile/adaptive rule of calculate_steps in the 'steps' design.
     Steps are passed explicitly to all backends via --steps-vec (R) and steps=
     (Python), eliminating R's max(1,round(std)) vs Python's continuous-std
     disagreement.
  4. Each backend writes its surface to a TIF; compare pairwise pixel-wise.

Note: normalization=minmax is excluded — with integer input data it collapses
  all values to 0 or 1, breaking the discrete ECDF. Raw integer features are
  physically meaningful and used as-is (pca=0) or PCA-transformed then floored.

Usage:
  # Run all 32 configs sequentially:
  python benchmark/scripts/run_lhs_equivalence.py [OPTIONS]

  # Run a single config (for SLURM array jobs):
  python benchmark/scripts/run_lhs_equivalence.py --config-id N [OPTIONS]

  # Summarize already-completed per-config JSONs:
  python benchmark/scripts/run_lhs_equivalence.py --summarize-only [OPTIONS]

Options:
  --n-configs N        Number of configurations (default: 32). Rounded up to a
                       multiple of the number of categorical cells (8, 24
                       with --design steps, 4 with --design unweighted), so
                       every cell is run the same number of times.
  --design NAME        base (default; std windows), steps (adds steps_method
                       in {std, quantile, adaptive}) or unweighted (weightfun
                       none only); use a separate --output
  --steps-methods L    Comma list; run/summarise only configs whose
                       steps_method is in L (default: every level of --design)
  --config-id N        Run only this config (0-indexed); for SLURM array tasks
  --summarize-only     Aggregate per-config JSONs into summary (skip running)
  --height N           Raster crop height (default: 300)
  --width N            Raster crop width (default: 300)
  --workers N          Workers for R (SNOW) and Numba (OMP threads) (default: 8)
  --output DIR         Output directory (default: results/lhs_equivalence)
  --seed N             LHS random seed (default: 42)
  --data-dir PATH      Cyprus data directory (auto-detected from HPC path if omitted)
  --skip-r             Skip R backend
  --skip-jax           Skip JAX backend
  --skip-numba         Skip Numba backend (run JAX-only phase in array job)
  --r-script PATH      Path to run_benchmark.R (default: auto-detected)
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.stats import qmc, pearsonr, spearmanr

PROJECT_DIR = Path(__file__).parent.parent.parent
# src layout: pylamap lives under src/, so both entries are needed — src/ for
# `import pylamap` from a checkout without an editable install, and the root
# for the benchmark helpers.
sys.path.insert(0, str(PROJECT_DIR / "src"))
sys.path.insert(0, str(PROJECT_DIR))

# Without --data-dir: $PYLAMAP_DATA_DIR, else the repository's data/cyprus.
_DEFAULT_DATA_DIR = os.environ.get("PYLAMAP_DATA_DIR", str(PROJECT_DIR / "data" / "cyprus"))
_BENCHMARK_DIR = PROJECT_DIR / "benchmark"
_R_SCRIPT = _BENCHMARK_DIR / "R" / "run_benchmark.R"

# Feature raster and label subdirectory per grid, relative to --data-dir. The
# feature names and their count are read from whichever raster is selected
# (see pylamap.io.read_band_names), so switching grids does not require a
# feature list here.
_GRIDS = {
    "bottom_left":       ("multiband/nasadem_bottom_left/bronze_age_multiband_5band.tif",
                          "nasadem_bottom_left"),
    "bottom_left_7band": ("multiband/nasadem_bottom_left/bronze_age_multiband.tif",
                          "nasadem_bottom_left"),
}


def _grid_paths(data_dir: str, grid: str) -> tuple[str, str]:
    """Resolve (feature raster, label raster) for a grid name."""
    raster_rel, label_subdir = _GRIDS[grid]
    return (
        os.path.normpath(f"{data_dir}/{raster_rel}"),
        f"{data_dir}/labels/{label_subdir}/bronze_age_labels_radius=295_with_ids.tif",
    )

# Design: FULL FACTORIAL over the three categorical axes, LHS over the three
# continuous ones. See generate_lhs_configs for why it is not LHS over all six.
#
# Continuous, sampled by LHS (d=3):
#   maxsites       [5, 20]    int  (capped at 20: R O(2^k) times out at k>=24)
#   steps_scalar   [0.1, 1.0] log-uniform
#   weight_param   log-uniform, on a different scale per weight function:
#                    exponential  [0.1, 3.0] decay rate lambda (1/px)
#                    uniform      UNIFORM_THRESHOLD_PX, a distance in px
#
# Categorical, enumerated exhaustively (2 x 2 x 2 = 8 cells; x 3 steps_method
# levels = 24 cells in the 'steps' design, see STEPS_LEVELS; 2 x 1 x 2 = 4 cells
# in the 'unweighted' design, see WEIGHTFUN_LEVELS):
#   interpolate    False, True
#   weightfun      exponential, uniform; none in the 'unweighted' design only
#   pca            0, 3
#          0 = raw features (however many bands the grid has), 3 = reduced to
#          3 components. Dropped from [0, 2, 3, 5]: pca is applied as
#          PREPROCESSING here, before both languages (the R call passes
#          --pca 0, "PCA already applied"), so this axis never tests PCA code
#          equivalence -- it only varies how many variables the algorithm
#          sees. A component count equal to the band count is a rotation into
#          the same problem shape as pca=0, so it cost a cell and bought
#          nothing.
INTERP_LEVELS    = [False, True]
PCA_LEVELS       = [0, 3]   # 0 = raw bands; 3 = dimension-reduced

# Weight function levels per design. 'none' is unweighted LAMAP, R's default
# (weightfun=NULL). The weighted designs reproduce its arithmetic only in
# uniform configs whose threshold exceeds every k-th-neighbour distance (all
# weights exactly 1.0), never through the unweighted branch of any backend.
# A separate design leaves the base and steps config_ids unchanged.
# weight_param is NaN for 'none'.
WEIGHTFUN_LEVELS = {
    'base':       ['exponential', 'uniform'],
    'steps':      ['exponential', 'uniform'],
    'unweighted': ['none'],
}

# Absolute distance threshold for uniform weighting, sampled log-uniform.
# Scale set by the distances in the data, not the raster extent: on the 300x300
# crop (27 sites) the distance to a cell's k-th nearest site reaches 253 px at
# k=5 and 356 px at k=20, so a threshold above 356 px retains all k sites at
# every cell and uniform weighting degenerates to none; 40 px leaves 36% of
# cells with at least one site. [40, 750] covers that band and places 2 of the
# 16 uniform configs in the degenerate regime, which R reproduces identically.
UNIFORM_THRESHOLD_PX = (40.0, 750.0)

# Integration-window rule, a fourth categorical axis in the 'steps' design only.
# The 'base' design derives every window from the site standard deviation times
# steps_scalar, so it never exercises the other two rules in calculate_steps:
#   adaptive   0.1 x the range of the site features
#   quantile   (q95 - q05) / 2 of the site features
# Neither takes steps_scalar, which is recorded as NaN for them. With a single
# level the 'base' design's cells, their order and hence every config_id are
# unchanged, so the published sweep regenerates exactly.
STEPS_LEVELS = {
    'base':       ['std'],
    'steps':      ['std', 'quantile', 'adaptive'],
    'unweighted': ['std'],
}
assert STEPS_LEVELS.keys() == WEIGHTFUN_LEVELS.keys()
DESIGNS = sorted(STEPS_LEVELS)


def n_cells(design: str = 'base') -> int:
    """Number of categorical cells; n_configs is rounded up to a multiple of it.

    Every combination of the categorical axes. Order is fixed so a given
    (n_configs, seed, design) always yields the same config_id -> config
    mapping, which SLURM array indices and the per-config result JSONs both
    depend on.
    """
    return (len(INTERP_LEVELS) * len(WEIGHTFUN_LEVELS[design])
            * len(PCA_LEVELS) * len(STEPS_LEVELS[design]))


N_CELLS = n_cells('base')


# =============================================================================
# Config generation
# =============================================================================

def generate_lhs_configs(n: int, seed: int, design: str = 'base') -> list[dict]:
    """Full factorial over the categorical axes, LHS over the continuous ones.

    A Latin hypercube stratifies each dimension marginally and gives no
    guarantee over joint combinations of the categorical axes. Sampling all six
    dimensions by LHS left at least one of the 8 categorical cells unoccupied
    for 82% of seeds at n=30 (measured over 200 seeds).

    The categorical axes are therefore enumerated rather than sampled: each
    cell occurs exactly n / n_cells(design) times for any seed.

    The three continuous parameters are drawn as a single n-point Latin
    hypercube over the whole design and assigned to cells by a seeded
    permutation. Drawing them independently within each cell would stratify
    only within cells. Restricting the hypercube to 3 dimensions also
    subdivides each continuous range into n bins rather than sharing the
    sample budget across six axes.

    n is rounded up to a multiple of n_cells(design) to keep the factorial
    balanced.
    """
    cells_per_rep = n_cells(design)
    reps = int(np.ceil(n / cells_per_rep))
    n_eff = reps * cells_per_rep
    if n_eff != n:
        print(f"  [design] n_configs {n} -> {n_eff} "
              f"({cells_per_rep} categorical cells x {reps} reps)")

    sampler = qmc.LatinHypercube(d=3, seed=seed)
    sample  = sampler.random(n=n_eff)

    cells = [(i, w, p, s) for i in INTERP_LEVELS
                          for w in WEIGHTFUN_LEVELS[design]
                          for p in PCA_LEVELS
                          for s in STEPS_LEVELS[design]] * reps
    # Randomised assignment of continuous rows to categorical cells, so that
    # the continuous parameters are not confounded with the categorical axes
    # (e.g. all high-k rows falling on one weight function).
    order = np.random.default_rng(seed).permutation(n_eff)

    configs = []
    for i, row in enumerate(sample):
        maxsites     = int(np.round(5 + row[0] * 15))          # [5, 20]
        steps_scalar = float(np.exp(np.log(0.1) + row[1] * np.log(10.0)))  # [0.1, 1.0] log-uniform
        interp, weightfun, pca, steps_method = cells[order[i]]
        if steps_method != 'std':
            steps_scalar = float('nan')

        # One LHS coordinate, mapped onto the scale of this cell's weight
        # function. Both maps are log-uniform, so the hypercube's marginal
        # stratification is preserved.
        if weightfun == 'uniform':
            lo, hi = UNIFORM_THRESHOLD_PX
            weight_param = float(np.exp(np.log(lo) + row[2] * np.log(hi / lo)))
        elif weightfun == 'none':
            weight_param = float('nan')
        else:
            weight_param = float(np.exp(np.log(0.1) + row[2] * np.log(30.0)))  # [0.1, 3.0]

        # PCA components are floor()-quantized to integers so all backends use
        # the same integer LUT infrastructure. Raw features (pca=0) are unchanged.
        needs_quantize = pca > 0

        configs.append(dict(
            config_id      = i,
            maxsites       = maxsites,
            steps_method   = steps_method,
            steps_scalar   = steps_scalar,
            weight_param   = weight_param,
            normalization  = 'none',
            interpolate    = interp,
            weightfun      = weightfun,
            pca            = pca,
            needs_quantize = needs_quantize,
            r_ok           = True,
            jax_ok         = True,
        ))
    return configs


def select_steps_methods(configs: list[dict], design: str,
                         steps_methods: str | list[str] | None) -> list[dict]:
    """Configs whose steps_method is in steps_methods (all when None).

    Filters rather than regenerates: the config_id -> config mapping is that
    of the full design, so subsets run at different times fill in one design.
    """
    if steps_methods is None:
        return configs
    if isinstance(steps_methods, str):
        steps_methods = [m.strip() for m in steps_methods.split(',') if m.strip()]
    unknown = set(steps_methods) - set(STEPS_LEVELS[design])
    if unknown or not steps_methods:
        raise ValueError(f"--steps-methods {steps_methods}: design '{design}' "
                         f"has levels {STEPS_LEVELS[design]}")
    return [c for c in configs if c['steps_method'] in steps_methods]


# =============================================================================
# Mock data generation (replaces Cyprus data for equivalence testing)
# =============================================================================

def load_raw_cyprus(data_dir: str, height: int, width: int, grid: str = "bottom_left"):
    """
    Load and integer-round a 300×300 Cyprus crop with dense site coverage.
    Uses row_offset=1600, col_offset=800 → 27 sites (vs 3 in top-right corner).
    Returns (raster np.float64 (n_bands,h,w), raster_profile, col_offset, row_offset).
    """
    raster_path, _ = _grid_paths(data_dir, grid)
    col_offset = 800
    row_offset = 1600
    window = rasterio.windows.Window(col_offset, row_offset, width, height)

    with rasterio.open(raster_path) as src:
        profile = src.profile.copy()
        profile.update(height=height, width=width, transform=src.window_transform(window))
        data = src.read(window=window).astype(np.float64)

    return np.round(data), profile, col_offset, row_offset


def load_sites(data_dir: str, height: int, width: int, col_offset: int,
               row_offset: int, raw_raster: np.ndarray, raw_profile: dict,
               grid: str = "bottom_left") -> pd.DataFrame:
    """
    Load known sites (integer-rounded features) for the crop.
    Saves a temporary TIF+label so LAMAPDataLoader can extract them.
    """
    from pylamap.dataset import LAMAPDataLoader

    raster_path, label_path = _grid_paths(data_dir, grid)
    window        = rasterio.windows.Window(col_offset, row_offset, width, height)

    tmp_raster = f"/tmp/lhs_raw_{height}x{width}.tif"
    tmp_label  = f"/tmp/lhs_label_{height}x{width}.tif"

    # rasterio's profile does not carry band descriptions, so copy them onto
    # the crop: the loader takes its feature names from them.
    with rasterio.open(raster_path) as src:
        descriptions = src.descriptions
    with rasterio.open(tmp_raster, 'w', **raw_profile) as dst:
        dst.write(raw_raster)
        dst.descriptions = descriptions

    with rasterio.open(label_path) as src:
        lp = src.profile.copy()
        lp.update(height=height, width=width, transform=src.window_transform(window))
        with rasterio.open(tmp_label, 'w', **lp) as dst:
            dst.write(src.read(window=window))

    # features=None: the crop written above carries the source raster's band
    # descriptions, so the feature set follows the grid rather than a literal.
    dataset = LAMAPDataLoader(
        features=None, feature_path=tmp_raster, label_path=tmp_label,
        meta_patches_path=None, period='bronze_age', dataset='DEM',
        kfold=5, use_pca=False, normalization=None,
    )
    df = dataset.load_data('full')
    if len(df) == 0:
        raise ValueError("No sites found in Cyprus crop.")
    return df


# =============================================================================
# Per-config preprocessing
# =============================================================================

def preprocess_config(raw_raster: np.ndarray, raw_profile: dict,
                      raw_df: pd.DataFrame, cfg: dict,
                      output_dir: str) -> tuple[str, str, np.ndarray, list[str]]:
    """
    Apply PCA (if configured), floor-quantize to integers, compute steps,
    and save the preprocessed raster TIF + sites CSV.

    All three backends (Numba, JAX, R) receive the SAME files.

    Returns: (raster_path, csv_path, steps_vec, feat_cols)
    """
    from sklearn.decomposition import PCA as SklearnPCA
    from pylamap.utils_common import feature_columns, nodata_mask

    pca_n        = cfg['pca']
    steps_scalar = cfg['steps_scalar']
    cid          = cfg['config_id']
    quantize     = cfg['needs_quantize']

    raster    = raw_raster.astype(np.float64).copy()
    df        = raw_df.copy()
    feat_cols = feature_columns(df)

    # ── 1. PCA ────────────────────────────────────────────────────────────────
    if pca_n > 0:
        if pca_n > len(feat_cols):
            raise ValueError(
                f"cfg{cid:03d}: pca={pca_n} exceeds the {len(feat_cols)} "
                f"feature band(s) in this grid: {feat_cols}")

        pca      = SklearnPCA(n_components=pca_n, random_state=42)
        feat_mat = df[feat_cols].values

        # Nodata must not reach the decomposition. Rasters that encode it as
        # NaN make sklearn raise; rasters that encode it as a
        # sentinel (-32768) would instead dominate the covariance and rotate
        # the components onto the sea. Fit and transform on the valid rows
        # only, and keep nodata as NaN in the output so the land mask
        # downstream still identifies the same cells.
        site_ok = ~nodata_mask(feat_mat).any(axis=1)
        if not site_ok.any():
            raise ValueError(f"cfg{cid:03d}: every site sample is nodata")
        pca.fit(feat_mat[site_ok])

        site_scores = np.full((feat_mat.shape[0], pca_n), np.nan)
        site_scores[site_ok] = pca.transform(feat_mat[site_ok])

        pca_cols   = [f'pc{k+1}' for k in range(pca_n)]
        df         = pd.concat(
            [df[['id', 'px', 'py']].reset_index(drop=True),
             pd.DataFrame(site_scores, columns=pca_cols)], axis=1)
        feat_cols  = pca_cols

        h, w       = raster.shape[1], raster.shape[2]
        flat       = raster.reshape(raster.shape[0], -1).T   # (h*w, n_bands)
        cell_ok    = ~nodata_mask(flat).any(axis=1)
        raster_pca = np.full((flat.shape[0], pca_n), np.nan)
        raster_pca[cell_ok] = pca.transform(flat[cell_ok])
        raster     = raster_pca.T.reshape(pca_n, h, w)

    # ── 2. Quantize PCA components to integers so JAX integer LUTs work ──────
    #    floor() keeps values in the natural PCA range (~[-3000, 3000]).
    #    Raw features (pca=0) are already integers — no change needed.
    if quantize:
        raster = np.floor(raster).astype(np.float64)
        for col in feat_cols:
            df[col] = np.floor(df[col]).astype(np.float64)

    # ── 4. Compute steps from (quantized) training features ───────────────────
    # For interpolate=False, R's multicdf uses exact integer matching (%in%),
    # so obs ± step must land on integer values.  Round to nearest integer ≥ 1.
    steps_method = cfg.get('steps_method', 'std')
    if steps_method == 'std':
        stds  = df[feat_cols].std(ddof=1).values
        stds  = np.maximum(stds, 1e-6)
        steps = stds * steps_scalar
        if not cfg['interpolate']:
            steps = np.maximum(np.round(steps), 1.0)
    else:
        # The package's own rule, so the windows tested are the ones a
        # steps_method='adaptive' or 'quantile' run integrates over.
        from pylamap.utils_common import calculate_steps
        steps = calculate_steps(df[feat_cols].values.T.astype(np.float64),
                                method=steps_method,
                                integer=not cfg['interpolate'])

    # ── 5. Save raster TIF ────────────────────────────────────────────────────
    n_bands = raster.shape[0]
    profile = raw_profile.copy()
    profile.update(count=n_bands, dtype='float64')
    # Phases 1-3 run concurrently and each writes these files, while R reads
    # the raster lazily for hours: an in-place write exposes a partially
    # written file. Writing to a unique name and renaming is atomic on POSIX.
    tag = f".tmp{os.getpid()}"
    raster_path = os.path.join(output_dir, f"cfg{cid:03d}_preproc.tif")
    with rasterio.open(raster_path + tag, 'w', driver='GTiff',
                       **{k: v for k, v in profile.items() if k != 'driver'}) as dst:
        dst.write(raster)
    os.replace(raster_path + tag, raster_path)

    # ── 6. Save sites CSV (column names x, y for R compatibility) ────────────
    df_r     = df.rename(columns={'px': 'x', 'py': 'y'})
    csv_path = os.path.join(output_dir, f"cfg{cid:03d}_sites.csv")
    df_r.to_csv(csv_path + tag, index=False)
    os.replace(csv_path + tag, csv_path)

    return raster_path, csv_path, steps, feat_cols


# =============================================================================
# Backend runners
# =============================================================================

def run_numba(raster_path: str, df: pd.DataFrame, cfg: dict,
              steps: np.ndarray, output_path: str, workers: int) -> np.ndarray:
    from pylamap.parlamap import par_lamap_numba
    os.environ['OMP_NUM_THREADS'] = str(workers)

    wfun_py    = None if cfg['weightfun'] == 'none' else cfg['weightfun']
    # uniform is compared against R, which only has an absolute threshold,
    # so weight_param (already scaled to pixels) goes in the max_dist slot.
    wparams_py = (np.array([0.0, cfg['weight_param']])
                  if cfg['weightfun'] == 'uniform'
                  else np.array([cfg['weight_param']]) if wfun_py
                  else np.array([0.5]))

    surface, _ = par_lamap_numba(
        df=df,
        raster_path=raster_path,
        output_path=output_path,
        maxsites=cfg['maxsites'],
        weightfun=wfun_py,
        weightparams=wparams_py,
        nosupport=0.0,
        interpolate=cfg['interpolate'],
        partial=True,
        normalization=None,   # preprocessing + quantization already applied
        steps=steps,
        steps_method='std',
        steps_scalar=1.0,     # scalar baked into steps
        pca=None,             # PCA already applied
        save_surface=True,
    )
    return surface


def run_jax(raster_path: str, df: pd.DataFrame, cfg: dict,
            steps: np.ndarray, output_path: str) -> np.ndarray:
    """
    JAX backend. Receives quantized integer features (same as Numba/R for this
    config), so build_integer_luts works correctly for all feature types.
    """
    import jax.numpy as jnp
    from pylamap.lamap_jax import make_lamap_batch_fn, build_integer_luts
    from pylamap.utils import prepare_data, known_site_coords, known_site_pcdfs_numba

    # Raster features are already quantized integers in the TIF
    with rasterio.open(raster_path) as src:
        # nan_to_num before the cast: with PCA applied, nodata cells carry
        # NaN, which has no int32 representation and casts to an undefined
        # value. This harness evaluates every cell so all three backends see
        # the same input; nodata cells are dropped from the comparison later
        # (_load_tif_surface), so their value only has to be deterministic.
        raster_np = np.nan_to_num(src.read(), nan=0.0, posinf=0.0,
                                  neginf=0.0).astype(np.int32)

    n_bands, height, width = raster_np.shape

    # Build ECDFs — pass cfg['interpolate'] so spline coeffs are built when needed
    col_order  = ['id', 'px', 'py'] + [c for c in df.columns
                                        if c not in ('id', 'px', 'py', 'x', 'y')]
    prepared   = prepare_data(df[col_order])
    site_pcdfs, _, _ = known_site_pcdfs_numba(prepared, interpolate=cfg['interpolate'])
    luts       = build_integer_luts(site_pcdfs)

    coords_arr  = known_site_coords(prepared[:, 0], prepared[:, 1], prepared[:, 2])
    site_coords = jnp.array(coords_arr[:, 1:].astype(np.float32))
    steps_jax   = jnp.array(steps.astype(np.float32))

    rows_np, cols_np = np.mgrid[0:height, 0:width]
    cell_xys   = jnp.array(np.stack([cols_np.ravel(), rows_np.ravel()], axis=1).astype(np.float32))
    cell_feats = jnp.array(np.stack([raster_np[i].ravel() for i in range(n_bands)], axis=1))

    wfun_jax     = None if cfg['weightfun'] == 'none' else cfg['weightfun']
    jax_maxsites = min(cfg['maxsites'], luts.luts.shape[0])
    batch_fn     = make_lamap_batch_fn(jax_maxsites, weightfun=wfun_jax,
                                       interpolate=cfg['interpolate'])

    # For uniform weightfun, weight_param is the max distance threshold
    # For exponential, weight_param is the decay rate λ
    if cfg['weightfun'] == 'uniform':
        # weight_param is an absolute pixel distance for uniform weighting
        # (see generate_lhs_configs); the kernel reads it from max_dist.
        decay_val    = jnp.array(0.0, dtype=jnp.float32)
        max_dist_val = jnp.array(cfg['weight_param'], dtype=jnp.float32)
    elif cfg['weightfun'] == 'exponential':
        decay_val    = jnp.array(cfg['weight_param'], dtype=jnp.float32)
        max_dist_val = jnp.array(0.0, dtype=jnp.float32)  # auto-computed in JAX
    else:  # none
        decay_val    = jnp.array(0.0, dtype=jnp.float32)
        max_dist_val = jnp.array(0.0, dtype=jnp.float32)

    # Warm up JIT
    batch_fn(cell_xys[:10], cell_feats[:10], steps_jax, site_coords,
             luts.mins, luts.luts, luts.lens, luts.coeffs,
             decay_val, max_dist_val).block_until_ready()

    surface_flat = batch_fn(cell_xys, cell_feats, steps_jax, site_coords,
                            luts.mins, luts.luts, luts.lens, luts.coeffs,
                            decay_val, max_dist_val).block_until_ready()

    surface = np.array(surface_flat).reshape(height, width)

    profile = {'driver': 'GTiff', 'dtype': 'float32', 'nodata': None,
               'width': width, 'height': height, 'count': 1}
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(surface[np.newaxis].astype(np.float32))

    return surface


def run_numba_ie(raster_path: str, df: pd.DataFrame, cfg: dict,
                 steps: np.ndarray, output_path: str, workers: int) -> np.ndarray:
    """Numba backend with inclusion-exclusion union (matches R's unionIndependent)."""
    from pylamap.parlamap import par_lamap_caller_numba_ie
    from pylamap.utils import prepare_data, known_site_coords, known_site_pcdfs_numba
    from pylamap.utils import prep_combinations
    import rasterio
    os.environ['OMP_NUM_THREADS'] = str(workers)

    with rasterio.open(raster_path) as src:
        raster_np = src.read().astype(np.float64)
        profile   = src.profile

    n_bands, height, width = raster_np.shape
    col_order  = ['id', 'px', 'py'] + [c for c in df.columns
                                        if c not in ('id', 'px', 'py', 'x', 'y')]
    prepared   = prepare_data(df[col_order])
    coords     = known_site_coords(prepared[:, 0], prepared[:, 1], prepared[:, 2])
    numba_pcdfs, numba_integrals, numba_interpolated = known_site_pcdfs_numba(
        prepared, interpolate=cfg['interpolate'])

    rows_np, cols_np = np.mgrid[0:height, 0:width]
    xy_grid   = np.stack([cols_np.ravel().astype(np.float64),
                          rows_np.ravel().astype(np.float64)], axis=1)
    feat_grid = np.stack([raster_np[i].ravel() for i in range(n_bands)], axis=1)
    raster_data = np.concatenate([xy_grid, feat_grid], axis=1)

    wfun_py    = None if cfg['weightfun'] == 'none' else cfg['weightfun']
    # uniform is compared against R, which only has an absolute threshold,
    # so weight_param (already scaled to pixels) goes in the max_dist slot.
    wparams_py = (np.array([0.0, cfg['weight_param']])
                  if cfg['weightfun'] == 'uniform'
                  else np.array([cfg['weight_param']]) if wfun_py
                  else np.array([0.5]))
    maxsites   = cfg['maxsites']
    combinations = prep_combinations(maxsites)
    results    = np.zeros(raster_data.shape[0], dtype=np.float64)

    results = par_lamap_caller_numba_ie(
        raster_data=raster_data, results=results,
        knownsite_pcdfs=numba_pcdfs, knownsite_integrals=numba_integrals,
        knownsite_interpolated=numba_interpolated, knownsite_coords=coords,
        steps=steps, maxsites=maxsites, weightfun=wfun_py, weightparams=wparams_py,
        combinations=combinations, nosupport=0.0, partial=True,
        interpolate=cfg['interpolate'], raster_width=width,
    )

    surface = results.reshape(height, width)
    profile.update(dtype=rasterio.float32, count=1, compress='lzw')
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(surface[np.newaxis].astype(rasterio.float32))
    return surface


def run_jax_ie(raster_path: str, df: pd.DataFrame, cfg: dict,
               steps: np.ndarray, output_path: str) -> np.ndarray:
    """JAX backend with inclusion-exclusion union (matches R's unionIndependent)."""
    import jax.numpy as jnp
    from pylamap.lamap_jax import make_lamap_batch_fn_ie, build_integer_luts
    from pylamap.utils import prepare_data, known_site_coords, known_site_pcdfs_numba

    with rasterio.open(raster_path) as src:
        # nan_to_num before the cast: with PCA applied, nodata cells carry
        # NaN, which has no int32 representation and casts to an undefined
        # value. This harness evaluates every cell so all three backends see
        # the same input; nodata cells are dropped from the comparison later
        # (_load_tif_surface), so their value only has to be deterministic.
        raster_np = np.nan_to_num(src.read(), nan=0.0, posinf=0.0,
                                  neginf=0.0).astype(np.int32)

    n_bands, height, width = raster_np.shape
    col_order  = ['id', 'px', 'py'] + [c for c in df.columns
                                        if c not in ('id', 'px', 'py', 'x', 'y')]
    prepared   = prepare_data(df[col_order])
    site_pcdfs, _, _ = known_site_pcdfs_numba(prepared, interpolate=cfg['interpolate'])
    luts       = build_integer_luts(site_pcdfs)

    coords_arr  = known_site_coords(prepared[:, 0], prepared[:, 1], prepared[:, 2])
    site_coords = jnp.array(coords_arr[:, 1:].astype(np.float32))
    steps_jax   = jnp.array(steps.astype(np.float32))

    rows_np, cols_np = np.mgrid[0:height, 0:width]
    cell_xys   = jnp.array(np.stack([cols_np.ravel(), rows_np.ravel()], axis=1).astype(np.float32))
    cell_feats = jnp.array(np.stack([raster_np[i].ravel() for i in range(n_bands)], axis=1))

    wfun_jax     = None if cfg['weightfun'] == 'none' else cfg['weightfun']
    jax_maxsites = min(cfg['maxsites'], luts.luts.shape[0])
    batch_fn_ie  = make_lamap_batch_fn_ie(jax_maxsites, weightfun=wfun_jax,
                                          interpolate=cfg['interpolate'])

    if cfg['weightfun'] == 'uniform':
        # absolute threshold, read from max_dist; see run_jax
        decay_val    = jnp.array(0.0, dtype=jnp.float32)
        max_dist_val = jnp.array(cfg['weight_param'], dtype=jnp.float32)
    elif cfg['weightfun'] == 'exponential':
        decay_val    = jnp.array(cfg['weight_param'], dtype=jnp.float32)
        max_dist_val = jnp.array(0.0, dtype=jnp.float32)
    else:
        decay_val    = jnp.array(0.0, dtype=jnp.float32)
        max_dist_val = jnp.array(0.0, dtype=jnp.float32)

    batch_fn_ie(cell_xys[:10], cell_feats[:10], steps_jax, site_coords,
                luts.mins, luts.luts, luts.lens, luts.coeffs,
                decay_val, max_dist_val).block_until_ready()

    surface_flat = batch_fn_ie(cell_xys, cell_feats, steps_jax, site_coords,
                               luts.mins, luts.luts, luts.lens, luts.coeffs,
                               decay_val, max_dist_val).block_until_ready()

    surface = np.array(surface_flat).reshape(height, width)
    profile = {'driver': 'GTiff', 'dtype': 'float32', 'nodata': None,
               'width': width, 'height': height, 'count': 1}
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(surface[np.newaxis].astype(np.float32))
    return surface


def run_r(raster_path: str, csv_path: str, steps: np.ndarray, cfg: dict,
          output_dir: str, workers: int, r_script: str) -> np.ndarray | None:
    """Run R via subprocess. Returns surface array or None on failure."""
    cid       = cfg['config_id']
    out_name  = f"cfg{cid:03d}"
    tif_path  = os.path.join(output_dir, f"{out_name}_r.tif")
    steps_str = ",".join(f"{s:.8g}" for s in steps)

    cmd = [
        "Rscript", r_script,
        "--raster-path",   raster_path,
        "--sites-csv",     csv_path,
        "--steps-vec",     steps_str,
        "--output-name",   out_name,
        "--maxsites",      str(cfg['maxsites']),
        "--workers",       str(workers),
        "--weightfun",     cfg['weightfun'],
        "--normalization", "none",    # preprocessing+quantization already applied
        "--pca",           "0",       # PCA already applied
        "--output",        output_dir,
        "--data-type",     "cyprus",  # ignored when --raster-path provided
    ]
    if cfg['weightfun'] != 'none':
        cmd += ["--weight-param", f"{cfg['weight_param']:.8g}"]
    if cfg['interpolate']:
        cmd.append("--interpolate")

    print(f"  [R] cfg{cid:03d}: maxsites={cfg['maxsites']}, "
          f"interp={cfg['interpolate']}, wf={cfg['weightfun']}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  [R] FAILED (rc={result.returncode})\n{result.stderr[-2000:]}")
        return None
        return None

    if not os.path.exists(tif_path):
        print(f"  [R] Output TIF not found: {tif_path}")
        return None

    with rasterio.open(tif_path) as src:
        surface = src.read(1).astype(np.float64)
    surface[surface < -1e35] = np.nan   # mask R's background sentinel (~-3.4e38)
    return surface


# =============================================================================
# Comparison metrics
# =============================================================================

def compare(a: np.ndarray, b: np.ndarray, label: str) -> dict:
    mask = np.isfinite(a) & np.isfinite(b)
    n    = int(mask.sum())
    if n < 2:
        return dict(label=label, n=n, verdict="NO_DATA")
    av, bv  = a[mask], b[mask]
    r,  _   = pearsonr(av, bv)
    rho, _  = spearmanr(av, bv)
    mae     = float(np.mean(np.abs(av - bv)))
    rmse    = float(np.sqrt(np.mean((av - bv) ** 2)))
    max_abs = float(np.max(np.abs(av - bv)))
    verdict = ("PASS"  if max_abs < 1e-5 else
               "CLOSE" if max_abs < 1e-3 else
               "DIFF"  if r >= 0.99      else "FAIL")
    return dict(label=label, n=n, pearson_r=float(r), spearman_rho=float(rho),
                mae=mae, rmse=rmse, max_abs_diff=max_abs, verdict=verdict)


# =============================================================================
# Summary (aggregates per-config JSONs already on disk)
# =============================================================================

def run_summary(n_configs: int, seed: int, output_dir: str,
                design: str = 'base',
                steps_methods: list[str] | None = None) -> None:
    """
    Build summary CSV by loading per-backend TIFs directly.

    This bypasses the JSON-overwrite problem in multi-phase SLURM runs:
    comparisons are recomputed from whatever TIF files exist on disk,
    independent of which phase last wrote the result JSON.
    """
    configs = select_steps_methods(
        generate_lhs_configs(n_configs, seed, design), design, steps_methods)
    all_res = []
    rows    = []

    for cfg in configs:
        cid = cfg['config_id']

        # Read config params from JSON (any phase's write is fine for params)
        json_path = os.path.join(output_dir, f"cfg{cid:03d}_result.json")
        if os.path.exists(json_path):
            with open(json_path) as f:
                saved = json.load(f)
            # Recorded by the run phase; the feature set depends on the grid
            # and on whether PCA was applied, so there is nothing to guess if
            # it is absent.
            feat_cols = saved.get('feat_cols', [])
            steps_val = saved.get('steps', [])
        else:
            saved     = cfg
            feat_cols = []
            steps_val = []

        # Load available backend TIFs (including IE variants if present)
        surfaces = {}
        for backend in ('numba', 'jax', 'r', 'numba_ie', 'jax_ie'):
            tif  = os.path.join(output_dir, f"cfg{cid:03d}_{backend}.tif")
            surf = _load_tif_surface(tif)
            if surf is not None:
                surfaces[backend] = surf

        if not surfaces:
            print(f"  cfg{cid:03d}: no TIFs found — skipping")
            continue

        # Recompute comparisons from TIFs
        comparisons = []
        pairs = [('r', 'numba'), ('r', 'jax'), ('numba', 'jax'),
                 ('r', 'numba_ie'), ('r', 'jax_ie'), ('numba_ie', 'jax_ie')]
        for a_key, b_key in pairs:
            if a_key in surfaces and b_key in surfaces:
                comp = compare(surfaces[a_key], surfaces[b_key],
                               f"{a_key}_vs_{b_key}")
                comparisons.append(comp)

        res = {**cfg,
               'steps': steps_val,
               'feat_cols': feat_cols,
               'comparisons': comparisons,
               'backends_run': list(surfaces.keys()),
               'timestamp': saved.get('timestamp', '')}
        all_res.append(res)

        row = {k: cfg[k] for k in ['config_id', 'maxsites', 'normalization',
                                    'interpolate', 'weightfun', 'pca',
                                    'steps_method', 'steps_scalar', 'weight_param',
                                    'needs_quantize']}
        row['backends_run'] = ','.join(sorted(surfaces.keys()))
        for comp in comparisons:
            lbl = comp['label']
            row[f"{lbl}_max_abs"]   = comp.get('max_abs_diff', np.nan)
            row[f"{lbl}_pearson_r"] = comp.get('pearson_r',    np.nan)
            row[f"{lbl}_verdict"]   = comp.get('verdict',      'N/A')
        rows.append(row)

    if not rows:
        print("No TIF results found.")
        return

    df = pd.DataFrame(rows)
    csv_out = os.path.join(output_dir, "lhs_equivalence_summary.csv")
    df.to_csv(csv_out, index=False)
    print(f"Summary CSV written: {csv_out}  ({len(df)} configs)")

    for pair in ['r_vs_numba', 'r_vs_jax', 'numba_vs_jax',
                 'r_vs_numba_ie', 'r_vs_jax_ie', 'numba_ie_vs_jax_ie']:
        vcol = f"{pair}_verdict"
        if vcol not in df.columns:
            continue
        sub      = df[vcol].dropna()
        n_total  = len(sub)
        counts   = sub.value_counts()
        max_col  = f"{pair}_max_abs"
        max_vals = df[max_col].dropna() if max_col in df else pd.Series(dtype=float)
        print(f"\n{pair} ({n_total} configs with both backends):")
        print(f"  PASS  (max|Δ|<1e-5): {counts.get('PASS', 0)}/{n_total}")
        print(f"  CLOSE (max|Δ|<1e-3): {counts.get('CLOSE', 0)}/{n_total}")
        print(f"  DIFF  (r≥0.99):       {counts.get('DIFF', 0)}/{n_total}")
        print(f"  FAIL:                 {counts.get('FAIL', 0)}/{n_total}")
        if len(max_vals):
            print(f"  max|Δ| range: [{max_vals.min():.2e}, {max_vals.max():.2e}]")

    # Persist the recomputed comparisons to the summary JSON
    with open(os.path.join(output_dir, "lhs_equivalence_summary.json"), 'w') as f:
        json.dump(all_res, f, indent=2, default=str)


# =============================================================================
# Main
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="LHS Equivalence: R vs Numba vs JAX")
    p.add_argument("--n-configs",      type=int,  default=32,
                   help="Configurations to run; rounded up to a multiple of "
                        "the categorical cells (8 in 'base', 24 in 'steps', 4 "
                        "in 'unweighted') so "
                        "the factorial stays balanced. 32 = every base cell "
                        "four times, which puts every integer maxsites from 5 "
                        "to 20 in the design.")
    p.add_argument("--design",         type=str,  default="base",
                   choices=DESIGNS,
                   help="'base': std-derived windows only (the published "
                        "sweep). 'steps': adds steps_method in {std, quantile, "
                        "adaptive} as a categorical axis. 'unweighted': "
                        "weightfun none (R's default) only. The config_id -> "
                        "config mapping differs between designs, so give each "
                        "its own --output.")
    p.add_argument("--steps-methods",  type=str,  default=None,
                   help="Comma-separated subset of the design's steps_method "
                        "levels, e.g. 'adaptive,quantile'. Configs outside it "
                        "are skipped and left out of the summary; config_ids "
                        "keep their meaning, so a later run of the remaining "
                        "levels completes the same design. Default: all.")
    p.add_argument("--config-id",      type=int,  default=None,
                   help="Run only this config (0-indexed); for SLURM array tasks")
    p.add_argument("--summarize-only", action="store_true",
                   help="Aggregate existing per-config JSONs; skip running backends")
    p.add_argument("--height",         type=int,  default=300)
    p.add_argument("--width",          type=int,  default=300)
    p.add_argument("--workers",        type=int,  default=8,
                   help="SNOW workers (R) and OMP threads (Numba)")
    p.add_argument("--output",         type=str,  default="results/lhs_equivalence")
    p.add_argument("--seed",           type=int,  default=42)
    p.add_argument("--data-dir",       type=str,  default=None)
    p.add_argument("--grid",           type=str,  default="bottom_left",
                   choices=sorted(_GRIDS),
                   help="Which Cyprus grid to crop. Feature names and band "
                        "count are read from the raster.")
    p.add_argument("--skip-r",         action="store_true")
    p.add_argument("--skip-jax",       action="store_true")
    p.add_argument("--skip-numba",     action="store_true")
    p.add_argument("--include-ie",     action="store_true",
                   help="Also run Numba-IE and JAX-IE (inclusion-exclusion union) "
                        "for R-equivalence validation")
    p.add_argument("--r-script",       type=str,  default=str(_R_SCRIPT))
    return p.parse_args()


def _load_tif_surface(path: str) -> np.ndarray | None:
    """Load a TIF surface, masking large sentinel values used as nodata by R."""
    if not os.path.exists(path):
        return None
    try:
        with rasterio.open(path) as src:
            surf = src.read(1).astype(np.float64)
        surf[surf < -1e35] = np.nan  # R background sentinel (~-3.4e38)
        return surf
    except Exception:
        # Corrupted or empty TIF (e.g., R OOM during write)
        return None


def run_one_config(cfg: dict, raw_raster: np.ndarray, raw_profile: dict,
                   raw_df: pd.DataFrame, args) -> dict:
    """Run all applicable backends for one config and return result dict.

    Safe for multi-phase SLURM runs: if a result JSON already exists, the
    newly-run backends are merged into it and comparisons are recomputed from
    all TIFs present on disk (not just those produced in this invocation).
    """
    cid = cfg['config_id']
    print(f"\n{'='*60}")
    print(f"Config {cid:03d}: maxsites={cfg['maxsites']}, "
          f"interp={cfg['interpolate']}, norm={cfg['normalization']}, "
          f"pca={cfg['pca']}, wf={cfg['weightfun']}, "
          f"steps={cfg['steps_method']}, sc={cfg['steps_scalar']:.3f}, wp={cfg['weight_param']:.3f}, "
          f"quantize={cfg['needs_quantize']}")

    # weight_param arrives on the scale of its weight function
    # (generate_lhs_configs); it is not rescaled here.
    cfg = cfg.copy()
    if cfg['weightfun'] == 'uniform':
        raster_diag = float(np.sqrt(args.height**2 + args.width**2))
        print(f"  uniform threshold: {cfg['weight_param']:.1f} px "
              f"(raster diagonal {raster_diag:.0f} px)")

    t0 = time.perf_counter()
    raster_path, csv_path, steps, feat_cols = preprocess_config(
        raw_raster, raw_profile, raw_df, cfg, args.output)
    print(f"  Preprocessing: {time.perf_counter()-t0:.2f}s | "
          f"steps={np.round(steps, 3)}")

    # df for Numba/JAX (uses px, py column names)
    df_py = pd.read_csv(csv_path).rename(columns={'x': 'px', 'y': 'py'})

    if not args.skip_numba:
        nb_out = os.path.join(args.output, f"cfg{cid:03d}_numba.tif")
        t0 = time.perf_counter()
        try:
            run_numba(raster_path, df_py, cfg, steps, nb_out, args.workers)
            print(f"  Numba: {time.perf_counter()-t0:.2f}s")
        except Exception as e:
            print(f"  Numba FAILED: {e}")

    if not args.skip_jax and cfg['jax_ok']:
        jax_out = os.path.join(args.output, f"cfg{cid:03d}_jax.tif")
        t0 = time.perf_counter()
        try:
            run_jax(raster_path, df_py, cfg, steps, jax_out)
            print(f"  JAX:   {time.perf_counter()-t0:.2f}s")
        except Exception as e:
            print(f"  JAX FAILED: {e}")

    if not args.skip_r and cfg['r_ok']:
        # A private copy for R: the shared files may be replaced by a
        # concurrent phase while R, which reads lazily, is still running.
        import shutil
        r_raster = os.path.join(args.output, f"cfg{cid:03d}_preproc_r.tif")
        r_csv    = os.path.join(args.output, f"cfg{cid:03d}_sites_r.csv")
        shutil.copyfile(raster_path, r_raster)
        shutil.copyfile(csv_path, r_csv)
        t0 = time.perf_counter()
        surf_r = run_r(r_raster, r_csv, steps, cfg,
                       args.output, args.workers, args.r_script)
        if surf_r is not None:
            print(f"  R:     {time.perf_counter()-t0:.2f}s")

    if args.include_ie and not args.skip_numba:
        nb_ie_out = os.path.join(args.output, f"cfg{cid:03d}_numba_ie.tif")
        t0 = time.perf_counter()
        try:
            run_numba_ie(raster_path, df_py, cfg, steps, nb_ie_out, args.workers)
            print(f"  Numba-IE: {time.perf_counter()-t0:.2f}s")
        except Exception as e:
            print(f"  Numba-IE FAILED: {e}")

    if args.include_ie and not args.skip_jax and cfg['jax_ok']:
        jax_ie_out = os.path.join(args.output, f"cfg{cid:03d}_jax_ie.tif")
        t0 = time.perf_counter()
        try:
            run_jax_ie(raster_path, df_py, cfg, steps, jax_ie_out)
            print(f"  JAX-IE:   {time.perf_counter()-t0:.2f}s")
        except Exception as e:
            print(f"  JAX-IE FAILED: {e}")

    # ── Load ALL available backend TIFs (this phase + prior phases) ──────────
    surfaces = {}
    for backend in ('numba', 'jax', 'r', 'numba_ie', 'jax_ie'):
        tif = os.path.join(args.output, f"cfg{cid:03d}_{backend}.tif")
        surf = _load_tif_surface(tif)
        if surf is not None:
            surfaces[backend] = surf

    # ── Compute pairwise comparisons across all available backends ────────────
    comparisons = []
    pairs = [('r', 'numba'), ('r', 'jax'), ('numba', 'jax'),
             ('r', 'numba_ie'), ('r', 'jax_ie'), ('numba_ie', 'jax_ie')]
    for a_key, b_key in pairs:
        if a_key in surfaces and b_key in surfaces:
            comp = compare(surfaces[a_key], surfaces[b_key],
                           f"{a_key}_vs_{b_key}")
            comparisons.append(comp)
            print(f"  {comp['label']}: max|Δ|={comp.get('max_abs_diff', float('nan')):.2e}, "
                  f"r={comp.get('pearson_r', float('nan')):.6f} → {comp['verdict']}")

    result = {**cfg, 'steps': steps.tolist(), 'feat_cols': feat_cols,
              'comparisons': comparisons, 'backends_run': list(surfaces.keys()),
              'timestamp': datetime.now().isoformat()}

    out_json = os.path.join(args.output, f"cfg{cid:03d}_result.json")
    with open(out_json, 'w') as f:
        json.dump(result, f, indent=2)

    return result


def main():
    from pylamap.utils_common import feature_columns

    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    # ── Summarize-only mode ───────────────────────────────────────────────────
    if args.summarize_only:
        run_summary(args.n_configs, args.seed, args.output, args.design,
                    args.steps_methods)
        return

    # ── Detect data dir ───────────────────────────────────────────────────────
    data_dir = args.data_dir or _DEFAULT_DATA_DIR
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Cyprus data not found at {data_dir}. Set --data-dir.")

    # ── Check JAX availability ────────────────────────────────────────────────
    if not args.skip_jax:
        try:
            import jax
            print(f"JAX available: {jax.default_backend()}")
        except ImportError:
            print("JAX not available — skipping JAX backend")
            args.skip_jax = True

    # ── Generate configs ──────────────────────────────────────────────────────
    configs = generate_lhs_configs(args.n_configs, args.seed, args.design)
    selected = {c['config_id'] for c in
                select_steps_methods(configs, args.design, args.steps_methods)}

    # Decided before any data is read, so an array task for an unselected
    # steps_method costs seconds.
    if args.config_id is not None and args.config_id not in selected:
        print(f"Config {args.config_id:03d}: steps_method="
              f"{configs[args.config_id]['steps_method']} not in "
              f"--steps-methods {args.steps_methods} — skipping")
        return

    # ── Load raw Cyprus data once ─────────────────────────────────────────────
    print(f"\nLoading raw Cyprus {args.height}×{args.width} crop ({args.grid})...")
    raw_raster, raw_profile, col_off, row_off = load_raw_cyprus(
        data_dir, args.height, args.width, args.grid)
    raw_df = load_sites(data_dir, args.height, args.width,
                        col_off, row_off, raw_raster, raw_profile, args.grid)
    n_avail = raw_df['id'].nunique()
    print(f"  {n_avail} unique sites, {len(raw_df)} samples, "
          f"{raw_raster.shape[0]} bands: {feature_columns(raw_df)}")

    # Clip maxsites to available
    for cfg in configs:
        cfg['maxsites'] = min(cfg['maxsites'], n_avail)

    # ── Single-config mode (SLURM array task) ─────────────────────────────────
    if args.config_id is not None:
        cfg = configs[args.config_id]
        run_one_config(cfg, raw_raster, raw_profile, raw_df, args)
        return

    # ── Full sequential run ───────────────────────────────────────────────────
    print(f"\nRunning {len(selected)} LHS configs "
          f"(seed={args.seed}, design={args.design})")
    for cfg in configs:
        if cfg['config_id'] not in selected:
            continue
        run_one_config(cfg, raw_raster, raw_profile, raw_df, args)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}\nSUMMARY\n{'='*60}")
    run_summary(args.n_configs, args.seed, args.output, args.design,
                args.steps_methods)
    print(f"\nAll results saved to: {args.output}")


if __name__ == "__main__":
    main()
