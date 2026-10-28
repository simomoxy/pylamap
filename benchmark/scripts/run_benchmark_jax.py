#!/usr/bin/env python3
#
# JAX LAMAP Benchmark Script
#
# Runs JAX LAMAP on mock or real Cyprus data, comparing correctness and speed
# against Numba. Uses same data loading as run_benchmark_numba.py for a fair comparison.
#
# Usage:
#   python scripts/run_benchmark_jax.py [OPTIONS]
#
# Options:
#   --height N        Raster height in pixels (default: 100; 0 = whole grid)
#   --width N         Raster width in pixels (default: 100; 0 = whole grid)
#   --maxsites N      Maximum number of sites (default: 10; 0 = all sites)
#   --data-type TYPE  "mock" | "cyprus" (default: mock)
#   --grid NAME       Cyprus grid: "bottom_left" (2424x2025, reported) or
#                     "full" (4847x8101, whole island) (default: bottom_left)
#   --data-dir PATH   Root directory of Cyprus data (default: local data/)
#   --output DIR      Output directory (default: results/benchmark)
#   --weightfun STR   "exponential" | "uniform" | "none" (default: exponential)
#   --decay FLOAT     Decay rate for exponential weighting (default: 0.5)
#   --chunk-cells N   Split the kernel timing into N-cell chunks (default: 0 =
#                     one call; required for the full island, see the flag help)
#   --raster-path P   Use this prepared raster TIF (bypasses data loading)
#   --sites-csv P     Use this prepared sites CSV (bypasses data loading)
#   --no-numba        Skip numba run (just benchmark JAX speed)
# ------------------------------------------------------------------------------

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

PROJECT_DIR = Path(__file__).parent.parent.parent
# src layout: pylamap lives in src/, so add both (root for benchmark helpers,
# src/ so `import pylamap` works from a plain checkout without pip install).
sys.path.insert(0, str(PROJECT_DIR / "src"))
sys.path.insert(0, str(PROJECT_DIR))

import jax
import jax.numpy as jnp


# Without --data-dir: $PYLAMAP_DATA_DIR, else the repository's data/cyprus.
_DEFAULT_DATA_DIR = os.environ.get("PYLAMAP_DATA_DIR", str(PROJECT_DIR / "data" / "cyprus"))

# Which Cyprus grid to read, as (feature raster, label subdirectory) relative
# to the data dir. "bottom_left" is the 2424x2025 window every reported
# benchmark uses; "full" is the whole island (4847x8101 = 39.3M cells), which
# only the full-resolution figure needs. Feature names and band count are read
# from whichever raster is selected, so a grid may carry any number of bands.
_CYPRUS_GRIDS = {
    "bottom_left":       ("multiband/nasadem_bottom_left/bronze_age_multiband_5band.tif",
                          "nasadem_bottom_left"),
    "full":              ("multiband/nasadem/bronze_age_multiband_5band.tif",
                          "nasadem"),
    # The 7-band stacks the 5-band set was selected from, kept so the
    # covariate choice stays reproducible.
    "bottom_left_7band": ("multiband/nasadem_bottom_left/bronze_age_multiband.tif",
                          "nasadem_bottom_left"),
    "full_7band":        ("multiband/nasadem/bronze_age_multiband.tif",
                          "nasadem"),
}


def parse_args():
    parser = argparse.ArgumentParser(description="JAX LAMAP Benchmark")
    parser.add_argument("--height",    type=int,   default=100)
    parser.add_argument("--width",     type=int,   default=100)
    parser.add_argument("--maxsites",  type=int,   default=10,
                        help="Neighbourhood size k: how many nearest sites each "
                             "cell selects, from ALL loaded sites (0 = use all "
                             "loaded). This is the algorithm's k, nothing else.")
    parser.add_argument("--n-sites",   type=int,   default=0,
                        help="How many sites to LOAD (cyprus) or GENERATE (mock). "
                             "0 = every available site (cyprus) / 108, mirroring "
                             "Cyprus (mock). This is a data-size knob only; it "
                             "must not be confused with k (--maxsites).")
    parser.add_argument("--all-sites", action="store_true",
                        help="Treat a crop as a TILE of the full island: keep every "
                             "site and shift its coordinates by the window origin, so "
                             "cell-to-site distances match the full run. Without it a "
                             "crop keeps only the sites inside it (3 of 108 at 300x300), "
                             "which cannot support large k.")
    parser.add_argument("--data-type", type=str,   default="mock",
                        choices=["mock", "cyprus"])
    parser.add_argument("--grid",      type=str,   default="bottom_left",
                        choices=sorted(_CYPRUS_GRIDS),
                        help="Which Cyprus grid to read (cyprus only): "
                             "'bottom_left' is the 2424x2025 window every reported "
                             "benchmark uses; 'full' is the whole island, 4847x8101. "
                             "They do NOT carry the same site set: the window's "
                             "label raster has 108 sites, the island's has 590, so "
                             "a full-island runtime is not the window's scaled by "
                             "cell count.")
    parser.add_argument("--data-dir",  type=str,   default=None,
                        help="Root directory of Cyprus data (auto-detected if omitted)")
    parser.add_argument("--raster-path", type=str, default=None,
                        help="Use this prepared multiband TIF instead of generating "
                             "mock data or loading Cyprus. Must be given together "
                             "with --sites-csv; the pair bypasses all data "
                             "preparation, exactly as run_benchmark.R's flags of "
                             "the same name do.")
    parser.add_argument("--sites-csv",   type=str, default=None,
                        help="Use this prepared sites CSV (columns id,x,y then one "
                             "column per raster band, in band order). x/y are 0-based "
                             "pixel coordinates and are renamed to px/py on read. "
                             "Must be given together with --raster-path.")
    parser.add_argument("--output-name", type=str, default=None,
                        help="Override the generated config name used for output "
                             "filenames (mirrors run_benchmark.R's --output-name)")
    parser.add_argument("--output",    type=str,   default="results/benchmark")
    parser.add_argument("--weightfun", type=str,   default="exponential",
                        choices=["exponential", "uniform", "none"])
    parser.add_argument("--decay",     type=float, default=0.5,
                        help="Decay rate for exponential weighting")
    parser.add_argument("--no-numba",  action="store_true",
                        help="Skip numba comparison run")
    parser.add_argument("--interpolate", action="store_true", default=False,
                        help="Use Hyman spline interpolation (default: floor-based)")
    parser.add_argument("--repeats", type=int, default=1,
                        help="Number of warm timed runs (after the cold/JIT run)")
    parser.add_argument("--no-mask-nodata", dest="mask_nodata",
                        action="store_false", default=True,
                        help="Keep nodata cells and site samples. The default is "
                             "to mask them: NASADEM encodes sea as -32768 while "
                             "the file declares -9999, so unmasked runs compute "
                             "probabilities for sea AND let the sentinel stretch "
                             "the dem support, inflating its integration window "
                             "~24x until elevation stops discriminating. Off only "
                             "for reproducing pre-masking numbers.")
    parser.add_argument("--chunk-cells", type=int, default=0,
                        help="Split the kernel timing over chunks of this many "
                             "cells. 0 (default) issues one call for the whole "
                             "raster, which is what every reported number uses; "
                             "leave it at 0 for the table. The peak intermediate "
                             "is the (cells x sites) distance tensor, so the full "
                             "island (39.3M x 108 x 4 B = 17 GB) needs a chunk.")
    parser.add_argument("--full-run", action="store_true",
                        help="Also time a full LAMAP run (raster load + LUT build + "
                             "compute + write TIF) via par_lamap_jax. This is the "
                             "scope comparable to the R and Numba benchmarks; the "
                             "kernel-only timing alone is not.")
    return parser.parse_args()


# =============================================================================
# Cyprus real data loading
# =============================================================================

def load_cyprus_data(data_dir: str, n_sites_load: int, height=None, width=None,
                     output_dir=None, config_name=None, all_sites=False,
                     grid="bottom_left", mask_nodata=True):
    """
    Load the Cyprus Bronze Age raster + known sites.
    Returns (raster_np, knownsite_df, raster_path) where raster_np has shape
    (n_bands, height, width), quantized to the integer grid the LUT assumes.

    n_sites_load subsets the SITE SET and is a data-size knob only; 0 keeps
    every site, which is what the algorithm specifies. It is NOT the
    neighbourhood size k -- that is --maxsites, and lamap selects those k
    nearest PER CELL from whatever is loaded here.

    height/width crop the TOP-RIGHT corner, the same window
    run_benchmark_numba.py takes and byte-identical to R's geographic crop.
    Passing them was previously ignored here, so a partial-size Cyprus config
    gave JAX the full 4.9M cells while the other two backends got the crop.

    all_sites makes the crop a TILE of the full island: sites are read from the
    full raster and shifted by the same window origin as the cells, so every
    cell-to-site distance is the one the full run computes and the tile's
    surface is bit-identical to the full surface on that window. Cropping
    otherwise also drops the sites outside the window (3 of 108 at 300x300),
    which cannot support large k.

    grid selects the raster: 'bottom_left' is the reported 2424x2025 window,
    'full' the whole island. height/width still crop whichever one is chosen.
    """
    import rasterio
    from pylamap.dataset import LAMAPDataLoader
    from pylamap.utils_common import (quantize_raster, drop_nodata_samples,
                                      feature_columns)

    raster_rel, label_subdir = _CYPRUS_GRIDS[grid]
    raster_path = os.path.normpath(f"{data_dir}/{raster_rel}")
    label_path  = f"{data_dir}/labels/{label_subdir}/bronze_age_labels_radius=295_with_ids.tif"
    full_raster_path = raster_path

    print(f"Loading Cyprus raster: {raster_path}")
    with rasterio.open(raster_path) as src:
        full_height, full_width = src.height, src.width
        # 0 (or None) means "whole grid", so a caller that does not know the
        # raster's dimensions cannot accidentally crop it.
        if not height:
            height = full_height
        if not width:
            width = full_width
        crop = height < full_height or width < full_width
        if crop:
            col_off, row_off = full_width - width, 0     # top-right corner
            window = rasterio.windows.Window(col_off, row_off, width, height)
            raster_np = quantize_raster(src.read(window=window))
            profile = src.profile.copy()
            profile.update(height=height, width=width,
                           transform=src.window_transform(window))
        else:
            col_off = row_off = 0
            height, width = full_height, full_width
            raster_np = quantize_raster(src.read())
        # profile carries no band descriptions, and the loader takes its
        # feature names from them, so they are copied onto the crop below.
        descriptions = src.descriptions
    print(f"  Raster shape: {height} x {width} x {raster_np.shape[0]} bands")

    if crop:
        # Write the crop so the full-run path (which reads from disk, as R and
        # Numba do) sees exactly these cells.
        out = output_dir or "."
        cropped_path = f"{out}/{config_name or 'cyprus'}_crop.tif"
        with rasterio.open(cropped_path, "w", **profile) as dst:
            dst.write(raster_np)
            dst.descriptions = descriptions
        raster_path = cropped_path
        print(f"  Crop written: {cropped_path}")

    # In tile mode sites come from the full raster, so keep that path here;
    # raster_path has by now been repointed at the crop.
    tile_mode = bool(crop and all_sites)
    # features=None: names and count come from the raster's own band
    # descriptions, so a 5-band, 7-band or single-band DEM stack all load.
    ds = LAMAPDataLoader(
        features=None,
        feature_path=full_raster_path if tile_mode else raster_path,
        label_path=label_path,
        meta_patches_path=None,
        period='bronze_age', dataset='DEM',
        kfold=5, use_pca=False, pca_components=3, normalization=None,
    )
    knownsite_df = ds.load_data('full')

    if mask_nodata:
        # A site sample on a nodata cell is not an observation of that site's
        # environment. On the Cyprus window 647 of 33,706 samples are NaN, which
        # the ECDF counts but places nowhere, lowering those sites' mass. Coded
        # as the sentinel -32768 they would enter the ECDF and widen the
        # elevation window from 182 to 4,209 (23x).
        # All backends must drop the same rows for the ECDFs to agree.
        knownsite_df, n_dropped = drop_nodata_samples(
            knownsite_df, feature_columns(knownsite_df))
        print(f"  Dropped {n_dropped} site samples on nodata "
              f"({100 * n_dropped / (len(knownsite_df) + n_dropped):.2f}%)")

    if crop:
        inside = ((knownsite_df['px'] >= col_off) & (knownsite_df['px'] < col_off + width) &
                  (knownsite_df['py'] >= row_off) & (knownsite_df['py'] < row_off + height))
        if not tile_mode:
            # Standalone region: only the sites inside the window exist.
            knownsite_df = knownsite_df[inside].copy()
        else:
            knownsite_df = knownsite_df.copy()
        # Shift cells and sites by the same origin, so the two share one frame.
        # In tile mode the sites outside the window keep their true distances
        # and simply fall outside [0, width) x [0, height).
        knownsite_df['px'] -= col_off
        knownsite_df['py'] -= row_off
        if knownsite_df.empty:
            raise ValueError(
                f"No sites in the {height}x{width} top-right crop of the "
                f"'{grid}' grid. Use a larger region, or --all-sites to treat "
                f"it as a tile of the full island.")
        if tile_mode:
            n_in = knownsite_df[inside.loc[knownsite_df.index]]['id'].nunique()
            print(f"  Tile mode: kept all {knownsite_df['id'].nunique()} sites "
                  f"({n_in} inside the window)")

    n_all = knownsite_df['id'].nunique()
    print(f"  Loaded {len(knownsite_df)} samples, {n_all} unique sites")

    # Subsetting is opt-in via --n-sites; --maxsites is k and never subsets.
    # Sorted, not order-of-appearance: run_benchmark.R selects
    # sort(unique(ids))[1:n], and pandas .unique() returns first-appearance
    # order (raster scan order), so the two picked near-disjoint site sets for
    # the same --n-sites.
    if n_sites_load > 0 and n_all > n_sites_load:
        selected = np.sort(knownsite_df['id'].unique())[:n_sites_load]
        knownsite_df = knownsite_df[knownsite_df['id'].isin(selected)]
        print(f"  Subset to {knownsite_df['id'].nunique()} sites (--n-sites={n_sites_load})")
    else:
        print(f"  Using all {n_all} sites")

    return raster_np, knownsite_df, raster_path


# =============================================================================
# Mock data (matches run_benchmark_numba.py exactly)
# =============================================================================

def generate_mock_data(height, width, n_sites_load):
    """Generate the mock raster and n_sites_load known sites (seeded, so this
    matches run_benchmark_numba.py bit for bit). n_sites_load is a site COUNT,
    never the neighbourhood size k."""
    np.random.seed(42)
    n_bands = 5
    sigma = min(10.0, max(height, width) / 10.0)

    mock_raster = np.zeros((n_bands, height, width), dtype=np.float32)
    for i in range(n_bands):
        noise = np.random.randn(height, width).astype(np.float32)
        smoothed = gaussian_filter(noise, sigma=sigma)
        min_val, max_val = smoothed.min(), smoothed.max()
        normalized = (smoothed - min_val) / (max_val - min_val) if max_val > min_val else np.zeros_like(smoothed)
        mock_raster[i] = np.round(normalized * 100).astype(np.float32)

    n_sites = n_sites_load
    margin = max(5, min(height, width) // 10)
    # Same clamp as run_benchmark.R's mock branch, which samples coordinates
    # without replacement and so cannot exceed this; applied here too to keep
    # the three harnesses generating the same site count for a given raster.
    max_positions = min(height - 2 * margin, width - 2 * margin) + 1
    if n_sites > max_positions:
        print(f"  WARNING: {n_sites} sites requested but a {height}x{width} mock "
              f"raster fits only {max_positions}; clamping")
        n_sites = max_positions
    site_y = np.random.randint(margin, height - margin, n_sites)
    site_x = np.random.randint(margin, width  - margin, n_sites)

    knownsite_list = []
    site_id = 1
    for sy, sx in zip(site_y, site_x):
        radius = max(5, min(height, width) // 5)
        for _ in range(40):
            dy = np.random.randint(-radius, radius + 1)
            dx = np.random.randint(-radius, radius + 1)
            py = max(0, min(height - 1, sy + dy))
            px = max(0, min(width  - 1, sx + dx))
            values = mock_raster[:, py, px]
            knownsite_list.append({
                'id': float(site_id), 'px': float(px), 'py': float(py),
                'dem': float(values[0]), 'aspect': float(values[1]),
                'slope': float(values[2]), 'curvature': float(values[3]),
                'water': float(values[4]),
            })
        site_id += 1

    return mock_raster, pd.DataFrame(knownsite_list)


# =============================================================================
# Build JAX LUTs from known-site dataframe
# =============================================================================

def build_luts_from_df(knownsite_df: pd.DataFrame):
    """
    Build integer LUTs from the known-site dataframe via known_site_pcdfs_numba.

    Returns:
        luts:        IntegerLUTs  (JAX arrays)
        steps:       jnp.ndarray (n_vars,) — float std per feature
        site_coords: jnp.ndarray (n_sites, 2) — (px, py) per unique site
    """
    from pylamap.lamap_jax import build_integer_luts
    # utils_common is pure numpy — importing it keeps the JAX path free of numba,
    # which matters on clusters where a numba module cannot be loaded alongside
    # the CUDA-enabled jax module. The numba equivalent costs ~6 s of JIT
    # compilation to save milliseconds on 15 sites; see build_lamap_context.
    from pylamap.utils_common import (prepare_data, known_site_coords,
                                      known_site_pcdfs_numpy, feature_columns)

    # Whatever bands the raster carried, in band order.
    feature_cols = feature_columns(knownsite_df)

    # Prepare data array: [id, px, py, features...]
    col_order = ['id', 'px', 'py'] + feature_cols
    prepared = prepare_data(knownsite_df[col_order])

    # Compute per-site ECDFs (numerically identical to known_site_pcdfs_numba;
    # asserted in tests/test_backends.py)
    site_pcdfs = known_site_pcdfs_numpy(prepared)
    luts = build_integer_luts(site_pcdfs)

    # Site coordinates: (n_sites, 3) → drop id column → (n_sites, 2)
    coords = known_site_coords(prepared[:, 0], prepared[:, 1], prepared[:, 2])
    site_coords = jnp.array(coords[:, 1:].astype(np.float32))  # (px, py)

    # Steps: match Numba backend (calculate_steps, method='std')
    from pylamap.utils_common import calculate_steps
    all_features = knownsite_df[feature_cols].values
    # integer=True: this path is the floor-based LUT, matching R's rounded steps.
    steps_np = calculate_steps(all_features.T, method='std', use_pca=False,
                               integer=True).astype(np.float32)
    steps = jnp.array(steps_np)

    return luts, steps, site_coords


# =============================================================================
# Run JAX LAMAP over full raster
# =============================================================================

def run_jax_lamap(raster_np, knownsite_df, maxsites, weightfun, weightparams,
                  interpolate=False, repeats=1, chunk_cells=0, mask_nodata=True):
    from pylamap.lamap_jax import make_lamap_batch_fn
    from pylamap.utils_common import land_mask

    n_bands, height, width = raster_np.shape
    n_grid = height * width

    print("Building integer LUTs...")
    t0 = time.perf_counter()
    luts, steps, site_coords = build_luts_from_df(knownsite_df)
    t_build = time.perf_counter() - t0
    n_sites_used = luts.luts.shape[0]
    print(f"  LUT build time: {t_build*1000:.1f} ms")
    print(f"  LUT shape: {luts.luts.shape}  ({luts.luts.nbytes/1024:.1f} KB)")
    print(f"  Steps: {np.array(steps)}")

    # Build raster cell array: (n_cells, n_vars)
    # Pixel coords as (col, row) = (x, y) matching site px/py convention
    rows, cols = np.mgrid[0:height, 0:width]
    cell_xys_np   = np.stack([cols.ravel(), rows.ravel()], axis=1).astype(np.float32)
    # Kept in float until after masking: rasters that encode nodata as NaN have
    # no int32 representation for it, and casting NaN is undefined, so the
    # gather below must happen first.
    cell_feats_f = np.stack(
        [raster_np[i].ravel() for i in range(n_bands)], axis=1)

    # Nodata cells lie outside the study area but still index into the LUTs and
    # return a finite probability, so an unmasked surface assigns archaeological
    # potential to sea. Gather the valid cells, evaluate only those, and scatter
    # the result back into a full-size surface with NaN elsewhere.
    if mask_nodata:
        land_idx = np.flatnonzero(land_mask(raster_np).ravel())
        cell_xys_np  = cell_xys_np[land_idx]
        cell_feats_f = cell_feats_f[land_idx]
        print(f"  Land cells: {len(land_idx):,} / {n_grid:,} "
              f"({100 * len(land_idx) / n_grid:.1f}%) — nodata excluded")
    else:
        land_idx = None
        # Nothing removes nodata on this path, so give it a defined value
        # rather than whatever the undefined NaN->int32 cast produces.
        cell_feats_f = np.nan_to_num(cell_feats_f, nan=0.0,
                                     posinf=0.0, neginf=0.0)
    cell_feats_np = cell_feats_f.astype(np.int32)
    n_cells = cell_xys_np.shape[0]

    cell_xys   = jnp.array(cell_xys_np)
    cell_feats = jnp.array(cell_feats_np)

    wfun = None if weightfun == "none" else weightfun
    # maxsites for JAX = min(requested, available sites)
    jax_maxsites = min(maxsites, n_sites_used) if maxsites > 0 else n_sites_used
    batch_fn = make_lamap_batch_fn(jax_maxsites, weightfun=wfun, interpolate=interpolate)

    # decay and max_dist are now dynamic — pass as JAX scalars
    decay_val    = jnp.array(weightparams[0], dtype=jnp.float32)
    max_dist_val = jnp.array(
        weightparams[1] if (len(weightparams) > 1 and weightparams[1] is not None) else 0.0,
        dtype=jnp.float32,
    )

    # Timed runs. The first full-raster call is the cold run: it includes JIT
    # compilation for this shape. Runs 2..repeats+1 are warm.
    chunking = 0 < chunk_cells < n_cells
    print(f"Running JAX LAMAP on {n_cells:,} cells of the {height}x{width} grid "
          f"(maxsites={jax_maxsites}, chunk={chunk_cells if chunking else 'none'}), "
          f"{repeats} warm repeat(s) after cold run...")

    def _kernel(xs, fs):
        return batch_fn(xs, fs, steps, site_coords,
                        luts.mins, luts.luts, luts.lens, luts.coeffs,
                        decay_val, max_dist_val)

    if not chunking:
        def _call():
            return np.asarray(_kernel(cell_xys, cell_feats).block_until_ready())
    else:
        # One call materialises an (n_cells, n_sites) float32 distance tensor
        # inside the compiled kernel, which the full island cannot fit. Chunking
        # bounds that at (chunk_cells, n_sites) at the cost of a host transfer
        # per chunk, so it is NOT the same measurement as chunk=0 — every
        # reported number keeps chunk=0.
        def _call():
            out = np.empty(n_cells, dtype=np.float32)
            for start in range(0, n_cells, chunk_cells):
                end = min(start + chunk_cells, n_cells)
                out[start:end] = np.asarray(
                    _kernel(cell_xys[start:end], cell_feats[start:end]),
                    dtype=np.float32)
            return out

    t_start = time.perf_counter()
    surface_flat = _call()
    t_cold = time.perf_counter() - t_start
    print(f"  cold (incl. JIT compilation): {t_cold:.3f} s")

    warm_times = []
    for i in range(repeats):
        t_start = time.perf_counter()
        surface_flat = _call()
        warm_times.append(time.perf_counter() - t_start)
        print(f"  warm run {i+1}/{repeats}: {warm_times[-1]:.3f} s")

    timing = _timing_stats(warm_times, t_cold)
    timing["n_cells_computed"] = int(n_cells)
    timing["n_cells_grid"]     = int(n_grid)
    if land_idx is None:
        surface = np.asarray(surface_flat).reshape(height, width)
    else:
        full = np.full(n_grid, np.nan, dtype=np.float32)
        full[land_idx] = surface_flat
        surface = full.reshape(height, width)
    return surface, timing, t_build


def _timing_stats(warm_times, cold_time=None):
    """Summarise repeated timings; `runtime_seconds` stays the headline (warm mean)."""
    w = np.asarray(warm_times, dtype=float)
    stats = {
        "runtime_seconds": float(w.mean()),
        "runtime_mean": float(w.mean()),
        "runtime_std": float(w.std(ddof=1)) if w.size > 1 else 0.0,
        "runtime_min": float(w.min()),
        "runtime_max": float(w.max()),
        "n_repeats": int(w.size),
        "runs_seconds": [float(t) for t in w],
    }
    if cold_time is not None:
        stats["cold_seconds"] = float(cold_time)
        stats["compile_overhead_seconds"] = float(cold_time - w.mean())
    return stats


def _write_mock_raster(raster_np, output_dir, config_name):
    """Write a generated mock raster to a GeoTIFF and return its path."""
    import rasterio

    os.makedirs(output_dir, exist_ok=True)
    n_bands, height, width = raster_np.shape
    raster_path = f"{output_dir}/{config_name}_multiband.tif"
    profile = {
        'driver': 'GTiff', 'dtype': 'float32', 'nodata': None,
        'width': width, 'height': height, 'count': n_bands,
        'crs': 'EPSG:32636', 'transform': rasterio.Affine.identity(),
    }
    with rasterio.open(raster_path, 'w', **profile) as dst:
        dst.write(raster_np.astype(np.float32))
    print(f"  Mock raster written: {raster_path}")
    return raster_path


def run_jax_lamap_fullrun(knownsite_df, raster_path, output_path, maxsites,
                          weightfun, weight_param, interpolate=False, repeats=1):
    """
    Time a FULL LAMAP run: raster load + LUT/ECDF build + compute + write TIF.

    This is the number the paper's table reports, because it is the only scope
    that is comparable across backends:

      * Numba  — run_benchmark_numba.py times par_lamap_numba(df, raster_path,
                 output_path, save_surface=True), i.e. load + ECDF + compute + write.
      * R      — run_benchmark.R times parLamap(rasterpath, outputpath, ...),
                 which does stack(rasterpath) and writeStart(outputpath) internally
                 (benchmark/R/parlamap.R:65,83). Only knownsitePcdfs() sits outside
                 the timer, and at a few seconds against 78.7 h it is immaterial.
      * JAX    — par_lamap_jax has the same signature and scope as par_lamap_numba.

    The kernel-only timing from run_jax_lamap() is still collected separately; it
    is the right number for sweeps that reuse a compiled function (k-fold, LHS),
    but it is NOT comparable to R's wall clock.
    """
    from pylamap.lamap_jax import par_lamap_jax

    weightfun_arg = None if weightfun == "none" else weightfun
    weightparams_arg = (np.array([weight_param]) if weightfun_arg is not None
                        else np.array([0.5]))

    def _call():
        return par_lamap_jax(
            df=knownsite_df,
            raster_path=raster_path,
            output_path=output_path,
            maxsites=maxsites,
            weightfun=weightfun_arg,
            weightparams=weightparams_arg,
            interpolate=interpolate,
            nosupport=0.0,
            steps_method='std',
            normalization=None,
            save_surface=True,
        )

    print(f"\nFull-run timing (load + LUT build + compute + write), "
          f"{repeats} warm repeat(s) after cold run...")

    t_start = time.perf_counter()
    surface, _profile = _call()
    t_cold = time.perf_counter() - t_start
    print(f"  cold (incl. JIT compilation): {t_cold:.3f} s")

    warm_times = []
    for i in range(repeats):
        t_start = time.perf_counter()
        surface, _profile = _call()
        warm_times.append(time.perf_counter() - t_start)
        print(f"  warm run {i+1}/{repeats}: {warm_times[-1]:.3f} s")

    return surface, _timing_stats(warm_times, t_cold)


# =============================================================================
# Run Numba LAMAP for comparison
# =============================================================================

def run_numba_lamap(raster_np, knownsite_df, maxsites, output_dir, config_name,
                    raster_path=None, interpolate=False):
    """
    Run Numba LAMAP. If raster_path is given (Cyprus), use it directly.
    Otherwise write raster_np to a temp TIF first (mock data).

    Requires numba in the active Python environment. On this machine numba lives
    in the project's .conda env, not in the 'archaeo' env that has JAX.
    Run with:  /path/to/project/.conda/bin/python  to get both.
    """
    import rasterio
    try:
        from pylamap.parlamap import par_lamap_numba
    except ImportError as e:
        raise ImportError(
            f"numba not available ({e}). Install it with "
            "`pip install 'pylamap[numba]'`, or run with --no-numba to "
            "benchmark the JAX backend alone."
        ) from e

    if raster_path is None:
        # Mock data: write to temp TIF
        n_bands, height, width = raster_np.shape
        raster_path = f"{output_dir}/{config_name}_multiband.tif"
        profile = {
            'driver': 'GTiff', 'dtype': 'float32', 'nodata': None,
            'width': width, 'height': height, 'count': n_bands,
            'crs': 'EPSG:32636', 'transform': rasterio.Affine.identity(),
        }
        with rasterio.open(raster_path, 'w', **profile) as dst:
            dst.write(raster_np)

    with rasterio.open(raster_path) as src:
        height, width = src.height, src.width

    output_path = f"{output_dir}/{config_name}_numba.tif"
    nb_maxsites = maxsites if maxsites > 0 else knownsite_df['id'].nunique()

    print(f"Running Numba LAMAP on {height}x{width} = {height*width:,} cells "
          f"(maxsites={nb_maxsites})...")
    t_start = time.perf_counter()
    surface, _ = par_lamap_numba(
        df=knownsite_df,
        raster_path=raster_path,
        output_path=output_path,
        maxsites=nb_maxsites,
        combinations=None,
        weightfun=None,       # no weighting — for correctness comparison with JAX(none)
        weightparams=np.array([0.5]),
        nosupport=0.0,
        interpolate=interpolate,
        partial=True,
        normalization=None,
        steps=None,
        steps_method='std',
        save_surface=True,
    )
    runtime = time.perf_counter() - t_start
    return surface, runtime


# =============================================================================
# Main
# =============================================================================

def _correctness_stats(a, b):
    from scipy.stats import pearsonr, spearmanr
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 2:
        return None
    av, bv = a[mask], b[mask]
    r,   _ = pearsonr(av, bv)
    rho, _ = spearmanr(av, bv)
    mae    = float(np.mean(np.abs(av - bv)))
    rmse   = float(np.sqrt(np.mean((av - bv) ** 2)))
    verdict = ("EXCELLENT" if r >= 0.999 else "VERY GOOD" if r >= 0.99
               else "GOOD" if r >= 0.95 else "POOR")
    return dict(pearson_r=float(r), spearman_rho=float(rho),
                mae=mae, rmse=rmse, verdict=verdict, n_compared=int(mask.sum()))


def main():
    args = parse_args()

    wparams = (args.decay, None)   # max_dist=None → computed per cell
    if args.weightfun == "uniform":
        wparams = (500.0,)

    os.makedirs(args.output, exist_ok=True)

    # --raster-path/--sites-csv: prepared files replace ALL data preparation, the
    # same semantics run_benchmark.R and run_benchmark_numba.py give the flags.
    # Both or neither: half a pair would silently fall back to generated data
    # against a prepared raster.
    if bool(args.raster_path) != bool(args.sites_csv):
        raise ValueError("--raster-path and --sites-csv must be given together")

    # ── Load data ────────────────────────────────────────────────────────────
    if args.raster_path:
        import rasterio
        from pylamap.utils_common import quantize_raster
        interp_str = "interp" if args.interpolate else "floor"
        with rasterio.open(args.raster_path) as src:
            raster_np = quantize_raster(src.read())
        height, width = raster_np.shape[1], raster_np.shape[2]
        # The CSV carries x/y as 0-based pixel coordinates; the rest of this
        # script speaks px/py. Same rename run_benchmark_numba.py does.
        knownsite_df = pd.read_csv(args.sites_csv).rename(columns={'x': 'px', 'y': 'py'})
        raster_path  = args.raster_path
        n_sites      = knownsite_df['id'].nunique()
        config_name  = (args.output_name or
                        f"extern_{height}x{width}_sites{n_sites}"
                        f"_k{args.maxsites}_jax_{args.weightfun}_{interp_str}")
        print(f"Using prepared raster: {raster_path}")
        print(f"Using prepared sites:  {args.sites_csv}")
        print(f"Known sites: {n_sites} unique, {len(knownsite_df)} samples "
              f"(k={args.maxsites} nearest selected per pixel)")
    elif args.data_type == "cyprus":
        data_dir = args.data_dir
        if data_dir is None:
            data_dir = _DEFAULT_DATA_DIR
        interp_str = "interp" if args.interpolate else "floor"
        raster_np, knownsite_df, raster_path = load_cyprus_data(
            data_dir, args.n_sites, args.height, args.width,
            output_dir=args.output, all_sites=args.all_sites, grid=args.grid,
            mask_nodata=args.mask_nodata,
            config_name=f"cyprus_{args.grid}_k{args.maxsites}")
        n_sites = knownsite_df['id'].nunique()
        height, width = raster_np.shape[1], raster_np.shape[2]
        config_name = (args.output_name or
                       f"cyprus_{args.grid}_{height}x{width}_sites{n_sites}"
                       f"_k{args.maxsites}_jax_{args.weightfun}_{interp_str}")
    else:
        # 0 means "mirror Cyprus" so mock and cyprus default to the same shape.
        n_mock = args.n_sites if args.n_sites > 0 else 108
        raster_np, knownsite_df = generate_mock_data(args.height, args.width, n_mock)
        height, width = args.height, args.width
        interp_str = "interp" if args.interpolate else "floor"
        # Name from the count actually generated, not the count requested --
        # generate_mock_data clamps to what the raster can hold.
        config_name = (args.output_name or
                       f"{height}x{width}_sites{knownsite_df['id'].nunique()}"
                       f"_k{args.maxsites}_jax_{args.weightfun}_{interp_str}")
        print(f"Mock data: {knownsite_df['id'].nunique()} sites, {len(knownsite_df)} samples")
        # Materialise the mock raster so the full-run path (which loads from disk,
        # exactly as R and Numba do) works without the external Cyprus dataset.
        # generate_mock_data is seeded (np.random.seed(42)) and is the same
        # generator run_benchmark_numba.py uses, so both backends see identical
        # input and the benchmark is reproducible from a bare checkout.
        raster_path = _write_mock_raster(raster_np, args.output, config_name)

    n_pixels   = height * width
    n_sites    = knownsite_df['id'].nunique()
    maxsites   = args.maxsites if args.maxsites > 0 else n_sites
    json_path  = f"{args.output}/{config_name}_result.json"

    print("=" * 60)
    print("JAX LAMAP Benchmark")
    print("=" * 60)
    data_tag = "extern" if args.raster_path else args.data_type
    print(f"  Data:      {data_tag}"
          + (f" (grid={args.grid})" if data_tag == "cyprus" else ""))
    print(f"  Raster:    {height}x{width} = {n_pixels:,} pixels")
    print(f"  Sites:     {n_sites} ({len(knownsite_df)} samples)")
    print(f"  k (per cell): {maxsites}")
    print(f"  Weightfun:   {args.weightfun}")
    print(f"  Interpolate: {args.interpolate}")
    print(f"  Backend:     {jax.default_backend()}")
    print("=" * 60)

    # ── JAX run (with requested weightfun) ───────────────────────────────────
    surface_jax, jax_timing, t_build = run_jax_lamap(
        raster_np, knownsite_df, maxsites, args.weightfun, wparams,
        interpolate=args.interpolate, repeats=args.repeats,
        chunk_cells=args.chunk_cells, mask_nodata=args.mask_nodata)
    t_jax = jax_timing["runtime_seconds"]

    # Denominators are the cells actually computed, not the grid: with masking
    # on, the sea cells are NaN and were never run, so dividing by height*width
    # would understate throughput and misreport the non-zero fraction.
    n_computed  = jax_timing["n_cells_computed"]
    valid_jax   = surface_jax[np.isfinite(surface_jax)]
    nonzero_jax = valid_jax[valid_jax > 0]

    print(f"\nJAX results:")
    print(f"  Runtime:    {t_jax:.3f} +/- {jax_timing['runtime_std']:.3f} s "
          f"over {jax_timing['n_repeats']} warm run(s)  ({n_computed/t_jax:.0f} px/s)")
    print(f"  Cold run:   {jax_timing['cold_seconds']:.3f} s "
          f"(JIT overhead {jax_timing['compile_overhead_seconds']:.3f} s)")
    print(f"  Non-zero:   {len(nonzero_jax):,} / {n_computed:,} computed "
          f"({100*len(nonzero_jax)/n_computed:.1f}%)")
    print(f"  Min/Max:    {valid_jax.min():.6f} / {valid_jax.max():.6f}")

    result = {
        "config": config_name,
        "data_type": data_tag,
        "grid": args.grid if data_tag == "cyprus" else None,
        "height": height, "width": width, "total_pixels": n_pixels,
        "n_sites": n_sites, "maxsites": maxsites,
        "chunk_cells": args.chunk_cells,
        "mask_nodata": args.mask_nodata,
        "n_site_samples": int(len(knownsite_df)),
        "weightfun": args.weightfun,
        "interpolate": args.interpolate,
        "jax_backend": jax.default_backend(),
        "jax": {
            **jax_timing,
            "lut_build_seconds": t_build,
            "pixels_per_second": n_computed / t_jax,
            "surface_min": float(np.nanmin(surface_jax)),
            "surface_max": float(np.nanmax(surface_jax)),
            "nonzero_pixels": int(len(nonzero_jax)),
            "nonzero_pct": 100 * float(len(nonzero_jax)) / n_computed,
        },
        "timestamp": datetime.now().isoformat(),
    }

    # ── Full-run timing (the scope comparable to R and Numba) ────────────────
    if args.full_run:
        if raster_path is None:
            print("\n[skip] --full-run needs a real raster on disk (use --data-type cyprus)")
        else:
            fullrun_out = f"{args.output}/{config_name}_jax_fullrun.tif"
            surface_fr, fullrun_timing = run_jax_lamap_fullrun(
                knownsite_df, raster_path, fullrun_out, maxsites,
                args.weightfun, args.decay,
                interpolate=args.interpolate, repeats=args.repeats)

            t_fr = fullrun_timing["runtime_mean"]
            print(f"\nJAX full-run results (load + LUT + compute + write):")
            print(f"  Runtime:    {t_fr:.3f} +/- {fullrun_timing['runtime_std']:.3f} s "
                  f"over {fullrun_timing['n_repeats']} warm run(s)")
            print(f"  Cold run:   {fullrun_timing['cold_seconds']:.3f} s "
                  f"(overhead {fullrun_timing['compile_overhead_seconds']:.3f} s)")
            print(f"  Kernel-only was {jax_timing['runtime_mean']:.3f} s "
                  f"({t_fr / max(jax_timing['runtime_mean'], 1e-9):.1f}x less than full run)")

            result["jax_fullrun"] = {
                **fullrun_timing,
                "scope": "raster load + LUT/ECDF build + compute + write TIF",
                "output_path": fullrun_out,
            }

    # ── Numba comparison (weightfun=None for apples-to-apples correctness) ───
    if not args.no_numba:
        print()
        try:
            surface_nb, t_nb = run_numba_lamap(
                raster_np, knownsite_df, maxsites, args.output, config_name,
                raster_path=raster_path, interpolate=args.interpolate)

            print(f"\nNumba results (weightfun=None):")
            print(f"  Runtime:    {t_nb:.3f} s  ({n_pixels/t_nb:.0f} px/s)")
            print(f"  Non-zero:   {int((surface_nb > 0).sum()):,} / {n_pixels:,}")

            # Correctness: compare JAX(none) vs Numba(none)
            print("\nRunning JAX with weightfun=None for correctness comparison...")
            surface_jax_none, _, _ = run_jax_lamap(
                raster_np, knownsite_df, maxsites, "none", (0.5, None))

            stats = _correctness_stats(surface_jax_none, surface_nb)
            if stats:
                print(f"\nCorrectness (JAX vs Numba, both weightfun=None):")
                print(f"  Pearson r:  {stats['pearson_r']:.6f}")
                print(f"  Spearman ρ: {stats['spearman_rho']:.6f}")
                print(f"  MAE:        {stats['mae']:.6e}")
                print(f"  RMSE:       {stats['rmse']:.6e}")
                print(f"  Verdict:    {stats['verdict']}")
                print(f"  n pixels:   {stats['n_compared']:,}")

            speedup = t_nb / t_jax
            print(f"\nSpeedup (JAX vs Numba): {speedup:.2f}x")

            result["numba"] = {
                "runtime_seconds": t_nb,
                "pixels_per_second": n_pixels / t_nb,
            }
            result["correctness"] = stats
            result["speedup_jax_vs_numba"] = float(speedup)

        except Exception as e:
            import traceback
            print(f"Numba comparison failed: {e}")
            traceback.print_exc()
            result["numba_error"] = str(e)

    with open(json_path, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"\nResults saved: {json_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
