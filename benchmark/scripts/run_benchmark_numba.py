#!/usr/bin/env python3
#
# Numba LAMAP Benchmark Script
#
# Self-contained Numba benchmark for LAMAP performance evaluation.
# Uses pylamap infrastructure (LAMAPDataLoader, par_lamap_numba).
#
# Usage:
#   python scripts/run_benchmark_numba.py [OPTIONS]
#
# Options:
#   --height N            Raster height in pixels (default: 100)
#   --width N             Raster width in pixels (default: 100)
#   --maxsites N          Maximum number of sites (default: 10)
#   --workers N           Number of Numba workers (default: 4)
#   --data-type TYPE      Data type: "mock" or "cyprus" (default: mock)
#   --output DIR          Output directory (default: results/benchmark)
#   --rows START END      Process rows START to END (default: all)
#   --raster-path PATH    Use this prepared raster TIF (bypasses data loading)
#   --sites-csv PATH      Use this prepared sites CSV (bypasses data loading)
#
# Examples:
#   python scripts/run_benchmark_numba.py --height 100 --width 100 --maxsites 10 --workers 4
#   python scripts/run_benchmark_numba.py --data-type cyprus --height 500 --width 500 --maxsites 15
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
import psutil
import rasterio
from scipy.ndimage import gaussian_filter

# Add project root to path
PROJECT_DIR = Path(__file__).parent.parent.parent
# src layout: pylamap lives in src/, so add both (root for benchmark helpers,
# src/ so `import pylamap` works from a plain checkout without pip install).
sys.path.insert(0, str(PROJECT_DIR / "src"))
sys.path.insert(0, str(PROJECT_DIR))

from pylamap.parlamap import par_lamap_numba

# Without --data-dir: $PYLAMAP_DATA_DIR, else the repository's data/cyprus.
_DEFAULT_DATA_DIR = os.environ.get("PYLAMAP_DATA_DIR", str(PROJECT_DIR / "data" / "cyprus"))

# Which Cyprus grid to read, as (feature raster, label subdirectory) relative
# to the data dir. Must stay in step with run_benchmark_jax.py's copy so the
# two backends benchmark the same cells. Feature names and band count are read
# from whichever raster is selected.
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
from pylamap.dataset import LAMAPDataLoader


def parse_args():
    parser = argparse.ArgumentParser(description="Python LAMAP Benchmark")
    parser.add_argument("--height", type=int, default=100, help="Raster height in pixels")
    parser.add_argument("--width", type=int, default=100, help="Raster width in pixels")
    parser.add_argument("--maxsites", type=int, default=10,
                        help="Neighbourhood size k: how many nearest sites each cell "
                             "selects, from ALL loaded sites. This is the algorithm's k.")
    parser.add_argument("--n-sites", type=int, default=0,
                        help="How many sites to LOAD (cyprus) or GENERATE (mock). "
                             "0 = every available site (cyprus) / 108, mirroring "
                             "Cyprus (mock). Data-size knob only, never k.")
    parser.add_argument("--all-sites", action="store_true",
                        help="Treat a crop as a TILE of the full island: keep every "
                             "site and shift its coordinates by the window origin, so "
                             "cell-to-site distances match the full run. Without it a "
                             "crop keeps only the sites inside it (3 of 108 at 300x300), "
                             "which cannot support large k.")
    parser.add_argument("--no-mask-nodata", dest="mask_nodata",
                        action="store_false", default=True,
                        help="Keep nodata cells and site samples. The default is "
                             "to mask them: NASADEM encodes sea as -32768 while "
                             "the file declares -9999, so unmasked runs compute "
                             "probabilities for sea AND let the sentinel stretch "
                             "the dem support, inflating its integration window "
                             "~24x until elevation stops discriminating. Off only "
                             "for reproducing pre-masking numbers.")
    parser.add_argument("--workers", type=int, default=4, help="Number of Numba workers")
    parser.add_argument("--data-type", type=str, default="mock", choices=["mock", "cyprus"],
                        help="Data type: mock or cyprus")
    parser.add_argument("--output", type=str, default="results/benchmark",
                        help="Output directory")
    parser.add_argument("--rows", type=int, nargs=2, default=None,
                        help="Process rows START END (e.g., --rows 1 100)")
    parser.add_argument("--interpolate", action="store_true", default=False,
                        help="Use Hyman spline interpolation (default: floor-based)")
    parser.add_argument("--weightfun", type=str, default="none",
                        choices=["none", "uniform", "exponential"],
                        help="Distance weighting function (default: none)")
    parser.add_argument("--weight-param", type=float, default=1.0,
                        help="Weight parameter lambda for exponential decay (default: 1.0)")
    parser.add_argument("--steps-scalar", type=float, default=1.0,
                        help="Multiply computed std steps by this scalar (default: 1.0)")
    parser.add_argument("--normalization", type=str, default="none",
                        choices=["none", "minmax"],
                        help="Feature normalization (default: none)")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Root directory of Cyprus data (auto-detected if omitted)")
    parser.add_argument("--grid", type=str, default="bottom_left",
                        choices=sorted(_CYPRUS_GRIDS),
                        help="Which Cyprus grid to read. Feature names and band "
                             "count come from the raster, so grids may differ "
                             "in how many bands they carry (default: bottom_left)")
    parser.add_argument("--repeats", type=int, default=1,
                        help="Number of warm timed runs (after the cold/JIT run)")
    parser.add_argument("--force", action="store_true", default=False,
                        help="Rerun even if a result JSON for this config already exists")
    parser.add_argument("--pca", type=int, default=0,
                        help="Number of PCA components, 0 = disabled (default: 0)")
    parser.add_argument("--raster-path", type=str, default=None,
                        help="Use this prepared multiband TIF instead of generating "
                             "or loading data. Must be given together with "
                             "--sites-csv; the pair bypasses all data preparation, "
                             "exactly as run_benchmark.R's flags of the same name do.")
    parser.add_argument("--sites-csv", type=str, default=None,
                        help="Use this prepared sites CSV (columns id,x,y then one "
                             "column per raster band, in band order). x/y are 0-based "
                             "pixel coordinates and are renamed to px/py on read. "
                             "Must be given together with --raster-path.")
    parser.add_argument("--output-name", type=str, default=None,
                        help="Override the generated config name used for output "
                             "filenames (mirrors run_benchmark.R's --output-name)")
    return parser.parse_args()


def mock_site_capacity(height, width):
    """How many mock sites a raster of this size can hold.

    run_benchmark.R samples site coordinates without replacement, so this is a
    hard ceiling there; applied here too so the harnesses agree.
    """
    margin = max(5, min(height, width) // 10)
    return min(height - 2 * margin, width - 2 * margin) + 1


def generate_mock_data(height, width, n_sites_load):
    """Generate mock raster data and n_sites_load known sites (site COUNT, not k)."""
    print("Generating mock raster data...")

    np.random.seed(42)
    n_bands = 5

    # For very small rasters, use smaller smoothing kernel
    sigma = min(10.0, max(height, width) / 10.0)

    # Generate smoothed random data
    mock_raster = np.zeros((n_bands, height, width), dtype=np.float32)

    for i in range(n_bands):
        noise = np.random.randn(height, width).astype(np.float32)
        smoothed = gaussian_filter(noise, sigma=sigma)

        # Normalize to [0, 100]
        min_val = smoothed.min()
        max_val = smoothed.max()
        if max_val > min_val:
            normalized = (smoothed - min_val) / (max_val - min_val)
        else:
            normalized = np.zeros_like(smoothed)

        mock_raster[i] = np.round(normalized * 100).astype(np.float32)

    # Create mock known sites - ensure they're within bounds
    n_sites = n_sites_load
    margin = max(5, min(height, width) // 10)  # Ensure margin isn't too large for small rasters

    # Same clamp as run_benchmark.R's mock branch (which samples without
    # replacement), so all three harnesses agree on the site count.
    max_positions = min(height - 2 * margin, width - 2 * margin) + 1
    if n_sites > max_positions:
        print(f"  WARNING: {n_sites} sites requested but a {height}x{width} mock "
              f"raster fits only {max_positions}; clamping")
        n_sites = max_positions

    site_y = np.random.randint(margin, height - margin, n_sites)
    site_x = np.random.randint(margin, width - margin, n_sites)

    knownsite_list = []
    site_id = 1

    for sy, sx in zip(site_y, site_x):
        # Radius proportional to raster size
        radius = max(5, min(height, width) // 5)
        for _ in range(40):
            dy = np.random.randint(-radius, radius + 1)
            dx = np.random.randint(-radius, radius + 1)
            py = max(0, min(height - 1, sy + dy))
            px = max(0, min(width - 1, sx + dx))

            values = mock_raster[:, py, px]

            df_row = {
                'id': float(site_id),
                'px': float(px),  # 0-based pixel coordinates
                'py': float(py),
                'dem': float(values[0]),
                'aspect': float(values[1]),
                'slope': float(values[2]),
                'curvature': float(values[3]),
                'water': float(values[4])
            }
            knownsite_list.append(df_row)
        site_id += 1

    knownsite_df = pd.DataFrame(knownsite_list)

    return mock_raster, knownsite_df


def save_mock_raster(mock_raster, height, width, output_dir, config_name):
    """Save mock raster to GeoTIFF file."""
    n_bands = mock_raster.shape[0]
    subset_raster_path = f"{output_dir}/{config_name}_multiband.tif"

    profile = {
        'driver': 'GTiff',
        'dtype': 'float32',
        'nodata': None,
        'width': width,
        'height': height,
        'count': n_bands,
        'crs': 'EPSG:32636',
        'transform': rasterio.Affine.identity()
    }

    with rasterio.open(subset_raster_path, 'w', **profile) as dst:
        dst.write(mock_raster)

    return subset_raster_path


def load_cyprus_data(height, width, n_sites_load, output_dir, config_name, data_dir=None,
                     all_sites=False, mask_nodata=True, grid="bottom_left"):
    """Load and subset Cyprus data from top-right corner (where sites are).

    n_sites_load is a site COUNT (0 = all). The neighbourhood size k is passed
    separately to par_lamap_numba as maxsites; see the FIX note below.

    all_sites treats the crop as a TILE of the full island rather than a
    standalone region: sites are read from the full raster and their
    coordinates shifted by the same window origin as the cells, so every
    cell-to-site distance is the one the full run computes. Cropping normally
    also drops the sites outside the window -- a 300x300 window keeps 3 of 108,
    which cannot support k=25 and would make the neighbourhood selection
    vacuous. The tile's surface is bit-identical to the full surface on that
    window, so per-cell timings extrapolate.
    """
    if data_dir is None:
        data_dir = _DEFAULT_DATA_DIR
    raster_rel, label_subdir = _CYPRUS_GRIDS[grid]
    raster_path = os.path.normpath(f"{data_dir}/{raster_rel}")
    label_path = f"{data_dir}/labels/{label_subdir}/bronze_age_labels_radius=295_with_ids.tif"

    with rasterio.open(raster_path) as src:
        full_height, full_width = src.height, src.width

    # For small subsets, use top-right corner (where most Bronze Age sites are)
    if height < full_height or width < full_width:
        print(f"Creating {height}x{width} subset from Cyprus data (top-right corner)...")

        # Top-right corner: col_offset = full_width - width, row_offset = 0
        col_offset = full_width - width
        row_offset = 0

        window = rasterio.windows.Window(col_offset, row_offset, width, height)

        # Crop and ROUND raster (critical for R compatibility)
        with rasterio.open(raster_path) as src:
            profile = src.profile.copy()
            profile.update(height=height, width=width)
            data = src.read(window=window).astype(np.float64)

            # ROUND the data to integers (critical for R densdf compatibility)
            data_rounded = np.round(data)

            subset_raster_path = f"{output_dir}/{config_name}_multiband.tif"
            with rasterio.open(subset_raster_path, 'w', **profile) as dst:
                dst.write(data_rounded)
                # profile carries no band descriptions, and the loader takes
                # its feature names from them.
                dst.descriptions = src.descriptions

        # Crop labels
        with rasterio.open(label_path) as src:
            profile = src.profile.copy()
            profile.update(height=height, width=width)
            label_data = src.read(window=window)

            subset_label_path = f"{output_dir}/{config_name}_labels.tif"
            with rasterio.open(subset_label_path, 'w', **profile) as dst:
                dst.write(label_data)

        print(f"  Cropped from top-right corner: col_offset={col_offset}, row_offset={row_offset}")
        print(f"  Data rounded to integers for R compatibility")
    else:
        subset_raster_path = raster_path
        subset_label_path = label_path
        col_offset = row_offset = 0
        print("Using full Cyprus raster")

    # Sites come from the full raster in tile mode, then shift into the window's
    # frame; otherwise from the crop, which keeps only the sites inside it.
    tile_mode = all_sites and subset_raster_path != raster_path
    site_feature_path = raster_path if tile_mode else subset_raster_path
    site_label_path   = label_path  if tile_mode else subset_label_path

    # Load known sites using LAMAPDataLoader
    # features=None: names and count come from the raster's own band
    # descriptions, so a 5-band, 7-band or single-band DEM stack all load.
    dataset = LAMAPDataLoader(
        features=None,
        feature_path=site_feature_path,
        label_path=site_label_path,
        meta_patches_path=None,
        period='bronze_age',
        dataset='DEM',
        kfold=5,
        use_pca=False,
        pca_components=3,
        normalization=None,
    )

    knownsite_df = dataset.load_data('full')
    print(f"Loaded {len(knownsite_df)} known site samples")

    if mask_nodata:
        # Same rule as run_benchmark_jax.py and run_benchmark.R: a site sample
        # on a nodata cell is not an observation of that site's environment,
        # and the -32768 sea sentinel would otherwise stretch the dem support
        # ~24x and flatten elevation for every land cell too.
        from pylamap.utils_common import drop_nodata_samples, feature_columns
        knownsite_df, n_dropped = drop_nodata_samples(
            knownsite_df, feature_columns(knownsite_df))
        print(f"  Dropped {n_dropped} site samples on nodata "
              f"({100 * n_dropped / (len(knownsite_df) + n_dropped):.2f}%)")

    if tile_mode:
        knownsite_df = knownsite_df.copy()
        knownsite_df['px'] -= col_offset
        knownsite_df['py'] -= row_offset
        inside = (knownsite_df['px'].between(0, width - 1) &
                  knownsite_df['py'].between(0, height - 1))
        print(f"  Tile mode: kept all {knownsite_df['id'].nunique()} sites "
              f"({knownsite_df[inside]['id'].nunique()} inside the window)")

    # Verify we have sites
    if len(knownsite_df) == 0:
        raise ValueError(f"No sites found in subset! Try a larger region or different location.")

    # Subsetting is opt-in via --n-sites; --maxsites is k and never subsets.
    # Sorted to match run_benchmark.R's sort(unique(ids))[1:n].
    unique_sites = np.sort(knownsite_df['id'].unique())
    if n_sites_load > 0 and len(unique_sites) > n_sites_load:
        selected_sites = unique_sites[:n_sites_load]
        knownsite_df = knownsite_df[knownsite_df['id'].isin(selected_sites)]
        print(f"Subset to {knownsite_df['id'].nunique()} sites (--n-sites={n_sites_load})")

    print(f"Using {knownsite_df['id'].nunique()} unique sites, {len(knownsite_df)} samples")

    # No renaming needed - pylamap expects px, py column names

    return subset_raster_path, knownsite_df


def main():
    args = parse_args()

    # Validate constraint
    if args.normalization == "minmax" and not args.interpolate:
        raise ValueError("--normalization minmax requires --interpolate: minmax produces floats "
                         "which break integer exact-match ECDF lookup")

    # --raster-path/--sites-csv: prepared files replace ALL data preparation, the
    # same semantics run_benchmark.R gives the flags. Both or neither: half a
    # pair would silently fall back to generated data against a prepared raster.
    if bool(args.raster_path) != bool(args.sites_csv):
        raise ValueError("--raster-path and --sites-csv must be given together")
    external = bool(args.raster_path)

    # Configuration
    interp_str = "interp" if args.interpolate else "floor"
    if external:
        # Shape and site count come from the files, not from the flags, so the
        # config name and the JSON describe what actually ran. Writing them back
        # onto args keeps every downstream use (prints, throughput, JSON)
        # unchanged.
        with rasterio.open(args.raster_path) as src:
            args.height, args.width = src.height, src.width
        knownsite_df = pd.read_csv(args.sites_csv).rename(columns={'x': 'px', 'y': 'py'})
        n_sites_load = int(knownsite_df['id'].nunique())
        data_tag     = "extern"
    else:
        # 0 means "mirror Cyprus" so mock and cyprus default to the same shape.
        n_sites_load = args.n_sites if args.n_sites > 0 else (108 if args.data_type == "mock" else 0)
        if args.data_type == "mock":
            # Clamp before naming so the filename records what is actually generated.
            n_sites_load = min(n_sites_load, mock_site_capacity(args.height, args.width))
        data_tag = args.data_type
    sites_tag = n_sites_load if n_sites_load > 0 else "all"
    config_name = (f"{args.height}x{args.width}_sites{sites_tag}_k{args.maxsites}"
                   f"_workers{args.workers}"
                   f"_{data_tag}_{interp_str}_wf{args.weightfun}"
                   f"_sc{args.steps_scalar:.2f}_nm{args.normalization}_pca{args.pca}")
    if args.output_name:
        config_name = args.output_name

    print("=" * 50)
    print("Python LAMAP Benchmark")
    print("=" * 50)
    print(f"Configuration: {config_name}")
    print(f"  Raster size:   {args.height}x{args.width}")
    print(f"  Sites loaded:  {sites_tag}")
    print(f"  k (per cell):  {args.maxsites}")
    print(f"  Num workers:   {args.workers}")
    print(f"  Data type:     {data_tag}")
    print(f"  Interpolate:   {args.interpolate}")
    print(f"  Weightfun:     {args.weightfun}")
    print(f"  Weight param:  {args.weight_param}")
    print(f"  Steps scalar:  {args.steps_scalar}")
    print(f"  Normalization: {args.normalization}")
    print(f"  PCA:           {args.pca}")
    if args.rows:
        print(f"  Rows: {args.rows[0]}-{args.rows[1]}")
    print("=" * 50)
    print()

    # Create output directory
    os.makedirs(args.output, exist_ok=True)

    # Output paths
    output_path = f"{args.output}/{config_name}_python.tif"
    json_path = f"{args.output}/{config_name}_python_result.json"

    # Check for existing results
    if os.path.exists(json_path) and not args.force:
        print(f"RESULT: Task ({config_name}) - SKIPPED (already exists; use --force to rerun)")
        return

    # Prepare data
    if external:
        # knownsite_df was already read above (it fixes the site count in the
        # config name); nothing here to generate or crop.
        subset_raster_path = args.raster_path
        print(f"Using prepared raster: {subset_raster_path}")
        print(f"Using prepared sites:  {args.sites_csv}")
        print(f"Known sites: {n_sites_load} unique, {len(knownsite_df)} samples "
              f"(k={args.maxsites} nearest selected per pixel)")

    elif args.data_type == "mock":
        mock_raster, knownsite_df = generate_mock_data(args.height, args.width, n_sites_load)
        subset_raster_path = save_mock_raster(mock_raster, args.height, args.width, args.output, config_name)
        print(f"Mock raster saved: {subset_raster_path}")
        print(f"Known sites: {knownsite_df['id'].nunique()} unique, {len(knownsite_df)} samples")

    elif args.data_type == "cyprus":
        subset_raster_path, knownsite_df = load_cyprus_data(
            args.height, args.width, n_sites_load, args.output, config_name,
            data_dir=args.data_dir, all_sites=args.all_sites,
            mask_nodata=args.mask_nodata, grid=args.grid
        )

    else:
        print(f"Unknown data_type: {args.data_type}")
        return

    print()

    # Set OMP_NUM_THREADS for Numba
    os.environ['OMP_NUM_THREADS'] = str(args.workers)

    # Track memory
    process = psutil.Process()
    mem_before = process.memory_info().rss / 1024**2

    # Run LAMAP
    print(f"Starting LAMAP computation with {args.workers} workers...")

    # Handle row subset
    if args.rows:
        # For row subset, we need to handle this differently
        # For now, just run on full raster
        pass

    # Resolve weightfun and weightparams
    weightfun_py = None if args.weightfun == "none" else args.weightfun
    weightparams_py = np.array([args.weight_param]) if weightfun_py is not None else np.array([0.5])

    # Resolve normalization: "none" -> None, "minmax" -> "minmax"
    normalization_py = None if args.normalization == "none" else args.normalization

    # Resolve PCA: 0 -> None
    pca_py = args.pca if args.pca > 0 else None

    def _call():
        return par_lamap_numba(
            df=knownsite_df,
            raster_path=subset_raster_path,
            output_path=output_path,
            maxsites=args.maxsites,
            combinations=None,
            weightfun=weightfun_py,
            weightparams=weightparams_py,
            nosupport=0.0,
            interpolate=args.interpolate,
            partial=True,
            normalization=normalization_py,
            steps=None,
            steps_method='std',
            steps_scalar=args.steps_scalar,
            pca=pca_py,
            save_surface=True,
        )

    # The first call is cold: it includes Numba JIT compilation.
    start_time = time.perf_counter()
    surface, profile = _call()
    t_cold = time.perf_counter() - start_time
    print(f"  cold (incl. JIT compilation): {t_cold:.2f} s")

    warm_times = []
    for i in range(args.repeats):
        start_time = time.perf_counter()
        surface, profile = _call()
        warm_times.append(time.perf_counter() - start_time)
        print(f"  warm run {i+1}/{args.repeats}: {warm_times[-1]:.2f} s")

    warm = np.asarray(warm_times, dtype=float)
    timing = {
        "runtime_seconds": float(warm.mean()),
        "runtime_mean": float(warm.mean()),
        "runtime_std": float(warm.std(ddof=1)) if warm.size > 1 else 0.0,
        "runtime_min": float(warm.min()),
        "runtime_max": float(warm.max()),
        "n_repeats": int(warm.size),
        "runs_seconds": [float(t) for t in warm],
        "cold_seconds": float(t_cold),
        "compile_overhead_seconds": float(t_cold - warm.mean()),
    }
    runtime = timing["runtime_seconds"]

    # Track memory
    mem_after = process.memory_info().rss / 1024**2
    peak_mem = max(mem_before, mem_after)

    # Compute statistics
    flat = surface.flatten()
    valid = flat[np.isfinite(flat)]
    nonzero = valid[valid > 0]

    print(f"\nOutput statistics:")
    print(f"  Shape:        {surface.shape}")
    print(f"  Valid pixels: {len(valid)}")
    print(f"  Non-zero:     {len(nonzero)} ({100*len(nonzero)/max(len(valid),1):.2f}%)")
    print(f"  Min/Max:      {valid.min():.6f} / {valid.max():.6f}")
    print(f"  Runtime:      {runtime:.2f} +/- {timing['runtime_std']:.2f} sec "
          f"over {timing['n_repeats']} warm run(s)")
    print(f"  Cold run:     {timing['cold_seconds']:.2f} sec "
          f"(JIT overhead {timing['compile_overhead_seconds']:.2f} sec)")
    print(f"  Memory:       {peak_mem:.1f} MB")
    print(f"  Throughput:   {(args.height * args.width) / runtime:.0f} pixels/sec")
    print(f"  Saved:        {output_path}")
    print()

    # Save results to JSON
    result = {
        "config": config_name,
        "data_type": data_tag,
        "height": args.height,
        "width": args.width,
        "total_pixels": args.height * args.width,
        "maxsites": args.maxsites,
        "unique_sites": int(knownsite_df['id'].nunique()) if 'id' in knownsite_df else args.maxsites,
        "samples": len(knownsite_df) if knownsite_df is not None else args.maxsites * 40,
        "workers": args.workers,
        "interpolate": args.interpolate,
        "weightfun": args.weightfun,
        "weight_param": args.weight_param,
        "steps_scalar": args.steps_scalar,
        "normalization": args.normalization,
        "pca_components": args.pca,
        **timing,
        "peak_memory_mb": peak_mem,
        "pixels_per_second": (args.height * args.width) / runtime,
        "surface_min": float(np.nanmin(surface)),
        "surface_max": float(np.nanmax(surface)),
        "valid_pixels": int(len(valid)),
        "nonzero_pixels": int(len(nonzero)),
        "nonzero_pct": 100 * float(len(nonzero)) / max(len(valid), 1),
        "output_path": output_path,
        "timestamp": datetime.now().isoformat(),
    }

    with open(json_path, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"Results saved: {json_path}")
    print()
    print("=" * 50)
    print("Benchmark Complete")
    print("=" * 50)


if __name__ == "__main__":
    main()
