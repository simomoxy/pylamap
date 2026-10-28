#!/usr/bin/env python3
#
# Shared mock dataset generator
#
# ONE source of truth for the synthetic LAMAP fixture. Every backend reads the
# files this writes; none of them generates data of its own.
#
# Why this exists: each harness used to generate its own mock raster in its own
# language. run_benchmark_jax.py and run_benchmark_numba.py share a generator
# (np.random.seed(42), randn + scipy gaussian_filter) and so agree bit for bit,
# but run_benchmark.R has a separate one (set.seed(42), rnorm + a hand-rolled
# 5-iteration box blur, site coordinates drawn with sample() rather than
# randint). The two are not the same distribution, let alone the same numbers,
# so "mock" could never validate R against Python. Writing the dataset once and
# feeding all three backends via --raster-path/--sites-csv removes the
# asymmetry: R has accepted those flags for a while, and the two Python
# harnesses now do too.
#
# Usage:
#   python benchmark/scripts/make_mock_dataset.py [OPTIONS]
#
# Options:
#   --height N     Raster height in pixels (default: 100)
#   --width N      Raster width in pixels (default: 100)
#   --n-sites N    How many sites to GENERATE (default: 20). This is a
#                  data-size knob, NOT the neighbourhood size k -- k is
#                  --maxsites on the benchmark harnesses and selects that many
#                  nearest sites per cell out of these. Keep this comfortably
#                  larger than any k you intend to test, or the k-nearest
#                  selection is vacuous and nothing about it gets compared.
#   --output DIR   Output directory (default: benchmark/results/mock_fixture)
#   --name NAME    Basename prefix (default: mock_{height}x{width}_s{n_sites})
#   --seed N       RNG seed (default: 42)
#
# Writes:
#   {output}/{name}.tif        5-band GeoTIFF, integer-valued in [0, 100]
#   {output}/{name}_sites.csv  id,x,y,dem,aspect,slope,curvature,water
#
# The CSV is the format run_benchmark.R's --sites-csv branch expects: leading
# id/x/y columns followed by one column per raster band in band order (see
# knownsitePcdfs() in benchmark/R/utils.R, which drops columns 1:3 and treats
# the rest as variables). x/y are 0-based pixel coordinates (x = column,
# y = row), the same convention run_lhs_equivalence.py writes; the Python
# harnesses read the same file and rename x/y to px/py.
# ------------------------------------------------------------------------------

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import gaussian_filter

PROJECT_DIR = Path(__file__).parent.parent.parent

FEATURE_COLS = ['dem', 'aspect', 'slope', 'curvature', 'water']
N_BANDS      = len(FEATURE_COLS)
SAMPLES_PER_SITE = 40    # pixels drawn around each site centre


def parse_args():
    parser = argparse.ArgumentParser(description="Generate the shared mock LAMAP dataset")
    parser.add_argument("--height",  type=int, default=100)
    parser.add_argument("--width",   type=int, default=100)
    parser.add_argument("--n-sites", type=int, default=20,
                        help="How many sites to GENERATE. Data-size knob only; "
                             "never the neighbourhood size k (--maxsites).")
    parser.add_argument("--output",  type=str,
                        default=str(PROJECT_DIR / "benchmark" / "results" / "mock_fixture"))
    parser.add_argument("--name",    type=str, default=None,
                        help="Basename prefix (default: mock_{h}x{w}_s{n})")
    parser.add_argument("--seed",    type=int, default=42)
    return parser.parse_args()


def site_capacity(height, width):
    """How many sites a raster of this size can hold.

    Site centres are drawn without replacement on each axis, so this is a hard
    ceiling. Same rule as mock_site_capacity() in run_benchmark_numba.py and
    mock_site_capacity() in run_benchmark.R, which keeps fixture sizes
    interchangeable with the harnesses' own mock branches.
    """
    margin = max(5, min(height, width) // 10)
    return min(height - 2 * margin, width - 2 * margin) + 1


def generate(height, width, n_sites, seed=42):
    """Build the mock raster and site table.

    Returns (raster (N_BANDS, height, width) float32, sites DataFrame).

    The raster is the same construction the Python harnesses' generate_mock_data
    uses -- Gaussian noise, a Gaussian blur whose sigma scales with the raster,
    rescaled to [0, 100] and rounded -- so the value range and band structure
    are unchanged. Only the site centres differ: they are drawn WITHOUT
    replacement here, where generate_mock_data used np.random.randint and could
    place two sites on one pixel. Coincident sites carry identical centroids,
    and the k-nearest tie between them is then broken by sort order, which R and
    Python do not resolve the same way -- an artefact of the fixture rather than
    of the algorithm, so it is designed out.
    """
    rng = np.random.default_rng(seed)

    sigma  = min(10.0, max(height, width) / 10.0)
    raster = np.zeros((N_BANDS, height, width), dtype=np.float32)
    for i in range(N_BANDS):
        noise    = rng.standard_normal((height, width)).astype(np.float32)
        smoothed = gaussian_filter(noise, sigma=sigma)
        lo, hi   = smoothed.min(), smoothed.max()
        normalized = ((smoothed - lo) / (hi - lo) if hi > lo
                      else np.zeros_like(smoothed))
        raster[i] = np.round(normalized * 100).astype(np.float32)

    margin   = max(5, min(height, width) // 10)
    capacity = site_capacity(height, width)
    if n_sites > capacity:
        print(f"  WARNING: {n_sites} sites requested but a {height}x{width} raster "
              f"fits only {capacity}; clamping")
        n_sites = capacity

    # One distinct coordinate per axis, so no two centres coincide.
    site_y = rng.choice(np.arange(margin, height - margin), n_sites, replace=False)
    site_x = rng.choice(np.arange(margin, width  - margin), n_sites, replace=False)

    radius = max(5, min(height, width) // 5)
    rows   = []
    for site_id, (sy, sx) in enumerate(zip(site_y, site_x), start=1):
        for _ in range(SAMPLES_PER_SITE):
            py = int(np.clip(sy + rng.integers(-radius, radius + 1), 0, height - 1))
            px = int(np.clip(sx + rng.integers(-radius, radius + 1), 0, width  - 1))
            values = raster[:, py, px]
            rows.append({
                'id': float(site_id),
                'x':  float(px),          # 0-based column index
                'y':  float(py),          # 0-based row index
                **{col: float(v) for col, v in zip(FEATURE_COLS, values)},
            })

    return raster, pd.DataFrame(rows, columns=['id', 'x', 'y'] + FEATURE_COLS)


def write_raster(raster, path):
    """Write the 5-band GeoTIFF the three backends read.

    The transform gives 1 m pixels over extent (0, width) x (0, height), which is
    the extent run_benchmark.R's own mock branch assigns. It is cosmetic for the
    computation -- parlamap.R indexes cells with rowColFromCell() and the Python
    backends with a pixel mgrid, so neither consults the geotransform -- but it
    keeps the file readable as a normal raster.
    """
    n_bands, height, width = raster.shape
    profile = {
        'driver': 'GTiff', 'dtype': 'float32', 'nodata': None,
        'width': width, 'height': height, 'count': n_bands,
        'crs': 'EPSG:32636',
        'transform': rasterio.Affine(1.0, 0.0, 0.0, 0.0, -1.0, float(height)),
    }
    with rasterio.open(path, 'w', **profile) as dst:
        dst.write(raster.astype(np.float32))


def main():
    args = parse_args()
    name = args.name or f"mock_{args.height}x{args.width}_s{args.n_sites}"

    os.makedirs(args.output, exist_ok=True)
    raster_path = os.path.join(args.output, f"{name}.tif")
    csv_path    = os.path.join(args.output, f"{name}_sites.csv")

    print(f"Generating mock dataset: {args.height}x{args.width}, "
          f"{args.n_sites} sites, seed {args.seed}")
    raster, sites = generate(args.height, args.width, args.n_sites, seed=args.seed)

    write_raster(raster, raster_path)
    sites.to_csv(csv_path, index=False)

    n_generated = int(sites['id'].nunique())
    print(f"  Raster: {raster_path}  "
          f"({raster.shape[0]} bands, {raster.min():.0f}-{raster.max():.0f})")
    print(f"  Sites:  {csv_path}  "
          f"({n_generated} sites, {len(sites)} samples)")
    print(f"  Columns: {', '.join(sites.columns)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
