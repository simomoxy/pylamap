#!/usr/bin/env python3
#
# Build every Cyprus input of the paper from the public downloads.
#
# Inputs (downloaded by hand, see the README):
#   <downloads>/NASADEM_HGT_n34e032.tif ... n35e034.tif   six NASADEM tiles
#   <downloads>/Cyprus_Settlements.csv                      Crawford and Vella (2022)
#
# Outputs, under <data-root>/cyprus/, at the paths the benchmark and CV scripts read:
#   features/nasadem/                 island DEM and terrain/hydrology bands, 4847 x 8101
#   features/nasadem_bottom_left/     the same for the study window, 2424 x 2025
#   multiband/nasadem/bronze_age_multiband_5band.tif              island stack (full-island run)
#   multiband/nasadem_bottom_left/bronze_age_multiband_5band.tif  window stack (benchmarks)
#   multiband/nasadem_bottom_left/bronze_age_lamap5.tif           window stack (cross-validation)
#   labels/nasadem_bottom_left/bronze_age_labels_radius={1,295}[_with_ids].tif
#   labels/nasadem/bronze_age_labels_radius=295_with_ids.tif
#   labels/hellenistic_labels_radius={1,295_with_ids}.tif
#   multiband/nasadem_bottom_left/landsat_sr_median_jjas_2020_2024.tif   with --landsat
#
# Every step reproduces the files the results were computed from bit for bit
# (checked with scripts/check_store.py). Three choices are needed for that:
#
#   * The window is cut from the island DEM (rows 2423 to 4846, columns 0 to
#     2024) on its own grid, a quarter of the island's width and half its height
#     over 2025 x 2424 cells. Its pixels are therefore 26.4651 x 26.4564 m
#     against the island's 26.4618 m, and terrain and hydrology are computed on
#     the window itself. Cropping island bands instead changes dist_to_drainage_m
#     (the window truncates upstream catchments) and slope (the pixel size).
#   * The settlement table holds UTM 36N metres in its Longitude and Latitude
#     columns, so the labels are placed with source_crs EPSG:32636.
#   * The Bronze Age window labels are placed on the window grid, the Hellenistic
#     labels on the island grid and then cropped like the DEM. Placed on the
#     window grid, 59 of the 167 Hellenistic centres move by one pixel.
#
# Needs the preprocessing package (terrain, hydrology, labels, data_loader,
# landsat_composite, clean/core; richdem) and GDAL's gdalwarp, hence the conda
# environment in the README.
#
# Usage:
#   python benchmark/scripts/build_cyprus_inputs.py --downloads data/cyprus_sources \
#       --data-root data [--landsat]
# ------------------------------------------------------------------------------
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.windows import Window

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "scripts"))

from nasadem_clip import clip                                           # noqa: E402
from preprocessing.data_loader import load_cyprus_settlements           # noqa: E402
from preprocessing.labels import (inflate_labels_with_radius,           # noqa: E402
                                  inflate_labels_with_site_ids)
from preprocessing.terrain import (calculate_hydrology_attributes,      # noqa: E402
                                   calculate_terrain_attributes, write_dem_feature)

#: Study window inside the island grid: first row, first column, height, width.
WINDOW = (2423, 0, 2424, 2025)
#: Cells upstream of a drainage cell (0.70 km^2 at 26.46 m).
DRAINAGE_THRESHOLD = 1000
#: The settlement table's coordinates are projected, not geographic.
SITE_CRS = "EPSG:32636"


def island_dem(downloads: Path, out: Path) -> Path:
    """Merge the tiles on the clip grid, mask water, reproject to EPSG:32636."""
    clipped = out.with_name("nasadem_clip.tif")
    clip(downloads, clipped)
    subprocess.run(["gdalwarp", "-q", "-overwrite", "-r", "bilinear", "-t_srs", "EPSG:32636",
                    str(clipped), str(out)], check=True)
    return out


def window_dem(island: Path, out: Path) -> Path:
    """Cut the window from the island DEM onto the window's own grid."""
    row, col, h, w = WINDOW
    with rasterio.open(island) as src:
        left, bottom, right, top = src.bounds
        dem = src.read(1, window=Window(col, row, w, h)).astype(np.float64)
        profile = src.profile
    profile.update(height=h, width=w, dtype="float64",
                   transform=from_bounds(left, bottom, left + (right - left) / 4,
                                         bottom + (top - bottom) / 2, w, h))
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(dem, 1)
    return out


def features(dem: Path, out_dir: Path) -> None:
    calculate_terrain_attributes(str(dem), str(out_dir))
    write_dem_feature(str(dem), str(out_dir))
    calculate_hydrology_attributes(str(dem), str(out_dir), threshold=DRAINAGE_THRESHOLD)


def stack(features_dir: Path, out: Path) -> Path:
    subprocess.run([sys.executable, str(PROJECT_DIR / "benchmark/scripts/build_feature_stack.py"),
                    "--features-dir", str(features_dir), "--output", str(out)], check=True)
    return out


def rename_scaled(src: Path, out: Path) -> None:
    """Copy a stack with scaled bands named `<band>_x<factor>`, as the CV stack is."""
    shutil.copyfile(src, out)
    with rasterio.open(out, "r+") as r:
        r.update_tags(LAMAP_SOURCE=str(src.name))
        for i, name in enumerate(r.descriptions, start=1):
            if name == "curvature":
                r.set_band_description(i, "curvature_x100")


def crop_labels(src: Path, out: Path, transform) -> None:
    """Crop an island label raster to the window, on the window's grid."""
    row, col, h, w = WINDOW
    with rasterio.open(src) as s:
        a = s.read(1, window=Window(col, row, w, h))
        profile = s.profile
    profile.update(height=h, width=w, transform=transform)
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(a, 1)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--downloads", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--landsat", action="store_true",
                   help="also build the Landsat composite (Planetary Computer, network)")
    a = p.parse_args(argv)

    cy = a.data_root / "cyprus"
    f_island, f_window = cy / "features/nasadem", cy / "features/nasadem_bottom_left"
    m_island, m_window = cy / "multiband/nasadem", cy / "multiband/nasadem_bottom_left"
    l_island, l_window = cy / "labels/nasadem", cy / "labels/nasadem_bottom_left"
    for d in (f_island, f_window, m_island, m_window, l_island, l_window):
        d.mkdir(parents=True, exist_ok=True)

    island = island_dem(a.downloads, f_island / "cy_reprojected_dem.tif")
    window = window_dem(island, f_window / "dem_source.tif")
    features(island, f_island)
    features(window, f_window)
    stack(f_island, m_island / "bronze_age_multiband_5band.tif")
    w5 = stack(f_window, m_window / "bronze_age_multiband_5band.tif")
    rename_scaled(w5, m_window / "bronze_age_lamap5.tif")

    sites = load_cyprus_settlements(str(a.downloads / "Cyprus_Settlements.csv"))
    inflate_labels_with_site_ids(sites, str(window), str(l_window), "bronze_age",
                                 target_radii=[1, 295], source_crs=SITE_CRS)
    inflate_labels_with_radius(sites, str(window), str(l_window), "bronze_age",
                               target_radii=[1, 295], source_crs=SITE_CRS)
    inflate_labels_with_site_ids(sites, str(island), str(l_island), "bronze_age",
                                 target_radii=[295], source_crs=SITE_CRS)
    inflate_labels_with_site_ids(sites, str(island), str(l_island), "hellenistic",
                                 target_radii=[1, 295], source_crs=SITE_CRS)
    with rasterio.open(window) as r:
        window_transform = r.transform
    crop_labels(l_island / "hellenistic_labels_radius=295_with_ids.tif",
                cy / "labels/hellenistic_labels_radius=295_with_ids.tif", window_transform)
    crop_labels(l_island / "hellenistic_labels_radius=1_with_ids.tif",
                cy / "labels/hellenistic_labels_radius=1.tif", window_transform)

    if a.landsat:
        subprocess.run([sys.executable, "-m", "preprocessing.landsat_composite",
                        "--ref", str(m_window / "bronze_age_lamap5.tif"),
                        "--out", str(m_window / "landsat_sr_median_jjas_2020_2024.tif")],
                       check=True, cwd=PROJECT_DIR)
    print(f"Cyprus inputs written under {cy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
