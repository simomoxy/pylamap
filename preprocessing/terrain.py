"""Terrain feature extraction — REWRITTEN 2026-09-03. Correct cell size, correct nodata.

The previous implementation is quarantined byte-identical at
`data/_quarantine/terrain_cellsize_DEPRECATED_2026-09/terrain.py.FROZEN`, together with the rasters it
produced. It failed in four ways (measured; docs/adr/0002-terrain-v2-cell-size-defect.md):

  1. It built `rd.rdarray(data, no_data=-9999)` from a bare numpy array and never set
     `.geotransform`, so richdem fell back to 1x1 m cells and inflated `tan(slope)` by exactly the
     pixel size — median land slope 69.34 deg on Cyprus (true 5.72), 75.97 on Sagalassos (true 9.44).
  2. `no_data=-9999` was wrong on every grid (real: -32768 Cyprus, 0 Sagalassos), so 26.1 M Cyprus sea
     cells — 66.5% of the grid — were written out as valid terrain, and the declared nodata occurred
     zero times in the output.
  3. It clipped curvature to the 1st-99th percentile of that contaminated population.
  4. `identify_potential_waterways` did no flow accumulation at all.

This module keeps the ORIGINAL SIGNATURES so existing call sites keep working, and delegates the
computation to `preprocessing.clean.core` (terrain) and `preprocessing.hydrology` (drainage), which
are contract-tested in `test/clean/`.

WHAT CHANGED FOR CALLERS — read before wiring this in:
  * Outputs are float32 with **NaN** nodata, not int16 with a nodata value that never occurs. The old
    int16 also quantised slope to whole degrees.
  * Cells whose 3x3 window touches nodata or the grid border are **NaN**, not silently halved
    (richdem attenuates rather than masks them — measured 2.862 deg against a true 5.711).
  * Aspect is **NaN** where slope is 0; richdem otherwise returns a constant fake 270 deg.
  * Curvature is **not clipped**. With the cell size declared the values are physical, so
    `clip_curvature` now defaults to False and is honoured only if you explicitly ask for it.
  * `identify_potential_waterways` writes **`dist_to_drainage_m.tif`**, NOT `water.tif`. The old
    `water.tif` held distance in PIXELS to the bottom 20% of a smoothed DEM and tracked real drainage
    at Spearman 0.021. Reusing the filename for different units would repeat exactly the mistake
    PROVENANCE records as a lesson ("don't bake transforms into stored artifacts silently").

For the full 7-band stack in one pass, prefer:  python -m preprocessing.clean.build --grid all
"""
from __future__ import annotations

import logging
import os
import shutil

import numpy as np
import rasterio

from preprocessing.clean.core import (
    edge_affected, hydrology_bands, land_mask, terrain_attributes,
)

logger = logging.getLogger(__name__)

# Grid -> real sea/nodata sentinel. The old module hardcoded -9999, which is wrong everywhere.
# -32768 covers both Cyprus grids; Sagalassos declares 0 and means it. See preprocessing/clean/grids.py.
_SENTINELS = (-32768.0, 0.0)

_ATTR_MAP = {"slope": "slope_degrees", "aspect": "aspect_degrees", "curvature": "profile_curvature"}


def _read_dem(dem_path):
    with rasterio.open(dem_path) as src:
        dem = src.read(1).astype(np.float64)
        profile = src.profile.copy()
        declared = src.nodatavals[0]
        res_x, res_y = float(src.res[0]), float(src.res[1])
    return dem, profile, declared, res_x, res_y


def _resolve_sentinel(dem, declared):
    """Pick the sentinel the DEM ACTUALLY uses, and say so. Never assume -9999 again."""
    counts = {s: int((dem == s).sum()) for s in _SENTINELS}
    if declared is not None and np.isfinite(declared):
        counts.setdefault(float(declared), int((dem == declared).sum()))
    present = {s: n for s, n in counts.items() if n > 0}
    if not present:
        raise ValueError(
            f"no known nodata sentinel occurs in this DEM (checked {sorted(counts)}). Declared "
            f"nodata is {declared}. Refusing to guess — add the grid to preprocessing/clean/grids.py.")
    sentinel = min(present, key=lambda s: (s != declared, -present[s]))
    if declared is not None and np.isfinite(declared) and counts.get(float(declared), 0) == 0:
        logger.warning("DEM declares nodata=%s but it occurs 0 times; using %s (%d cells) instead",
                       declared, sentinel, present[sentinel])
    return sentinel


def _write(path, array, profile):
    profile = profile.copy()
    profile.update(driver="GTiff", count=1, dtype="float32", nodata=float("nan"),
                   compress="lzw", tiled=True, blockxsize=512, blockysize=512)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype(np.float32), 1)
        dst.set_band_description(1, os.path.splitext(os.path.basename(path))[0])


def calculate_terrain_attributes(dem_path, output_folder, attributes=None, clip_curvature=False):
    """Slope / aspect / profile curvature, with the DEM cell size DECLARED to richdem.

    Args:
        dem_path: path to the DEM.
        output_folder: where to write `<attribute>.tif`.
        attributes: subset of ['slope', 'aspect', 'curvature']; default all three.
        clip_curvature: default **False** (was True). The old 1st-99th percentile clip existed only
            to tame curvature values inflated by the missing cell size, and was itself computed over
            sea-contaminated data. Pass True only if you have a stated reason.

    Returns: {attribute: written path}
    """
    if attributes is None:
        attributes = ["slope", "aspect", "curvature"]
    unknown = [a for a in attributes if a not in _ATTR_MAP]
    if unknown:
        raise ValueError(f"unsupported attribute(s) {unknown}; known: {sorted(_ATTR_MAP)}")

    dem, profile, declared, res_x, res_y = _read_dem(dem_path)
    sentinel = _resolve_sentinel(dem, declared)
    land = land_mask(dem, sentinel, declared)
    logger.info("%s: %s @ (%.4f, %.4f) m, land %d px (%.1f%%), sentinel %s",
                os.path.basename(dem_path), dem.shape, res_x, res_y,
                int(land.sum()), 100 * land.mean(), sentinel)

    slope, aspect, curv, stats = terrain_attributes(dem, land, res_x, res_y)
    logger.info("  edge-affected dropped %d px; aspect undefined on %d flat px",
                stats["edge_affected_px"], stats["flat_aspect_undefined_px"])

    bands = {"slope": slope, "aspect": aspect, "curvature": curv}
    if clip_curvature:
        v = curv[np.isfinite(curv)]
        p1, p99 = np.percentile(v, [1, 99])           # over LAND only — the old clip included sea
        logger.warning("clipping curvature to [%.3f, %.3f] (land-only percentiles)", p1, p99)
        bands["curvature"] = np.clip(curv, p1, p99)

    os.makedirs(output_folder, exist_ok=True)
    out = {}
    for attr in attributes:
        path = os.path.join(output_folder, f"{attr}.tif")
        _write(path, bands[attr], profile)
        out[attr] = path
        logger.info("  wrote %s", path)
    return out


def write_dem_feature(dem_path, output_folder):
    """Write `dem.tif` masked EXACTLY like the computed features — float32, NaN off valid land.

    The pipeline used to `shutil.copy` the source DEM here. That left band 1 of every multiband
    marking sea with -32768 while bands 2-7 used NaN, in a file declaring `nodata=nan` — so a reader
    masking on NaN saw 26 M sea cells as valid elevation. That is the same defect class as the
    original T2 (the sentinel living in band 0 alone), reintroduced by the copy. All seven bands must
    share one definition of valid.
    """
    dem, profile, declared, res_x, res_y = _read_dem(dem_path)

    # On some areas the source DEM IS <features>/dem.tif, so writing the masked feature would
    # destroy the input — the masked version drops the edge ring, which the raw DEM legitimately
    # has. Preserve the original as dem_source.tif before overwriting, once.
    out_path = os.path.join(output_folder, "dem.tif")
    if os.path.exists(out_path) and os.path.samefile(dem_path, out_path):
        preserved = os.path.join(output_folder, "dem_source.tif")
        if not os.path.exists(preserved):
            shutil.copy2(dem_path, preserved)
            logger.warning("source DEM is the output path; preserved the raw input as %s", preserved)

    sentinel = _resolve_sentinel(dem, declared)
    land = land_mask(dem, sentinel, declared)
    valid = land & ~edge_affected(land)

    band = dem.astype(np.float32)
    band[~valid] = np.nan
    os.makedirs(output_folder, exist_ok=True)
    path = out_path
    _write(path, band, profile)
    logger.info("  wrote %s (masked to the shared valid area)", path)
    return path


def calculate_hydrology_attributes(dem_path, output_folder, threshold=1000):
    """All three hydrology layers from real D8/D-infinity flow accumulation.

    Writes `log1p_flow_accum_D8.tif`, `dist_to_drainage_m.tif` and `twi_Dinf.tif`. Delegates to
    `preprocessing.hydrology`, which was always correct and is reused rather than reimplemented.

    Note the filenames: NOT `water.tif`. The old raster of that name held distance in PIXELS to the
    bottom 20% of a smoothed DEM and tracked real drainage at Spearman 0.021 — reusing the name for
    different units would repeat the mistake PROVENANCE records as a lesson.

    Args:
        threshold: drainage-initiation threshold in cells. A DECLARED CHOICE, not a measurement —
            hydrology.py prints drainage density at half, this, and double it (H2).
    """
    dem, profile, declared, res_x, res_y = _read_dem(dem_path)
    sentinel = _resolve_sentinel(dem, declared)
    land = land_mask(dem, sentinel, declared)

    accum, dist_m, twi = hydrology_bands(dem, land, res_x, res_y, threshold)

    # Align every hydrology layer with the terrain mask so all seven bands share ONE definition of
    # valid and can be stacked safely. Distance-to-drainage is a euclidean transform, not a 3x3
    # derivative, so its edge cells are dropped for CONSISTENCY, not because they are wrong.
    edge = edge_affected(land)
    out = {}
    os.makedirs(output_folder, exist_ok=True)
    for name, band in (("log1p_flow_accum_D8", accum),
                       ("dist_to_drainage_m", dist_m),
                       ("twi_Dinf", twi)):
        b = band.copy()
        b[edge] = np.nan
        path = os.path.join(output_folder, f"{name}.tif")
        _write(path, b, profile)
        out[name] = path
        logger.info("  wrote %s", path)
    return out


def identify_potential_waterways(dem_path, output_folder, threshold=1000):
    """Backwards-compatible alias: writes all three hydrology layers, returns the drainage-distance
    path (what the old single-raster call site expected)."""
    return calculate_hydrology_attributes(dem_path, output_folder, threshold)["dist_to_drainage_m"]


def _no_silent_imputation(*_args, **_kwargs):
    raise NotImplementedError(
        "interpolate_nans / interpolate_all_features are GONE, and deliberately have no clean "
        "replacement: filling NaNs with a 3x3 or global mean is silent imputation of missing data "
        "and the old version also mean-averaged ASPECT across the 0/360 wrap, "
        "which is not a valid operation on a circular variable.\n\n"
        "NaN here means 'not land', 'edge-affected', or 'undefined' — carry it, and mask on it. The "
        "v2 stacks keep one consistent NaN mask across all bands; see preprocessing/clean/.")


interpolate_nans = _no_silent_imputation
interpolate_all_features = _no_silent_imputation
