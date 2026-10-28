"""Correct terrain + hydrology on one grid. SUPERSEDES `preprocessing/terrain.py`.

WHAT WAS WRONG with terrain.py (measured, not asserted — see docs/adr/terrain_v2.md):

  T1  THE CELL SIZE WAS NEVER DECLARED. `rd.rdarray(data, no_data=-9999)` is built from a bare numpy
      array, so richdem has no geotransform and prints
          "Warning! No geotransform defined. Choosing a standard one! ... cells are 1x1."
      Every gradient is then divided by 1 m instead of the true pixel, inflating tan(slope) by exactly
      the cell size. Measured over land:
          Cyprus      median slope 69.34 deg (true 5.72),  76.9% of land >45 deg (true 0.3%)
          Sagalassos  median slope 75.97 deg (true 9.46),  85.5% of land >45 deg (true 0.3%)
          tan ratio bug/fix = 26.4618 and 29.9974 == the two pixel sizes, to 5 significant figures.
      Profile curvature carries the same factor, which is why it saturates at exactly +/-400 and why a
      1st-99th percentile clip appeared necessary at all. The clip was a band-aid over this bug.
  T2  THE NODATA SENTINEL WAS WRONG on every grid (-9999 hardcoded; see grids.py for the real ones), so
      26.07 M Cyprus sea cells (66.4% of the grid) entered the computation as elevation -32768. The
      written profile then declares nodata=-9999, a value occurring ZERO times in the file.
  T3  The curvature percentile clip was computed over that contaminated population.
  T4  `identify_potential_waterways` did no flow accumulation (superseded by hydrology.py).
  T5  `interpolate_all_features` silently imputed NaNs (3x3 mean, then global-mean fill) and averaged
      ASPECT, a circular variable, across the 0/360 wrap.

WHAT THIS DOES INSTEAD. Bands 1-4 here; bands 5-7 are delegated to `preprocessing/hydrology.py`,
which is already correct and is imported rather than reimplemented (one source of truth).

ASSUMPTIONS, declared before use:
  A1  EDGE-AFFECTED CELLS ARE MARKED NaN, NOT KEPT. richdem does not mask cells whose 3x3 window
      touches nodata or the array border; it returns an ATTENUATED value. Measured on a synthetic
      10% plane: interior 5.711 deg, first land column next to sea 2.862 deg — exactly half. Keeping
      those would put a systematically halved slope along the entire coastline, which is where sites
      concentrate. We drop them (one pixel ring) and report the count. This is a DECLARED CHOICE.
  A2  ASPECT IS UNDEFINED WHERE SLOPE IS 0. richdem returns a constant 270 deg on flat ground
      (verified on a flat synthetic). That fake southerly bearing is the reason the legacy sea aspect
      had median exactly 270. Flat cells are NaN here, and the count is reported.
  A3  CURVATURE IS NOT CLIPPED. With T1 fixed the values are physical; percentiles are reported so a
      clip can be argued for later from evidence rather than assumed.
  A4  richdem's TerrainAttribute IGNORES dy and uses dx only (verified: dx=30/dy=15 gives the same
      answer as dx=dy=30). Grids are asserted near-square and dx is used; Sagalassos' 0.043%
      anisotropy is below the tolerance. distance_transform_edt in hydrology.py DOES take both axes.
  A5  These bands remain functions of the DEM alone. They fix a wrong implementation; they do not fix
      the single-source problem.
"""
from __future__ import annotations

import contextlib
import os

import numpy as np
from scipy.ndimage import binary_erosion

# The canonical band order, identical on every grid. The legacy pipeline used two different orders
# (Cyprus slope-then-aspect, Sagalassos aspect-then-slope) while both scripts claimed "ALIGNED".
CANONICAL_BANDS: tuple[str, ...] = (
    "dem",
    "slope_degrees",
    "aspect_degrees",
    "profile_curvature",
    "log1p_flow_accum_D8",
    "dist_to_drainage_m",
    "twi_Dinf",
)

MAX_ANISOTROPY = 0.01          # A4
RD_SENTINEL = -32768.0         # fed to richdem; below every land elevation on every grid here


@contextlib.contextmanager
def _quiet():
    """Silence richdem's progress bar and citation banner.

    richdem writes them from C++ straight to file descriptor 2, so contextlib.redirect_stderr (which
    only rebinds sys.stderr) does not catch them — the redirect has to happen at the fd level.
    """
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


def land_mask(dem: np.ndarray, sea_sentinel: float, declared_nodata: float | None) -> np.ndarray:
    """Land = finite, not the real sentinel, not the declared one. Fails loud if it collapses."""
    land = np.isfinite(dem) & (dem != sea_sentinel)
    if declared_nodata is not None and np.isfinite(declared_nodata):
        land &= dem != declared_nodata
    # Cyprus' int16 sea is -32768; guard against any other absurd sentinel sneaking through.
    land &= dem > -1000.0
    frac = float(land.mean())
    if frac < 0.05:
        raise RuntimeError(
            f"land mask collapsed to {frac:.2%} of the grid — nodata handling is wrong "
            f"(sea_sentinel={sea_sentinel}, declared={declared_nodata})")
    return land


def edge_affected(land: np.ndarray) -> np.ndarray:
    """Land cells whose 3x3 window touches non-land or the array border (A1).

    binary_erosion with border_value=0 treats outside-the-array as non-land, so the array frame is
    caught by the same operation as the coastline.
    """
    interior = binary_erosion(land, structure=np.ones((3, 3), bool), border_value=0)
    return land & ~interior


def terrain_attributes(dem: np.ndarray, land: np.ndarray, res_x: float, res_y: float):
    """Return (slope_deg, aspect_deg, profile_curvature, stats) — float32, NaN off valid land."""
    import richdem as rd

    aniso = abs(res_x - res_y) / max(res_x, res_y)
    if aniso > MAX_ANISOTROPY:
        raise ValueError(
            f"pixels ({res_x}, {res_y}) are {aniso:.2%} non-square; richdem uses dx only (A4). "
            "Reproject to a square grid first.")

    z = dem.astype(np.float64)
    z[~land] = RD_SENTINEL
    arr = rd.rdarray(z, no_data=RD_SENTINEL)
    # THE FIX FOR T1. Without this line richdem assumes 1x1 m cells and every number below is wrong.
    arr.geotransform = (0.0, res_x, 0.0, 0.0, 0.0, -res_y)
    arr.projection = ""

    with _quiet():
        slope = np.asarray(rd.TerrainAttribute(arr, attrib="slope_degrees"), dtype=np.float64)
        aspect = np.asarray(rd.TerrainAttribute(arr, attrib="aspect"), dtype=np.float64)
        curv = np.asarray(rd.TerrainAttribute(arr, attrib="profile_curvature"), dtype=np.float64)

    edge = edge_affected(land)
    valid = land & ~edge
    flat = valid & (slope == 0.0)          # A2

    out = []
    for band, name in ((slope, "slope"), (aspect, "aspect"), (curv, "curvature")):
        b = band.astype(np.float32)
        b[~valid] = np.nan
        if name == "aspect":
            b[flat] = np.nan
        out.append(b)

    stats = {
        "land_px": int(land.sum()),
        "edge_affected_px": int(edge.sum()),
        "valid_px": int(valid.sum()),
        "flat_aspect_undefined_px": int(flat.sum()),
        "cell_size_declared_m": [float(res_x), float(res_y)],
        "anisotropy": float(aniso),
    }
    return out[0], out[1], out[2], stats


def hydrology_bands(dem: np.ndarray, land: np.ndarray, res_x: float, res_y: float, threshold: int):
    """Bands 5-7, delegated to preprocessing/hydrology.py (already correct — reused, not rewritten)."""
    from preprocessing.hydrology import compute as hydro_compute

    px_m = 0.5 * (res_x + res_y)
    with _quiet():
        accum, dist_m, twi = hydro_compute(dem, land, px_m, threshold, sampling=(res_y, res_x))
    return accum, dist_m, twi
