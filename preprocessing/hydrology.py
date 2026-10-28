#!/usr/bin/env python3
"""Real hydrology for Cyprus — SUPERSEDES the `water` band.

WHAT WAS WRONG. `preprocessing/terrain.py:identify_potential_waterways` carries the docstring
"Identify potential waterways using flow accumulation" and performs no flow accumulation. It does:

    smoothed = gaussian_filter(dem, sigma=2)
    water_mask = smoothed < percentile(smoothed, 20)      # "bottom 20% of elevation is water"
    distance  = distance_transform_edt(~water_mask)        # in PIXELS

So band 5 of every Cyprus multiband is approximately "distance to local low ground, in pixels"
(measured over land: mean 5.5 px = 146 m, max 89 px = 2.35 km, 4.9 % exactly 0). It is not water, it
is not flow accumulation, and its units are not metres. It must not be reported as a hydrological
covariate and the R1 coefficient of -0.213 cannot be read as "sites avoid water".

WHAT THIS COMPUTES INSTEAD, with richdem (Barnes et al.), the standard chain:

    1. depression-fill the DEM (sea set to no-data so flow terminates at the coast)
    2. D8 flow accumulation -> contributing cell count
    3. drainage network = accumulation >= THRESHOLD cells        [declared parameter, see H2]
    4. dist_to_drainage_m = euclidean distance to that network, IN METRES
    5. TWI = ln( a / tan(beta) ), a = accumulated area per unit contour width, beta = local slope

Bands 4 and 5 are what Yang et al. (2025) use ("distance to rivers", "topographic wetness index"),
so this also makes our covariate set comparable to theirs.

⚠️ ASSUMPTIONS, stated before use.
  H1  Flow is computed on the MODERN DEM. Channel positions on an alluvial island move over 2,300
      years. This is a proxy for Hellenistic drainage, not a reconstruction of it.
  H2  The drainage-initiation threshold is a DECLARED CHOICE, not a measurement. Default 1000 cells
      = 0.70 km^2 at 26.46 m. The script prints drainage density at the chosen threshold and at
      half/double it so the sensitivity is visible rather than hidden. TWI (band 5) needs no
      threshold and is the safer of the two to lean on.
  H3  richdem's D8 assigns all flow to one steepest neighbour. On near-flat ground this is unstable;
      TWI is computed from D-infinity accumulation instead, which is the usual remedy.
  H4  These layers are STILL functions of the DEM. They fix a wrong implementation; they do NOT fix
      the single-source problem. That needs land cover / soil / climate (see
      preprocessing/fetch_climate_layers.py and ecml-paper/fetch_env_layers.py).

Reproduce:
    ~/anaconda3/envs/archaeo/bin/python preprocessing/hydrology.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt

REPO = Path(__file__).resolve().parents[1]
REF = REPO / "data/cyprus_full/multiband/hellenistic_multiband.tif"
OUT = REPO / "data/cyprus_full/multiband/cyprus_full_hydro.tif"
SEA_MIN_DEM = -1000.0          # int16 sea sentinel is -32768; see spatial_pu/data.py A2


def compute(dem: np.ndarray, land: np.ndarray, px_m: float, threshold: int,
            sampling: tuple[float, float] | None = None):
    """Return (log1p_accum, dist_to_drainage_m, twi), each float32, nan off-land."""
    import richdem as rd

    # The sea is BURNED AS LOW GROUND rather than marked no-data. richdem's D8 accumulation asserts
    # that every cell is >= its steepest downslope neighbour; with NaN no-data cells that comparison
    # is false and the routine aborts (Assertion failed ... OCallaghan1984.hpp:71). Giving the sea a
    # value below every land elevation makes the surface valid and puts the outlet at the coast,
    # which is also the physically right boundary condition. Results are masked back to land below.
    z = dem.astype(np.float64)
    z[~land] = float(dem[land].min()) - 100.0
    arr = rd.rdarray(z, no_data=-1e9)          # a value that does not occur, so nothing is no-data
    arr.geotransform = (0.0, px_m, 0.0, 0.0, 0.0, -px_m)
    arr.projection = ""

    print("  filling depressions ...")
    filled = rd.FillDepressions(arr, epsilon=True, in_place=False)

    print("  D8 flow accumulation ...")
    acc_d8 = np.asarray(rd.FlowAccumulation(filled, method="D8"), float)
    print("  D-infinity flow accumulation (for TWI, H3) ...")
    acc_di = np.asarray(rd.FlowAccumulation(filled, method="Dinf"), float)

    print("  slope ...")
    slope_rad = np.deg2rad(np.asarray(rd.TerrainAttribute(filled, attrib="slope_degrees"), float))

    # --- drainage network + euclidean distance to it, in METRES (the old band's core defect) ---
    for t in (threshold // 2, threshold, threshold * 2):
        net = land & (acc_d8 >= t)
        # drainage density = channel length (km) / land area (km^2). Both numerator and denominator
        # must be converted from metres; forgetting the numerator gives a value 1000x too large.
        chan_km = net.sum() * px_m / 1e3
        area_km2 = land.sum() * px_m * px_m / 1e6
        dens = chan_km / area_km2
        mark = " <- chosen" if t == threshold else ""
        print(f"    threshold {t:>6d} cells ({t*px_m*px_m/1e6:5.2f} km^2): "
              f"{net.sum():>9,} channel px, density {dens:6.3f} km/km^2{mark}")

    net = land & (acc_d8 >= threshold)
    if not net.any():
        raise RuntimeError(f"no drainage cells at threshold {threshold} — flow accumulation failed")
    # `sampling` is (row spacing, col spacing) in metres, so the result is already in METRES —
    # the old band's units were raw pixel counts.
    dist_m = distance_transform_edt(~net,
                                    sampling=sampling or (px_m, px_m)).astype(np.float32)

    # --- TWI = ln(a / tan(beta)); a = specific catchment area (m^2 per m of contour) ---
    a = (acc_di + 1.0) * px_m                       # +1: the cell drains itself
    tanb = np.tan(slope_rad)
    tanb = np.maximum(tanb, 1e-4)                   # flat cells -> finite, large TWI (declared floor)
    twi = np.log(a / tanb).astype(np.float32)

    out = []
    for band in (np.log1p(acc_d8).astype(np.float32), dist_m, twi):
        band = band.copy()
        band[~land] = np.nan
        out.append(band)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threshold", type=int, default=1000,
                    help="drainage-initiation threshold in cells (H2: a declared choice)")
    ap.add_argument("--ref", type=Path, default=REF)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    with rasterio.open(a.ref) as r:
        dem = r.read(1).astype(np.float64)
        prof = r.profile.copy()
        nodata = r.nodatavals[0]
        res_x, res_y = float(r.res[0]), float(r.res[1])
        # Reprojected grids are rarely EXACTLY square: Sagalassos is 30.0039 x 29.9909 m, a 0.04 %
        # anisotropy. distance_transform_edt takes per-axis `sampling`, so small anisotropy is
        # handled exactly rather than rejected; only a materially non-square grid is refused,
        # because richdem's flow routing does assume one cell size.
        aniso = abs(res_x - res_y) / max(res_x, res_y)
        if aniso > 0.01:
            raise ValueError(f"pixels {r.res} are {aniso:.1%} non-square — flow routing assumes "
                             "one cell size; reproject to a square grid first")
        px_m = 0.5 * (res_x + res_y)

    # Land mask, built to work on BOTH study areas rather than hard-coding Cyprus's sea sentinel:
    # Cyprus is an island whose sea is the int16 sentinel -32768; Sagalassos is inland and has no sea
    # at all, only a nodata frame. Drop the declared nodata and anything at or below the sentinel.
    land = np.isfinite(dem) & (dem > SEA_MIN_DEM)
    if nodata is not None and np.isfinite(nodata):
        land &= dem != nodata
    frac = land.mean()
    if frac < 0.05:
        raise RuntimeError(f"land mask collapsed to {frac:.2%} of the grid — nodata handling is wrong")
    print(f"grid {dem.shape}, pixel {px_m:.3f} m, nodata {nodata}, "
          f"land {land.sum():,} px ({frac:.1%})")

    accum, dist_m, twi = compute(dem, land, px_m, a.threshold, sampling=(res_y, res_x))

    for name, b in (("log1p_flow_accum", accum), ("dist_to_drainage_m", dist_m), ("twi", twi)):
        v = b[land]
        print(f"  {name:22s} min {np.nanmin(v):9.2f}  med {np.nanmedian(v):9.2f}  "
              f"max {np.nanmax(v):9.2f}  nan {np.isnan(v).mean():.3%}")

    prof.update(driver="GTiff", count=3, dtype="float32", nodata=float("nan"),
                compress="lzw", tiled=True, blockxsize=512, blockysize=512)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(a.out, "w", **prof) as dst:
        for i, (n, b) in enumerate((("log1p_flow_accum_D8", accum),
                                    ("dist_to_drainage_m", dist_m),
                                    ("twi_Dinf", twi)), 1):
            dst.write(b, i)
            dst.set_band_description(i, n)
    print(f"\nwrote {a.out}")
    print(f"SUPERSEDES the `water` band of hellenistic_multiband.tif; that band stays on disk "
          f"unmodified and must not be used as hydrology.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
