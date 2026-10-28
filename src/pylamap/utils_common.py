"""
Common LAMAP utilities (pure numpy, no numba/jax dependencies).

These are extracted from pylamap/utils to allow imports without numba.
"""

import argparse
import numpy as np
from typing import List, Tuple


def int_or_none(value):
    if value.lower() == 'none':  # Allowing user to input 'None'
        return None
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid integer value: {value}")


def str_to_none(value):
    if value.lower() == 'none':
        return None
    return value


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


# Largest contiguous integer support densdf_new will materialise for one
# feature column. Elevation, slope, or a distance map in metres span at
# most a few ×10^4 integers; anything far past that is a corrupt or
# mis-scaled raster. Without this ceiling densdf_new does
# ``np.arange(min, max)`` over the bad range and OOM-kills the process.
_MAX_FEATURE_SUPPORT = 10_000_000


# Nodata sentinels that appear in archaeological rasters as ordinary values:
# -32768 is the int16 floor used for sea by NASADEM/SRTM-derived elevation,
# -9999 the GDAL convention. A GeoTIFF may declare one and contain another, so
# the file's own nodata metadata is not sufficient on its own.
NODATA_SENTINELS = (-32768.0, -9999.0)


# Non-feature columns of a known-site dataframe: the site id and its pixel
# coordinates. Every remaining column is an environmental variable.
SITE_META_COLS = ("id", "px", "py")


def feature_columns(df, meta_cols=SITE_META_COLS):
    """Return the feature column names of a known-site dataframe, in order.

    The feature set is whatever the raster supplied, so it is derived from the
    dataframe rather than fixed by a literal list. Column order is preserved
    because it is also the variable order of the ECDFs, the steps vector and
    the LUT axis, which must agree across backends.
    """
    return [c for c in df.columns if c not in set(meta_cols)]


def nodata_mask(features, sentinels=NODATA_SENTINELS):
    """Boolean mask of entries equal to any nodata sentinel.

    Args:
        features: array of raster values, any shape.
        sentinels: values to treat as nodata.

    Returns:
        Boolean array, same shape as ``features``, True where nodata.
        Non-finite values (NaN, +/-inf) count as nodata too.
    """
    arr = np.asarray(features)
    mask = ~np.isfinite(arr)
    for s in sentinels:
        mask |= (arr == s)
    return mask


def drop_nodata_samples(df, feature_cols, sentinels=NODATA_SENTINELS):
    """Drop known-site samples whose features contain a nodata sentinel.

    A sample sitting on sea (or any other nodata cell) is not a real
    observation of the environment at that site, so including it puts mass in
    the site's ECDF at an impossible value and distorts every probability
    computed against that site.

    Args:
        df: DataFrame of known-site samples.
        feature_cols: feature column names to check.
        sentinels: values to treat as nodata.

    Returns:
        (filtered_df, n_dropped).
    """
    bad = nodata_mask(df[list(feature_cols)].to_numpy(), sentinels).any(axis=1)
    return df[~bad], int(bad.sum())


def raster_band_scales(feature_scales, band_names) -> np.ndarray:
    """One multiplier per raster band from ``{band_name: factor}``.

    Bands not named keep a factor of 1. ``None`` scales nothing. The dict is
    what ``LAMAPDataLoader.applied_feature_scales`` records, so the raster
    cells can be put on the same grid as the site samples the loader scaled.
    """
    if feature_scales is None:
        return np.ones(len(band_names))
    if not isinstance(feature_scales, dict):
        raise ValueError(
            f"feature_scales must be a dict {{band_name: factor}} or None, got "
            f"{feature_scales!r}. 'auto' is resolved by LAMAPDataLoader, whose "
            f"applied_feature_scales is the dict to pass here.")
    unknown = set(feature_scales) - set(band_names)
    if unknown:
        raise ValueError(f"feature_scales names bands that are not in the raster: "
                         f"{sorted(unknown)}. Available: {list(band_names)}")
    return np.array([float(feature_scales.get(n, 1.0)) for n in band_names])


def round_site_features(df, feature_cols):
    """Round known-site samples onto the integer grid the raster cells are on.

    Each site's ECDF is built on contiguous integer support, so a non-integer
    sample has no bin of its own: samples sharing an integer bin overwrite one
    another instead of adding up, and the site's CDF ends below 1. Cells are
    rounded by ``quantize_raster``, and the samples are rounded by the same rule.

    Returns:
        (rounded_df, names of the bands that held non-integer samples).
    """
    values = df[list(feature_cols)].to_numpy(dtype=np.float64)
    rounded = quantize_raster(values)
    changed = ~((rounded == values) | ~np.isfinite(values))
    bands = [c for c, bad in zip(feature_cols, changed.any(axis=0)) if bad]
    if not bands:
        return df, []
    out = df.copy()
    out[list(feature_cols)] = rounded
    return out, bands


def site_raster_agreement(df, data, feature_cols) -> dict:
    """Share of site samples equal to the rounded raster cell they sit on, per band.

    The site samples and the cells must be on one grid: the same raster, the
    same scale factors, the same rounding. A share well below 1 means they are
    not, e.g. a band scaled in the site table but not in the raster, or scaled
    twice. Samples outside the raster (tile mode) and non-finite values are
    ignored. Returns ``{band: share}``, empty when no sample lies inside.
    """
    px = df["px"].to_numpy().astype(np.int64)
    py = df["py"].to_numpy().astype(np.int64)
    inside = (px >= 0) & (px < data.shape[2]) & (py >= 0) & (py < data.shape[1])
    if not inside.any():
        return {}
    cells = quantize_raster(data[:, py[inside], px[inside]])
    shares = {}
    for b, name in enumerate(feature_cols):
        site = df[name].to_numpy(dtype=np.float64)[inside]
        ok = np.isfinite(site) & np.isfinite(cells[b])
        if ok.any():
            shares[name] = float(np.mean(np.abs(site[ok] - cells[b][ok]) <= 0.5))
    return shares


def warn_if_sites_off_raster(shares, min_share: float = 0.9) -> None:
    """Warn about bands whose site samples do not match the raster's cells."""
    off = {b: s for b, s in shares.items() if s < min_share}
    if off:
        import warnings
        lines = [f"  {b}: {100 * s:.0f}% of samples equal their cell" for b, s in off.items()]
        warnings.warn(
            "Site samples and raster cells are not on the same grid for "
            f"{len(off)} band(s):\n" + "\n".join(lines) +
            "\nThe samples were probably scaled differently from the raster. Pass the "
            "loader's applied_feature_scales as feature_scales, so both are scaled alike.",
            UserWarning, stacklevel=3)


def land_mask(raster, sentinels=NODATA_SENTINELS):
    """Boolean mask of cells valid in EVERY band of a (n_bands, h, w) raster.

    Use it to exclude nodata cells from the output surface: without it those
    cells still index into the LUTs and come back with a real probability.
    """
    arr = np.asarray(raster)
    return ~nodata_mask(arr, sentinels).any(axis=0)


def quantize_raster(values):
    """Round raster values onto the integer grid the ECDF lookup assumes.

    Every backend must use this single rule: rounding and truncation disagree
    on a substantial fraction of cells for non-integer bands, placing them in
    different LUT bins.
    """
    return np.round(np.asarray(values, dtype=np.float64))


def check_feature_support(data) -> None:
    """Raise ``ValueError`` if any feature column would push densdf_new
    into a runaway allocation.

    ``data`` is the prepared ``(n_pixels, 3 + n_features)`` array: columns
    0-2 are id/px/py, columns 3+ are the raster feature bands. Call this
    before ECDF / LUT construction so a corrupt raster fails loudly with
    the offending band instead of OOM-killing the process.
    """
    feats = np.asarray(data)[:, 3:]
    for v in range(feats.shape[1]):
        col = feats[:, v]
        col = col[np.isfinite(col)]
        if col.size == 0:
            continue
        span = int(np.ceil(col.max())) - int(np.floor(col.min())) + 1
        if span > _MAX_FEATURE_SUPPORT:
            raise ValueError(
                f"Feature column {v} (raster band {v + 1}) has an integer "
                f"support of {span:,} values (min={col.min():.4g}, "
                f"max={col.max():.4g}). densdf_new would allocate a "
                f"contiguous array that large and OOM the process -- this "
                f"band is almost certainly a corrupt or mis-scaled raster. "
                f"Verify its units and nodata handling before using it as "
                f"a LAMAP feature."
            )


def suggest_feature_scale(sd: float, max_error: float = 0.05) -> int:
    """Smallest power of ten that makes ``max(1, round(sd))`` faithful to ``sd``.

    Returns 1 when no scaling is needed.
    """
    if not np.isfinite(sd) or sd <= 0:
        return 1
    scale = 1
    while scale < 10 ** 12:
        s = sd * scale
        if s >= 1.0 and abs(max(1.0, round(s)) - s) / s <= max_error:
            return scale
        scale *= 10
    return scale


def check_step_resolution(features, feature_names=None, scalar: float = 1.0,
                          ratio_threshold: float = 1.5, warn: bool = True):
    """Report bands whose integration window is distorted by the integer grid.

    LAMAP integrates each band over ``observed +/- step`` on a contiguous
    integer grid, and the floor-based path takes ``step = max(1, round(sd))``
    to match R. For a band whose values are small in their native units the
    ``max(1, ...)`` clamp makes the window wider than the data's own scale:
    a band with ``sd = 0.21`` (Cyprus curvature in native units) gets
    ``step = 1``, integrating over +/-4.7 standard deviations. Such a band returns nearly the same probability at
    every cell, so it stops discriminating and contributes only a constant
    factor.

    This is a property of the units a band is delivered in, not of the
    algorithm, and the fix is to rescale the band (raster and site samples by
    the same factor) when building the feature stack -- not to change the
    grid, which is what R's ``densdf`` defines and what cross-backend
    equivalence is checked against.

    Args:
        features: (n_bands, n_observations) array of known-site feature values,
            the same orientation ``calculate_steps`` takes.
        feature_names: optional names, used in the message.
        scalar: the ``steps_scalar`` the run will use.
        ratio_threshold: report a band when step exceeds this many sd.
        warn: emit a ``UserWarning`` naming the offending bands.

    Returns:
        List of dicts, one per band, with keys ``name``, ``sd``, ``step``,
        ``window_sd_ratio``, ``n_levels``, ``suggested_scale``, ``ok``.
    """
    arr = np.asarray(features, dtype=np.float64)
    report = []
    for i in range(arr.shape[0]):
        col = arr[i][np.isfinite(arr[i])]
        name = feature_names[i] if feature_names is not None else f"band_{i + 1}"
        if col.size < 2:
            continue
        sd = float(np.std(col, ddof=1)) * scalar
        step = max(1.0, round(sd))
        ratio = step / sd if sd > 0 else np.inf
        entry = {
            "name": name,
            "sd": sd,
            "step": step,
            "window_sd_ratio": ratio,
            "n_levels": int(len(np.unique(np.round(col)))),
            "suggested_scale": suggest_feature_scale(sd),
            "ok": bool(ratio <= ratio_threshold),
        }
        report.append(entry)

    bad = [e for e in report if not e["ok"]]
    if bad and warn:
        import warnings
        lines = [
            f"  {e['name']}: sd={e['sd']:.4g}, step={e['step']:.0f} "
            f"(window is {e['window_sd_ratio']:.1f}x sd), "
            f"{e['n_levels']} integer level(s) -- rescale by "
            f"x{e['suggested_scale']}"
            for e in bad
        ]
        warnings.warn(
            "Integration window wider than the data's own scale for "
            f"{len(bad)} band(s); they will barely discriminate between "
            "cells:\n" + "\n".join(lines) +
            "\nLAMAP's ECDF lives on an integer grid, so a band whose sd is "
            "below ~0.5 in its native units has its step clamped to 1 by "
            "max(1, round(sd)). Multiply the band by the suggested factor, in the "
            "raster and the site samples alike, and record the factor with the "
            "output: bake it into the feature stack, or load the sites with "
            "LAMAPDataLoader(feature_scales='auto') and pass its "
            "applied_feature_scales to the backend as feature_scales (CLI: "
            "--feature_scales auto).",
            UserWarning,
            stacklevel=2,
        )
    return report


def unique_in_order(values: np.ndarray) -> np.ndarray:
    """Unique values in order of first appearance, as R's unique().

    Site order is the tie-break between equidistant sites (stable sort), so
    it must follow R's knownsiteCoords() rather than id order: sorting by id
    selects a different k-th neighbour on 11 of 74,009 cells of the 300x300
    Cyprus crop, whose site table is not id-sorted.
    """
    values = np.asarray(values)
    _, first = np.unique(values, return_index=True)
    return values[np.sort(first)]


def known_site_coords(
    site_ids: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray
) -> np.ndarray:
    """
    Calculate site center coordinates for unique site IDs.

    Matches pylamap.utils.known_site_coords but without numba dependency.

    Parameters:
    -----------
    site_ids : np.ndarray
        Array of site identifiers
    x_coords : np.ndarray
        Array of x coordinates
    y_coords : np.ndarray
        Array of y coordinates

    Returns:
    --------
    np.ndarray of site coordinates with columns [site_id, x_center, y_center]
    """
    unique_sites = unique_in_order(site_ids)

    # Build 2D array with [site_id, x, y] using midpoint centroid (min+max)/2
    result = []
    for sid in unique_sites:
        mask = site_ids == sid
        x_center = (x_coords[mask].min() + x_coords[mask].max()) / 2.0
        y_center = (y_coords[mask].min() + y_coords[mask].max()) / 2.0
        result.append([sid, x_center, y_center])

    return np.array(result, dtype=np.float64)


def prepare_data(knownsitedf):
    """
    Prepare input data for LAMAP functions.

    Matches pylamap/utils.py prepare_data but without numba dependency.

    Args:
        knownsitedf: DataFrame with columns [id, x, y, ...features] OR numpy array

    Returns:
        np.ndarray: Contiguous float64 array with same shape as input
    """
    # Handle both pandas DataFrame and numpy array
    if hasattr(knownsitedf, 'iloc'):
        # pandas DataFrame
        arr = knownsitedf.to_numpy()
    else:
        # numpy array
        arr = knownsitedf

    # Ensure data is float dtype and contiguous (matches numba version)
    return np.ascontiguousarray(arr, dtype=np.float64)


def known_site_pcdfs_numpy(data: np.ndarray) -> List:
    """
    Compute per-site PCDFs for all known sites (pure numpy).

    This is the implementation used by the JAX backend. It is not a degraded
    fallback: it is exact to floating-point roundoff against
    ``pylamap.utils.known_site_pcdfs_numba`` (see
    ``tests/test_backends.py::TestNumpyNumbaEcdfEquivalence``), and it is the
    faster choice here. ECDF construction is one-off startup work over
    known-site pixels — not the per-cell hot loop — so Numba's JIT compilation
    costs seconds to save milliseconds, and its warm runtime loses to
    vectorised numpy once the site count grows.

    Args:
        data: (n_pixels, n_cols) float64 array: [id, px, py, features...]

    Returns:
        site_pcdfs: List[List[(n, 3) array]] — [value, pdf, cdf] per variable,
                    matching the first return value of known_site_pcdfs_numba.
    """
    site_ids = data[:, 0].astype(np.int64)
    features = data[:, 3:].astype(np.float64)

    site_pcdfs = []
    for sid in unique_in_order(site_ids):
        site_features = features[site_ids == sid]
        var_pcdfs = []
        for var_idx in range(site_features.shape[1]):
            # Non-finite values (e.g. aspect on flat ground) are excluded from
            # the support but kept in the denominator, as R's table(x)/nobs
            # does, so the CDF ends at the finite fraction rather than at 1.
            all_col = site_features[:, var_idx]
            col = all_col[np.isfinite(all_col)]
            if len(col) == 0:
                var_pcdfs.append(np.zeros((0, 3), dtype=np.float64))
                continue
            uvals, counts = np.unique(col, return_counts=True)
            pdf_obs = counts / len(all_col)

            # Materialise the contiguous integer support [lo, hi] that the
            # R implementation (and densdf_new) assumes.
            lo, hi = int(np.floor(col.min())), int(np.ceil(col.max()))
            size = hi - lo + 1

            idx = (uvals - lo).astype(np.int64)
            if idx.min() < 0 or idx.max() >= size:
                raise ValueError(
                    f"site {sid}, variable {var_idx}: observed values fall "
                    f"outside the derived support [{lo}, {hi}]"
                )

            dens = np.zeros(size, dtype=np.float64)
            dens[idx] = pdf_obs

            pcdf = np.zeros((size, 3), dtype=np.float64)
            pcdf[:, 0] = np.arange(lo, hi + 1, dtype=np.float64)
            pcdf[:, 1] = dens
            pcdf[:, 2] = np.cumsum(dens)
            var_pcdfs.append(pcdf)
        site_pcdfs.append(var_pcdfs)

    return site_pcdfs


def prep_combinations(n: int) -> List:
    """
    Generate combinations for lengths 1..n (pure numpy version).

    This is a simplified version that returns combinations as lists.
    For the full numba-optimized version, use pylamap.utils.prep_combinations.
    """
    from itertools import combinations

    result = []
    for k in range(1, n + 1):
        result.append(list(combinations(range(n), k)))
    return result


def calculate_steps(normalized_data, method='adaptive', scalar=1.0, divisor=2.0, use_pca=False,
                    pca_components=3, integer=False):
    """Calculate integration half-widths (pure numpy version).

    ``integer=True`` reproduces R's ``max(1, round(sd))``: its ECDF does an
    exact integer match, so it needs ``obs +/- step`` on the integer grid. Pass
    it whenever the floor-based LUT is in use (interpolate=False), or the two
    implementations integrate over different windows. The 'std' method uses
    ddof=1 to match R's ``sd()``.
    """

    def _finish(steps):
        steps = np.asarray(steps, dtype=np.float64)
        return np.maximum(1.0, np.round(steps)) if integer else steps

    if method == 'adaptive':
        # Use a fraction of the raster data range
        steps = []
        for i in range(len(normalized_data)):
            data_range = np.nanmax(normalized_data[i]) - np.nanmin(normalized_data[i])
            steps.append(data_range * 0.1)  # 10% of data range as half-width
        return _finish(steps)
    elif method == 'std':
        return _finish(scalar * np.array([np.nanstd(band, ddof=1) for band in normalized_data]))
    elif method == 'quantile':
        steps = []
        for band in normalized_data:
            valid_data = band[np.isfinite(band)]
            if len(valid_data) > 0:
                q05 = np.quantile(valid_data, 0.05)
                q95 = np.quantile(valid_data, 0.95)
                steps.append((q95 - q05) / divisor)
            else:
                steps.append(1.0)  # fallback

        return _finish(steps)
    else:
        if use_pca:
            return _finish([0.1] * pca_components)

        return _finish([0.2] * normalized_data.shape[0])  # Default small half-width


# =============================================================================
# Hyman spline (numpy)
# =============================================================================

def fmm_slopes(cdfs: np.ndarray) -> np.ndarray:
    """
    Initial slopes of the Forsythe-Malcolm-Moler spline on an integer grid:
    a port of fmm_spline() in R's splines.c, the start of
    splinefun(method="hyman"). The end conditions match the third derivative
    to the divided differences of the first and last four knots; a not-a-knot
    start differs everywhere, since the system is global (|dCDF| up to 6e-3 on
    an 8-knot slope CDF, Cyprus crop). Kept in step with
    utils.hyman_monotone_coeffs_numba, which compiled code cannot call.
    """
    y = cdfs.astype(np.float64)
    n = len(y)
    b = np.zeros(n, dtype=np.float64)
    if n < 2:
        return b
    if n < 3:
        b[0] = b[1] = y[1] - y[0]
        return b
    x = np.arange(n, dtype=np.float64)
    c = np.zeros(n, dtype=np.float64)
    d = np.zeros(n, dtype=np.float64)
    nm1 = n - 1
    d[0] = x[1] - x[0]
    c[1] = (y[1] - y[0]) / d[0]
    for i in range(1, nm1):
        d[i]     = x[i + 1] - x[i]
        b[i]     = 2.0 * (d[i - 1] + d[i])
        c[i + 1] = (y[i + 1] - y[i]) / d[i]
        c[i]     = c[i + 1] - c[i]
    b[0]   = -d[0]
    b[nm1] = -d[n - 2]
    c[0]   = 0.0
    c[nm1] = 0.0
    if n > 3:
        c[0]   = c[2] / (x[3] - x[1]) - c[1] / (x[2] - x[0])
        c[nm1] = c[n - 2] / (x[nm1] - x[n - 3]) - c[n - 3] / (x[n - 2] - x[n - 4])
        c[0]   = c[0] * d[0] * d[0] / (x[3] - x[0])
        c[nm1] = -c[nm1] * d[n - 2] * d[n - 2] / (x[nm1] - x[n - 4])
    for i in range(1, n):
        t    = d[i - 1] / b[i - 1]
        b[i] = b[i] - t * d[i - 1]
        c[i] = c[i] - t * c[i - 1]
    c[nm1] = c[nm1] / b[nm1]
    for i in range(n - 2, -1, -1):
        c[i] = (c[i] - d[i] * c[i + 1]) / b[i]
    b[nm1] = (y[nm1] - y[n - 2]) / d[n - 2] + d[n - 2] * (c[n - 2] + 2.0 * c[nm1])
    for i in range(nm1):
        b[i] = (y[i + 1] - y[i]) / d[i] - d[i] * (c[i + 1] + 2.0 * c[i])
    return b


def hyman_slopes(cdfs: np.ndarray) -> np.ndarray:
    """
    Hyman (1983) monotone tangents on an integer grid: FMM slopes filtered as
    in stats:::hyman_filter. Each knot's slope is clamped to
    [0, 3*min(|S0|, |S1|)] (or the mirrored interval when decreasing), where
    S0 and S1 are the secants either side of the knot, so it is zero wherever
    an adjacent segment is flat.
    """
    n = len(cdfs)
    if n < 2:
        return np.zeros(n, dtype=np.float64)

    delta = np.diff(cdfs.astype(np.float64))
    m     = fmm_slopes(cdfs)
    for i in range(n):
        s0  = delta[0] if i == 0 else delta[i - 1]
        s1  = delta[n - 2] if i == n - 1 else delta[i]
        t1  = min(abs(s0), abs(s1))
        sig = s1 if s0 * s1 > 0.0 else m[i]
        if sig >= 0.0:
            m[i] = min(max(0.0, m[i]), 3.0 * t1)
        else:
            m[i] = max(min(0.0, m[i]), -3.0 * t1)
    return m


def hyman_coefficients(cdfs: np.ndarray) -> np.ndarray:
    """
    Hyman (1983) monotone cubic coefficients per unit interval, as R's
    splinefun(method="hyman"): p(t) = a + t*(b + t*(c + t*d)), t = x - floor(x).

    Returns: (n-1, 4) float64 array of [a, b, c, d] per interval.
    """
    n = len(cdfs)
    if n < 2:
        return np.zeros((max(0, n - 1), 4), dtype=np.float64)

    delta = np.diff(cdfs.astype(np.float64))
    m     = hyman_slopes(cdfs)

    a = cdfs[:-1].astype(np.float64)
    b = m[:-1]
    c = 3.0 * delta - 2.0 * m[:-1] - m[1:]
    d = -2.0 * delta + m[:-1] + m[1:]
    return np.stack([a, b, c, d], axis=1)
