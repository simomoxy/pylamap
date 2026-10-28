import numpy as np
import numba as nb
from typing import Dict, List, Optional, Tuple
from numba import types
from pylamap.utils import order_sites, weight, prep_combinations
from pylamap.jecdf import jdensity
from pylamap.union_independent import union_independent_with, union_independent_with_log_space, union_independent_ie


# Define a typed List that will hold 2D arrays of float64 type
jdensities_type = types.ListType(types.Array(types.float64, 2, "C"))
# Define type for list of lists of 2D arrays (for pcdfs structure)
pcdfs_list_type = types.ListType(types.ListType(types.Array(types.float64, 2, "C")))

@nb.njit
def lamap(
    observed: np.ndarray,
    knownsite_pcdfs,          # typed List[List[(n,3) array]] per site/var
    knownsite_integrals,      # typed List[(n_vars,) array] — unused, kept for API compat
    knownsite_interpolated,   # typed List[List[(n-1,4) array]] — Hyman spline coeffs
    knownsite_coords: np.ndarray,
    steps: np.ndarray,
    maxsites: Optional[int],
    weightfun: Optional[str],
    weightparams: Optional[np.ndarray],
    combinations: Optional[List[np.ndarray]],
    nosupport: Optional[float] = np.nan,
    partial: Optional[bool] = True,
    interpolate: Optional[bool] = False,
    spatial_hash=None,
    cell_index=0,
    raster_width=0,
    spatial_hash_grid_size=0,
    maxsites_for_argpartition=None,
) -> float:
    """
    Estimate LAMAP value for a single observation.

    Args:
        observed:               (1, 2+n_vars) array: [[px, py, feat1, ...]]
        knownsite_pcdfs:        per-site typed List of (n,3) arrays [value, pdf, cdf]
        knownsite_integrals:    per-site PDF integrals (unused; kept for API compatibility)
        knownsite_interpolated: per-site Hyman spline coefficients [(n-1,4) per var]
        knownsite_coords:       (n_sites, 3) [id, px, py]
        steps:                  (n_vars,) integration half-widths
        maxsites:               max nearest sites to include (None = all)
        weightfun:              distance weighting: 'exponential' | 'uniform' | None
        weightparams:           parameters for weighting function
        combinations:           pre-computed combinations (unused when None)
        nosupport:              value for out-of-support observations
        partial:                allow partial interval overlap with CDF support
        interpolate:            True = Hyman (1983) cubic spline; False = floor-based O(1)
        spatial_hash:           precomputed spatial hash (None = use all sites)

    Returns:
        LAMAP probability value in [0, 1]
    """
    observed_xy  = observed[:, :2]
    knownsite_xy = knownsite_coords[:, 1:3]
    site_dists   = order_sites(observed_xy, knownsite_xy, spatial_hash, cell_index,
                               raster_width, spatial_hash_grid_size,
                               maxsites_for_argpartition)

    if maxsites is not None:
        sites_included = site_dists[:maxsites, 1].astype(np.int_)
    else:
        sites_included = site_dists[:, 1].astype(np.int_)

    prob_scores = np.zeros(len(sites_included))

    for idx, site_idx in enumerate(sites_included):
        site_idx_int       = int(site_idx)
        pcdfs              = knownsite_pcdfs[site_idx_int]
        site_spline_coeffs = knownsite_interpolated[site_idx_int]

        site_jdensity = jdensity(
            observed=observed[0, 2:],
            steps=steps,
            pcdfs=pcdfs,
            spline_coeffs=site_spline_coeffs,
            sites_included=np.array([site_idx_int]),
            nosupport=nosupport,
            partial=partial,
            interpolate=interpolate,
        )

        diff = site_jdensity[:, 1] - site_jdensity[:, 0]
        prod_val = 1.0
        for val in diff:
            prod_val *= val
        prob_scores[idx] = prod_val

    if weightfun is not None:
        weights = weight(site_dists[:len(prob_scores), 0], weightfun, weightparams)
        prob_scores *= weights

    return union_independent_with(prob_scores)


@nb.njit
def lamap_ie(
    observed: np.ndarray,
    knownsite_pcdfs,
    knownsite_integrals,
    knownsite_interpolated,
    knownsite_coords: np.ndarray,
    steps: np.ndarray,
    maxsites: Optional[int],
    weightfun: Optional[str],
    weightparams: Optional[np.ndarray],
    combinations: Optional[List[np.ndarray]],
    nosupport: Optional[float] = np.nan,
    partial: Optional[bool] = True,
    interpolate: Optional[bool] = False,
    spatial_hash=None,
    cell_index=0,
    raster_width=0,
    spatial_hash_grid_size=0,
    maxsites_for_argpartition=None,
) -> float:
    """Identical to lamap() but uses inclusion-exclusion union (matches R's unionIndependent)."""
    observed_xy  = observed[:, :2]
    knownsite_xy = knownsite_coords[:, 1:3]
    site_dists   = order_sites(observed_xy, knownsite_xy, spatial_hash, cell_index,
                               raster_width, spatial_hash_grid_size,
                               maxsites_for_argpartition)

    if maxsites is not None:
        sites_included = site_dists[:maxsites, 1].astype(np.int_)
    else:
        sites_included = site_dists[:, 1].astype(np.int_)

    prob_scores = np.zeros(len(sites_included))

    for idx, site_idx in enumerate(sites_included):
        site_idx_int       = int(site_idx)
        pcdfs              = knownsite_pcdfs[site_idx_int]
        site_spline_coeffs = knownsite_interpolated[site_idx_int]

        site_jdensity = jdensity(
            observed=observed[0, 2:],
            steps=steps,
            pcdfs=pcdfs,
            spline_coeffs=site_spline_coeffs,
            sites_included=np.array([site_idx_int]),
            nosupport=nosupport,
            partial=partial,
            interpolate=interpolate,
        )

        diff = site_jdensity[:, 1] - site_jdensity[:, 0]
        prod_val = 1.0
        for val in diff:
            prod_val *= val
        prob_scores[idx] = prod_val

    if weightfun is not None:
        weights = weight(site_dists[:len(prob_scores), 0], weightfun, weightparams)
        prob_scores *= weights

    return union_independent_ie(prob_scores)


@nb.njit
def lamap_log_space(
    observed: np.ndarray,
    knownsite_pcdfs,
    knownsite_integrals,
    knownsite_interpolated,
    knownsite_coords: np.ndarray,
    steps: np.ndarray,
    maxsites: Optional[int],
    weightfun: Optional[str],
    weightparams: Optional[np.ndarray],
    combinations: Optional[List[np.ndarray]],
    nosupport: Optional[float] = np.nan,
    partial: Optional[bool] = True,
    interpolate: Optional[bool] = False,
    spatial_hash=None,
    cell_index=0,
    raster_width=0,
    spatial_hash_grid_size=0,
    maxsites_for_argpartition=None,
) -> float:
    """
    Log-space variant of lamap — numerically stable for many sites with small masses.
    Same interface as lamap(); computes log(prod(masses)) per site then log-union.
    """
    observed_xy  = observed[:, :2]
    knownsite_xy = knownsite_coords[:, 1:3]
    site_dists   = order_sites(observed_xy, knownsite_xy, spatial_hash, cell_index,
                               raster_width, spatial_hash_grid_size,
                               maxsites_for_argpartition)

    if maxsites is not None:
        sites_included = site_dists[:maxsites, 1].astype(np.int_)
    else:
        sites_included = site_dists[:, 1].astype(np.int_)

    prob_scores = np.zeros(len(sites_included))

    for idx, site_idx in enumerate(sites_included):
        site_idx_int       = int(site_idx)
        pcdfs              = knownsite_pcdfs[site_idx_int]
        site_spline_coeffs = knownsite_interpolated[site_idx_int]

        site_jdensity = jdensity(
            observed=observed[0, 2:],
            steps=steps,
            pcdfs=pcdfs,
            spline_coeffs=site_spline_coeffs,
            sites_included=np.array([site_idx_int]),
            nosupport=nosupport,
            partial=partial,
            interpolate=interpolate,
        )

        diff         = site_jdensity[:, 1] - site_jdensity[:, 0]
        safe_diff    = np.clip(diff, 1e-300, 1.0)
        prob_scores[idx] = np.sum(np.log(safe_diff))

    if weightfun is not None:
        weights = weight(site_dists[:len(prob_scores), 0], weightfun, weightparams,
                         log_space=True)
        prob_scores += weights

    return union_independent_with_log_space(prob_scores)
