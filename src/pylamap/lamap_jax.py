"""
JAX Implementation of LAMAP

Key insight: features are rounded integers (densdf_new guarantees contiguous
integer support [min, min+1, ..., max]). This enables O(1) ECDF lookup via
direct array indexing instead of O(n) boolean matching or O(log n) searchsorted.

Data flow:
  1. build_integer_luts()  - called ONCE at startup (NumPy, not JAX)
  2. compute_lamap_jax()   - called per PBO step (fully JIT-compiled)
  3. compute_lamap_batch() - processes many cells at once via vmap

Algorithm (matching lamap_log_space in pylamap/lamap.py):
  - Per site: log_prob = sum(log(mass_i)) over features  [log-space product]
  - Optionally weight: log_prob += log(weight)
  - Combine sites: union = 1 - prod(1 - exp(log_prob_i))  [inclusion-exclusion]
    evaluated as -expm1(sum(log1p(-exp(log_prob_i)))), so that a union far
    below float32's spacing at 1 is not rounded to 0; score="neg_log_complement"
    returns -sum(log1p(-exp(log_prob_i))) = -log(1 - union) instead, which ranks
    cells as the union does but does not saturate at 1.

Interpolation modes (compile-time flag in make_lamap_fn):
  interpolate=False (default):
    CDF evaluated at floor(obs ± step) via direct integer index — O(1).
    Matches pylamap/jecdf.py jdensity(interpolate=False).

  interpolate=True:
    CDF evaluated via Hyman (1983) monotone cubic spline at the continuous
    endpoint obs ± step. Still O(1) because the integer grid means the interval
    index is idx = floor(x) - min (no searchsorted needed).

    Algorithm: R's FMM spline followed by R's Hyman filter
    (utils_common.hyman_coefficients), matching splinefun(method="hyman").
"""

import functools
import json
import logging
import jax
import jax.numpy as jnp
import numpy as np
from typing import NamedTuple, List

from pylamap.utils_common import hyman_coefficients
import time

logger = logging.getLogger(__name__)

#: Bands x widest integer range above which the Numba backend can be faster at small k.
WIDE_LUT_CELLS = 30_000


# =============================================================================
# Integer LUT: Build once at startup (pure NumPy, not JAX)
# =============================================================================

class IntegerLUTs(NamedTuple):
    """
    Pre-computed integer lookup tables for all sites x variables.
    All arrays are padded to a fixed size so JAX sees static shapes.

    mins:   (n_sites, n_vars)                  int32  - min integer per site x var
    luts:   (n_sites, n_vars, max_range)       float32 - CDF arrays, 0-padded
                                                         used by interpolate=False
    lens:   (n_sites, n_vars)                  int32  - actual CDF length (max-min+1)
    coeffs: (n_sites, n_vars, max_range-1, 4) float32 - Hyman spline coefficients,
                                                         used by interpolate=True
                                                         0-padded past actual intervals
    """
    mins:   jnp.ndarray   # (n_sites, n_vars)
    luts:   jnp.ndarray   # (n_sites, n_vars, max_range)
    lens:   jnp.ndarray   # (n_sites, n_vars)
    coeffs: jnp.ndarray   # (n_sites, n_vars, max_range-1, 4)


# =============================================================================
# Hyman (1983) monotone cubic spline — build time (pure NumPy)
# =============================================================================

def _hyman_coefficients_np(cdfs: np.ndarray) -> np.ndarray:
    """Hyman spline coefficients (utils_common.hyman_coefficients) as float32
    for the device: (n-1, 4) array of [a, b, c, d] per interval."""
    return hyman_coefficients(cdfs).astype(np.float32)


def build_integer_luts(site_pcdfs) -> IntegerLUTs:
    """
    Build padded integer LUT arrays from known-site ECDF data.

    Args:
        site_pcdfs: Output of known_site_pcdfs_numpy() (equivalently, the first
                    return value of known_site_pcdfs_numba()) — a (typed) List
                    of (typed) Lists of (n, 3) float64 arrays per site/var,
                    with columns [value, pdf, cdf]. Both constructions
                    guarantee contiguous integer values: [min..max].

    Returns:
        IntegerLUTs with JAX arrays, ready to pass into compute_lamap_jax.
        Both luts (for interpolate=False) and coeffs (for interpolate=True)
        are always precomputed; the unused path costs nothing at query time.

    Example:
        site 0, var 0: pcdf[:,0]=[142,...,287], pcdf[:,2]=[0.01,...,1.0]
        -> mins[0,0]=142, luts[0,0,0]=0.01, luts[0,0,1]=cdfs[1], ...
           coeffs[0,0,0]=[a,b,c,d] for interval [142,143], etc.
        Query value=156.7: idx=14, t=0.7, p(0.7)=a+0.7*(b+0.7*(c+0.7*d))
    """
    n_sites = len(site_pcdfs)
    n_vars  = len(site_pcdfs[0])

    max_range = max(
        len(site_pcdfs[s][v])
        for s in range(n_sites)
        for v in range(n_vars)
    )

    mins_np   = np.zeros((n_sites, n_vars),                    dtype=np.int32)
    lens_np   = np.zeros((n_sites, n_vars),                    dtype=np.int32)
    luts_np   = np.zeros((n_sites, n_vars, max_range),         dtype=np.float32)
    coeffs_np = np.zeros((n_sites, n_vars, max_range - 1, 4), dtype=np.float32)

    for s in range(n_sites):
        for v in range(n_vars):
            pcdf = np.asarray(site_pcdfs[s][v])   # (n, 3): [value, pdf, cdf]
            vals = pcdf[:, 0].astype(np.int32)
            cdfs = pcdf[:, 2]
            n    = len(vals)

            mins_np[s, v] = int(vals[0])
            lens_np[s, v] = n
            luts_np[s, v, :n] = cdfs

            hc = _hyman_coefficients_np(cdfs)      # (n-1, 4)
            coeffs_np[s, v, :n - 1] = hc

    return IntegerLUTs(
        mins=jnp.array(mins_np),
        luts=jnp.array(luts_np),
        lens=jnp.array(lens_np),
        coeffs=jnp.array(coeffs_np),
    )


# =============================================================================
# O(1) ECDF lookup — interpolate=False (direct integer indexing)
# =============================================================================

def _gather_lut(site_luts, safe_idx):
    """Direct 3D gather: site_luts[s, v, safe_idx[s, v]] for all s, v."""
    k      = site_luts.shape[0]
    n_vars = site_luts.shape[1]
    s_idx  = jnp.arange(k)[:, None]       # (k, 1)
    v_idx  = jnp.arange(n_vars)[None, :]  # (1, n_vars)
    return site_luts[s_idx, v_idx, safe_idx]  # (k, n_vars)


def query_luts_for_sites(
    raster_cell: jnp.ndarray,  # (n_vars,) integer features
    site_mins:   jnp.ndarray,  # (k, n_vars)
    site_luts:   jnp.ndarray,  # (k, n_vars, max_range)
    site_lens:   jnp.ndarray,  # (k, n_vars)
) -> jnp.ndarray:              # (k, n_vars) CDF values
    """
    O(1) point-CDF lookup for k sites simultaneously.

    idx[s,v] = cell[v] - mins[s,v]  (direct array index, no searchsorted)
    Out-of-support → 0.0.
    """
    max_range = site_luts.shape[2]
    idx        = raster_cell[None, :].astype(jnp.int32) - site_mins  # (k, n_vars)
    in_support = (idx >= 0) & (idx < site_lens)
    safe_idx   = jnp.clip(idx, 0, max_range - 1)
    return jnp.where(in_support, _gather_lut(site_luts, safe_idx), 0.0)


def query_luts_interval_mass(
    raster_cell: jnp.ndarray,  # (n_vars,) integer features
    steps:       jnp.ndarray,  # (n_vars,) float half-widths
    site_mins:   jnp.ndarray,  # (k, n_vars)
    site_luts:   jnp.ndarray,  # (k, n_vars, max_range)
    site_lens:   jnp.ndarray,  # (k, n_vars)
) -> jnp.ndarray:              # (k, n_vars) interval mass values
    """
    O(1) interval-mass lookup for k sites — interpolate=False.

    Matches jdensity(interpolate=False) in pylamap/jecdf.py:
        mass = CDF(floor(obs+step)) - CDF(floor(obs-step))
    """
    max_range = site_luts.shape[2]
    cell_f    = raster_cell[None, :].astype(jnp.float32)   # (1, n_vars)
    st_f      = steps[None, :].astype(jnp.float32)          # (1, n_vars)

    idx_hi = jnp.floor(cell_f + st_f).astype(jnp.int32) - site_mins  # (k, n_vars)
    idx_lo = jnp.floor(cell_f - st_f).astype(jnp.int32) - site_mins

    safe_hi = jnp.clip(idx_hi, 0, max_range - 1)
    cdf_hi  = _gather_lut(site_luts, safe_hi)
    cdf_hi  = jnp.where(idx_hi >= site_lens, 1.0, cdf_hi)
    cdf_hi  = jnp.where(idx_hi < 0,          0.0, cdf_hi)

    safe_lo = jnp.clip(idx_lo, 0, max_range - 1)
    cdf_lo  = _gather_lut(site_luts, safe_lo)
    cdf_lo  = jnp.where(idx_lo >= site_lens, 1.0, cdf_lo)
    cdf_lo  = jnp.where(idx_lo < 0,          0.0, cdf_lo)

    # R findOverlap case 6 (obs_min >= support max): no mass, including at
    # equality, where 1 - CDF(max) would leak the mass of non-finite samples.
    at_or_above = idx_lo >= site_lens - 1
    cdf_lo  = jnp.where(at_or_above, 1.0, cdf_lo)
    cdf_hi  = jnp.where(at_or_above, 1.0, cdf_hi)

    return jnp.clip(cdf_hi - cdf_lo, 0.0, 1.0)


# =============================================================================
# O(1) Hyman spline evaluation — interpolate=True
# =============================================================================

def _gather_coeffs(site_coeffs, safe_idx):
    """Gather spline coefficient vectors: site_coeffs[s, v, safe_idx[s,v], :] for all s,v."""
    k      = site_coeffs.shape[0]
    n_vars = site_coeffs.shape[1]
    s_idx  = jnp.arange(k)[:, None]       # (k, 1)
    v_idx  = jnp.arange(n_vars)[None, :]  # (1, n_vars)
    return site_coeffs[s_idx, v_idx, safe_idx]  # (k, n_vars, 4)


def _eval_spline(x_cont, site_mins, site_coeffs, site_lens):
    """
    Evaluate Hyman spline at continuous x for all (k, n_vars) simultaneously.

    x_cont: (k, n_vars) or (1, n_vars) continuous query values (already clamped
            to [min_val, max_val] by the caller).
    Returns: (k, n_vars) CDF values in [0, 1].
    """
    idx      = jnp.floor(x_cont).astype(jnp.int32) - site_mins   # (k, n_vars) interval index
    # Clamp to the site's own last interval [0, lens-2], not the padded width:
    # at x == max the padded interval holds zero coefficients. t is taken
    # from the clamped interval, so x == max evaluates the last interval at
    # t = 1, i.e. CDF(max), as R's splinefun does.
    safe_idx = jnp.clip(idx, 0, jnp.maximum(site_lens - 2, 0))
    t        = x_cont - (site_mins + safe_idx).astype(x_cont.dtype)

    abcd = _gather_coeffs(site_coeffs, safe_idx)                  # (k, n_vars, 4)
    a, b, c, d = abcd[..., 0], abcd[..., 1], abcd[..., 2], abcd[..., 3]

    return jnp.clip(a + t * (b + t * (c + t * d)), 0.0, 1.0)    # Horner


def query_luts_interval_mass_spline(
    raster_cell:  jnp.ndarray,  # (n_vars,) float features
    steps:        jnp.ndarray,  # (n_vars,) float half-widths
    site_mins:    jnp.ndarray,  # (k, n_vars)
    site_coeffs:  jnp.ndarray,  # (k, n_vars, max_range-1, 4)
    site_lens:    jnp.ndarray,  # (k, n_vars)
) -> jnp.ndarray:               # (k, n_vars) interval mass values
    """
    Monotone cubic spline (Hyman (1983)) interval-mass lookup — interpolate=True.

    Endpoints obs ± step are continuous floats (steps = np.std per feature).
    Still O(1): interval index = floor(x) - min (integer grid, no searchsorted).

    Boundary handling (matching pylamap/jecdf.py jdensity(interpolate=True)):
        x < site_min → CDF = 0.0   (entirely below support)
        x > site_max → CDF = 1.0   (entirely above support)
        otherwise    → clamp to [site_min, site_max] then evaluate spline
    """
    cell_f    = raster_cell[None, :].astype(jnp.float32)   # (1, n_vars)
    st_f      = steps[None, :].astype(jnp.float32)          # (1, n_vars)

    x_hi = cell_f + st_f   # (1, n_vars) → broadcasts to (k, n_vars)
    x_lo = cell_f - st_f

    site_min_f = site_mins.astype(jnp.float32)                        # (k, n_vars)
    site_max_f = (site_mins + site_lens - 1).astype(jnp.float32)      # (k, n_vars)

    # Clamp to support before spline evaluation
    x_hi_c = jnp.clip(x_hi, site_min_f, site_max_f)
    x_lo_c = jnp.clip(x_lo, site_min_f, site_max_f)

    cdf_hi = _eval_spline(x_hi_c, site_mins, site_coeffs, site_lens)
    cdf_lo = _eval_spline(x_lo_c, site_mins, site_coeffs, site_lens)

    # Override for completely out-of-support endpoints
    cdf_hi = jnp.where(x_hi > site_max_f, 1.0, cdf_hi)
    cdf_hi = jnp.where(x_hi < site_min_f, 0.0, cdf_hi)
    cdf_lo = jnp.where(x_lo < site_min_f, 0.0, cdf_lo)
    cdf_lo = jnp.where(x_lo > site_max_f, 1.0, cdf_lo)

    # R findOverlap case 6 (obs_min >= support max): no mass, including at
    # equality, where 1 - CDF(max) would leak the mass of non-finite samples.
    at_or_above = x_lo >= site_max_f
    cdf_lo = jnp.where(at_or_above, 1.0, cdf_lo)
    cdf_hi = jnp.where(at_or_above, 1.0, cdf_hi)

    return jnp.clip(cdf_hi - cdf_lo, 0.0, 1.0)


# =============================================================================
# Weighting functions (match pylamap/utils.py weight_uniform / weight_exponential)
# =============================================================================

def weight_uniform_jax(distances: jnp.ndarray, max_dist: float) -> jnp.ndarray:
    """Weight 1 if dist <= max_dist, 0 otherwise — raw distance threshold."""
    return jnp.where(distances <= max_dist, 1.0, 0.0)


def weight_exponential_jax(distances: jnp.ndarray, decay: float, max_dist: float) -> jnp.ndarray:
    """exp((-dist / max_dist) * decay)  — matches weight_exponential in pylamap."""
    return jnp.exp((-distances / max_dist) * decay)


# =============================================================================
# Full LAMAP: single cell (JIT-compiled)
# =============================================================================

# None is unweighted LAMAP, the default of R's lamap(). Any other value
# outside this tuple would compile to the unweighted branch, so it is rejected.
WEIGHTFUNS = (None, "exponential", "uniform")


def _check_weightfun(weightfun) -> None:
    if weightfun not in WEIGHTFUNS:
        raise ValueError(f"weightfun={weightfun!r}; expected one of {WEIGHTFUNS}")


# What the kernel returns per cell. "probability" is LAMAP's union probability.
# "neg_log_complement" is -log(1 - union), a monotone transform of it: in
# float32 the union of many sites rounds to exactly 1 within about 6e-8 of 1,
# which ties the cells of highest potential, while -log(1 - union) keeps them
# apart. It is the score to rank by (AUC, gain, top-q maps) when a surface
# saturates, e.g. with all sites.
SCORES = ("probability", "neg_log_complement")


def _check_score(score) -> None:
    if score not in SCORES:
        raise ValueError(f"score={score!r}; expected one of {SCORES}")


def make_lamap_fn(
    maxsites:    int,
    weightfun:   str | None = None,
    interpolate: bool = False,
    score:       str = "probability",
):
    """
    Returns a JIT-compiled LAMAP function for a fixed maxsites, weightfun,
    interpolate mode and score.

    Args:
        maxsites:    Compile-time constant — number of nearest sites per cell.
                     Must be static for JIT. Pre-compile for each candidate value
                     used in PBO (e.g. [5, 10, 15, 20, 25]) at startup.
        weightfun:   None (default, unweighted as in R) | "exponential" |
                     "uniform" — compile-time branch selector. Each value
                     produces a different compiled kernel.
        interpolate: False — O(1) floor-based CDF lookup (interpolate=False).
                     True  — O(1) Hyman (1983) monotone cubic spline at the
                             continuous endpoint obs ± step. More accurate for
                             CDFs with high local curvature (aspect, curvature,
                             distance maps). Landscape-agnostic.

        score:       "probability" (default) | "neg_log_complement", see SCORES.

    Weight parameters (decay, max_dist) are passed as dynamic inputs at call
    time so changing them in PBO does NOT trigger recompilation.

    Call this once per (maxsites, weightfun, interpolate) combo at startup,
    then reuse across all PBO steps with different weight parameters.
    """
    _check_weightfun(weightfun)
    _check_score(score)

    @jax.jit
    def compute_lamap(
        cell_xy:     jnp.ndarray,   # (2,)
        raster_cell: jnp.ndarray,   # (n_vars,) features (integer or float)
        steps:       jnp.ndarray,   # (n_vars,) float half-widths
        site_coords: jnp.ndarray,   # (n_sites, 2)
        lut_mins:    jnp.ndarray,   # (n_sites, n_vars)
        lut_arrays:  jnp.ndarray,   # (n_sites, n_vars, max_range)      — for interpolate=False
        lut_lens:    jnp.ndarray,   # (n_sites, n_vars)
        lut_coeffs:  jnp.ndarray,   # (n_sites, n_vars, max_range-1, 4) — for interpolate=True
        decay:       jnp.ndarray,   # () scalar — dynamic HP, no recompile on change
        max_dist:    jnp.ndarray,   # () scalar — dynamic HP, 0.0 = per-cell max
    ) -> jnp.ndarray:
        """
        Matches lamap_log_space() in pylamap/lamap.py:
          1. Distances -> select maxsites nearest
          2. Interval-mass lookup: CDF(obs+step) - CDF(obs-step)
             interpolate=False: floor-based O(1) integer index
             interpolate=True:  Hyman spline O(1) at continuous endpoint
          3. Per-site log-probability: sum(log(mass)) over features
          4. Distance weights applied multiplicatively in log space
          5. Union: 1 - prod(1 - exp(log_p_i))
        """
        dists = jnp.linalg.norm(site_coords - cell_xy[None, :], axis=1)  # (n_sites,)

        # top_k selects the k smallest without ordering the rest; argsort sorted
        # all n_sites per cell. Both return them nearest-first and the surfaces
        # are bit-identical, but argsort's cost grows ~28x from 15 to 108 loaded
        # sites against top_k's ~2.9x -- that gap was the site-count penalty.
        neg_nearest, nearest_idx = jax.lax.top_k(-dists, maxsites)
        nearest_dists = -neg_nearest

        site_mins   = lut_mins[nearest_idx]               # (maxsites, n_vars)
        site_luts   = lut_arrays[nearest_idx]             # (maxsites, n_vars, max_range)
        site_lens   = lut_lens[nearest_idx]               # (maxsites, n_vars)
        site_coeffs = lut_coeffs[nearest_idx]             # (maxsites, n_vars, max_range-1, 4)

        # Interval-mass lookup: (maxsites, n_vars)
        if interpolate:
            mass = query_luts_interval_mass_spline(
                raster_cell, steps, site_mins, site_coeffs, site_lens)
        else:
            mass = query_luts_interval_mass(
                raster_cell, steps, site_mins, site_luts, site_lens)

        # Per-site log-probability: sum of log(mass) over features. A band
        # without mass gives log(0) = -inf, so the site contributes exactly 0,
        # as in R; a floor such as 1e-30 would survive the expm1 below as a
        # spurious probability of that order.
        log_probs = jnp.sum(jnp.log(jnp.clip(mass, 0.0, 1.0)), axis=1)  # (maxsites,)

        # Distance weights (log space) — decay/max_dist are dynamic, no recompile
        if weightfun == "exponential":
            effective_max = jnp.where(max_dist > 0.0, max_dist, jnp.max(nearest_dists))
            w = weight_exponential_jax(nearest_dists, decay, effective_max)
        elif weightfun == "uniform":
            # max_dist > 0 is an absolute threshold, matching R's w_uniform;
            # otherwise decay is a fraction of the cell's own neighbourhood
            # radius. Same convention as exponential above. The fraction has
            # no fixed-distance equivalent, so only the absolute form is
            # comparable against R.
            threshold = jnp.where(max_dist > 0.0, max_dist,
                                  decay * jnp.max(nearest_dists))
            w = weight_uniform_jax(nearest_dists, threshold)
        else:  # None — no weighting
            w = jnp.ones(maxsites)

        log_weighted = log_probs + jnp.log(jnp.clip(w, 0.0, 1.0))  # (maxsites,)

        # Union: 1 - prod(1 - exp(log_p_i)). In log space the complement is
        # log_complement = sum log(1 - p_i) <= 0; expm1 keeps a union far below
        # float32's spacing at 1 from rounding to 0.
        log_complement = jnp.sum(jnp.log1p(-jnp.exp(log_weighted)))
        if score == "neg_log_complement":
            return -log_complement
        return -jnp.expm1(log_complement)

    return compute_lamap


# =============================================================================
# Batch version: many cells at once via vmap
# =============================================================================

# Process-wide set of (maxsites, weightfun, interpolate) tuples whose
# kernel has already been compiled. Used by ``par_lamap_jax`` to skip the
# warmup probe (and its print) on subsequent calls.
_COMPILED_KERNELS: set = set()


@functools.lru_cache(maxsize=None)
def make_lamap_batch_fn(
    maxsites:    int,
    weightfun:   str | None = None,
    interpolate: bool = False,
    score:       str = "probability",
):
    """
    Returns a JIT+vmap compiled function that processes a batch of cells.

    decay and max_dist are passed dynamically at call time — changing them
    between PBO steps does NOT trigger recompilation.
    Pass max_dist=0.0 to use per-cell maximum distance (auto).

    Memoised on ``(maxsites, weightfun, interpolate, score)`` so repeated calls
    return the same JIT'd Python object and JAX's compile cache hits
    instead of re-tracing on every active-loop step.
    """
    single_fn = make_lamap_fn(maxsites, weightfun=weightfun, interpolate=interpolate,
                              score=score)

    @jax.jit
    def compute_lamap_batch(
        cell_xys:    jnp.ndarray,   # (n_cells, 2)
        raster_cells: jnp.ndarray,  # (n_cells, n_vars)
        steps:       jnp.ndarray,   # (n_vars,)
        site_coords: jnp.ndarray,   # (n_sites, 2)
        lut_mins:    jnp.ndarray,   # (n_sites, n_vars)
        lut_arrays:  jnp.ndarray,   # (n_sites, n_vars, max_range)
        lut_lens:    jnp.ndarray,   # (n_sites, n_vars)
        lut_coeffs:  jnp.ndarray,   # (n_sites, n_vars, max_range-1, 4)
        decay:       jnp.ndarray,   # () scalar HP
        max_dist:    jnp.ndarray,   # () scalar HP, 0.0 = auto per-cell
    ) -> jnp.ndarray:               # (n_cells,)
        return jax.vmap(
            lambda xy, cell: single_fn(
                xy, cell, steps, site_coords,
                lut_mins, lut_arrays, lut_lens, lut_coeffs,
                decay, max_dist)
        )(cell_xys, raster_cells)

    return compute_lamap_batch


# =============================================================================
# IE (inclusion-exclusion) union variants — for R-equivalence validation
# =============================================================================

def make_lamap_fn_ie(
    maxsites:    int,
    weightfun:   str | None = None,
    interpolate: bool = False,
):
    """
    Same as make_lamap_fn but uses inclusion-exclusion union matching R's
    unionIndependent().  Use this to verify that the union formula is the
    sole source of divergence between R and the standard Python backends.
    """
    _check_weightfun(weightfun)

    @jax.jit
    def compute_lamap_ie(
        cell_xy, raster_cell, steps, site_coords,
        lut_mins, lut_arrays, lut_lens, lut_coeffs, decay, max_dist,
    ):
        dists         = jnp.linalg.norm(site_coords - cell_xy[None, :], axis=1)
        # top_k selects the k smallest without ordering the rest; argsort sorted
        # all n_sites per cell. Both return them nearest-first and the surfaces
        # are bit-identical, but argsort's cost grows ~28x from 15 to 108 loaded
        # sites against top_k's ~2.9x -- that gap was the site-count penalty.
        neg_nearest, nearest_idx = jax.lax.top_k(-dists, maxsites)
        nearest_dists = -neg_nearest

        site_mins   = lut_mins[nearest_idx]
        site_luts   = lut_arrays[nearest_idx]
        site_lens   = lut_lens[nearest_idx]
        site_coeffs = lut_coeffs[nearest_idx]

        if interpolate:
            mass = query_luts_interval_mass_spline(
                raster_cell, steps, site_mins, site_coeffs, site_lens)
        else:
            mass = query_luts_interval_mass(
                raster_cell, steps, site_mins, site_luts, site_lens)

        log_probs = jnp.sum(jnp.log(jnp.clip(mass, 1e-30, 1.0)), axis=1)

        if weightfun == "exponential":
            effective_max = jnp.where(max_dist > 0.0, max_dist, jnp.max(nearest_dists))
            w = weight_exponential_jax(nearest_dists, decay, effective_max)
        elif weightfun == "uniform":
            # Absolute threshold; see matching note in make_lamap_fn.
            threshold = jnp.where(max_dist > 0.0, max_dist,
                                  decay * jnp.max(nearest_dists))
            w = weight_uniform_jax(nearest_dists, threshold)
        else:
            w = jnp.ones(maxsites)

        log_weighted = log_probs + jnp.log(jnp.clip(w, 1e-30, 1.0))
        probs = jnp.exp(log_weighted)  # (maxsites,) in probability space

        # Inclusion-exclusion union via elementary symmetric polynomial DP.
        # e[k] = sum of all products of k-element subsets of probs.
        e_init = jnp.zeros(maxsites + 1).at[0].set(1.0)

        def scan_body(e, p_i):
            # right-shift e by 1 (e[k-1] -> position k, position 0 = 0)
            shifted = jnp.pad(e[:-1], (1, 0))
            return e + shifted * p_i, None

        e_final, _ = jax.lax.scan(scan_body, e_init, probs)

        # Σ(-1)^(k+1) * e[k] for k = 1..maxsites
        k_idx = jnp.arange(1, maxsites + 1)
        signs = jnp.where(k_idx % 2 == 1, 1.0, -1.0)
        return jnp.dot(e_final[1:], signs)

    return compute_lamap_ie


@functools.lru_cache(maxsize=None)
def make_lamap_batch_fn_ie(
    maxsites:    int,
    weightfun:   str | None = None,
    interpolate: bool = False,
):
    """Batch (vmap) version of make_lamap_fn_ie."""
    single_fn = make_lamap_fn_ie(maxsites, weightfun=weightfun, interpolate=interpolate)

    @jax.jit
    def compute_lamap_batch_ie(
        cell_xys, raster_cells, steps, site_coords,
        lut_mins, lut_arrays, lut_lens, lut_coeffs, decay, max_dist,
    ):
        return jax.vmap(
            lambda xy, cell: single_fn(
                xy, cell, steps, site_coords,
                lut_mins, lut_arrays, lut_lens, lut_coeffs,
                decay, max_dist)
        )(cell_xys, raster_cells)

    return compute_lamap_batch_ie


# =============================================================================
# Test data helpers
# =============================================================================

def make_integer_test_data(n_sites: int, n_vars: int, rng: np.random.Generator):
    """
    Generate realistic integer PCDF data matching densdf_new output.

    Each site x variable has a contiguous integer range with a valid CDF.
    Includes flat segments (zero-density integers) to exercise the Hyman
    spline flat-segment edge case.

    Returns:
        site_pcdfs: list of lists of (n, 3) float64 arrays [value, pdf, cdf],
                    matching the format of known_site_pcdfs_numba() output.
    """
    site_pcdfs = []
    for _ in range(n_sites):
        var_pcdfs = []
        for _ in range(n_vars):
            lo = int(rng.integers(50, 200))
            hi = int(rng.integers(lo + 10, lo + 300))
            values = np.arange(lo, hi + 1, dtype=np.float64)
            raw = rng.random(len(values))
            raw[raw < 0.7] = 0.0   # ~70 % of bins have zero density
            if raw.sum() == 0:
                raw[0] = 1.0
            pdf  = raw / raw.sum()
            cdfs = np.cumsum(pdf)
            var_pcdfs.append(np.column_stack([values, pdf, cdfs]))
        site_pcdfs.append(var_pcdfs)
    return site_pcdfs


# =============================================================================
# Production entry point — mirrors par_lamap_numba interface
# =============================================================================

# =============================================================================
# Reusable HP-independent build context
# =============================================================================

class LamapJaxContext(NamedTuple):
    """Reusable pieces of par_lamap_jax that are HP-independent.

    For PBO experiments where many configs share the same dataset
    (knownsite df, raster, normalization), building these once and passing
    them via ``par_lamap_jax(context=...)`` skips the raster I/O + ECDF/LUT
    construction + cell-array packing on every call. On a 5M-cell raster
    with a few dozen sites, this saves ~0.4-0.5 s per call (10-15% of a
    20-second LAMAP run).

    HP-dependent pieces NOT in the context (selected per call):
      - maxsites, weightfun, weightparams, interpolate (kernel selection)
      - steps_arr when the explicit ``steps=`` override is in use

    ``steps_by_method`` holds one precomputed ``jnp.array`` per allowed
    ``steps_method`` ('std', 'adaptive', 'quantile') so the active loop
    never recomputes them.
    """
    data:           np.ndarray   # (n_bands, H, W) float32 (post-normalisation)
    output_profile: dict
    height:         int
    width:          int
    cell_xys:       "jax.Array"  # (n_cells, 2) float32   — land cells only when masked
    cell_feats:     "jax.Array"  # (n_cells, n_bands) int32
    luts:           IntegerLUTs
    site_coords:    "jax.Array"  # (n_sites, 2) float32
    steps_by_method: dict        # {'std': jnp.ndarray, 'adaptive': ..., 'quantile': ...}
    land_idx:       "np.ndarray | None" = None   # flat indices of the computed cells
    steps_scalar:   float = 1.0  # the scalar the cached 'std' steps were computed with
    feature_scales: "dict | None" = None   # per-band factors applied to the raster cells


def build_lamap_context(
    df,
    raster_path: str,
    normalization=None,
    steps_methods=('std', 'adaptive', 'quantile'),
    steps_scalar: float = 1.0,
    mask_nodata: bool = True,
    feature_scales: "dict | None" = None,
) -> LamapJaxContext:
    """Build the HP-independent context for ``par_lamap_jax``.

    Performs the raster read + normalisation, the knownsite ECDF/LUT
    construction, the cell-array packing, and one ``steps_arr`` per
    requested ``steps_method``. Pass the returned object as
    ``par_lamap_jax(..., context=ctx)`` in every active-loop call.

    ``mask_nodata`` (default True) excludes cells carrying a nodata sentinel in
    any band. Such cells lie outside the study area but still index into the
    LUTs and return a finite probability, so an unmasked surface assigns
    archaeological potential to nodata regions (sea, in the Cyprus raster).
    ``land_idx`` records the retained flat cell indices so the caller can
    scatter results back onto the full grid.

    ``feature_scales`` (``{band_name: factor}``) multiplies raster bands before
    they are rounded, so that the cells sit on the grid of site samples scaled
    by the same factors, e.g. ``LAMAPDataLoader.applied_feature_scales``.
    """
    import rasterio
    from pylamap.common import normalize_array
    from pylamap.utils_common import (
        prepare_data, known_site_coords, calculate_steps, known_site_pcdfs_numpy,
        quantize_raster,
    )

    from pylamap.io import read_band_names
    from pylamap.utils_common import (
        feature_columns, raster_band_scales, round_site_features,
        site_raster_agreement, warn_if_sites_off_raster,
    )

    # --- Load + scale + normalize raster ---
    with rasterio.open(raster_path) as src:
        data = src.read()
        output_profile = src.profile.copy()
    scales = raster_band_scales(feature_scales, read_band_names(raster_path))
    if np.any(scales != 1.0):
        data = data * scales[:, None, None].astype(data.dtype)
    for i in range(data.shape[0]):
        data[i] = normalize_array(data[i], method=normalization)
    n_bands, height, width = data.shape

    # --- Prepare knownsite data ---
    if hasattr(df, "columns"):
        bands = feature_columns(df)
        df, unrounded = round_site_features(df, bands)
        if unrounded:
            logger.warning(f"[JAX]   Site samples rounded to integers on {unrounded}; "
                           f"the ECDF needs integer samples, as the cells are rounded.")
        if normalization is None:
            warn_if_sites_off_raster(site_raster_agreement(df, data, bands))
    prepared = prepare_data(df)
    ksite_features = prepared[:, 3:]

    # Reject corrupt / mis-scaled feature bands before ECDF construction.
    # densdf_new materialises a contiguous integer array over each
    # feature's [min, max], so a band of garbage values (e.g. a distance
    # raster storing ~1e10 instead of metres) silently OOM-kills the
    # process. Fail loudly, naming the offending band, instead.
    from pylamap.utils_common import check_feature_support
    check_feature_support(prepared)

    # Report bands whose step is clamped to 1 by the integer grid, which makes
    # them integrate over far more than their own spread and stop
    # discriminating. Diagnostic only: rescaling is the caller's decision,
    # because the factor has to reach every backend and be recorded with the
    # surface.
    from pylamap.utils_common import check_step_resolution, feature_columns
    check_step_resolution(ksite_features.T,
                          feature_names=(feature_columns(df)
                                         if hasattr(df, "columns") else None),
                          scalar=steps_scalar)

    # --- Build site_pcdfs (pure numpy; the JAX path never needs numba) ---
    # One-off startup work over known-site pixels, so numba's JIT would cost
    # seconds to save milliseconds. See known_site_pcdfs_numpy's docstring.
    site_pcdfs = known_site_pcdfs_numpy(prepared)

    luts = build_integer_luts(site_pcdfs)
    coords_arr = known_site_coords(prepared[:, 0], prepared[:, 1], prepared[:, 2])
    site_coords = jnp.array(coords_arr[:, 1:].astype(np.float32))

    # --- Cell arrays (same for every call) ---
    bands_flat = data.reshape(n_bands, -1).T
    rows, cols = np.mgrid[0:height, 0:width]
    cell_xys_np = np.stack([cols.ravel(), rows.ravel()], axis=1).astype(np.float32)
    # Round, not truncate: astype(int32) alone truncates toward zero and puts a
    # large fraction of non-integer cells in a different LUT bin than R.
    # Kept in float until after masking: rasters that encode nodata as NaN have
    # no int32 representation for it, and casting NaN is undefined.
    cell_feats_f = quantize_raster(bands_flat)

    land_idx = None
    if mask_nodata:
        from pylamap.utils_common import land_mask
        land_idx = np.flatnonzero(land_mask(data))
        if land_idx.size < cell_xys_np.shape[0]:
            cell_xys_np  = cell_xys_np[land_idx]
            cell_feats_f = cell_feats_f[land_idx]
            logger.info(f"[JAX]   Land cells: {land_idx.size:,} / {height * width:,} "
                        f"({100 * land_idx.size / (height * width):.1f}%) — nodata excluded")
        else:
            land_idx = None   # nothing masked; keep the dense fast path
    if land_idx is None:
        # Nothing removed nodata, so give it a defined value rather than
        # whatever the undefined NaN->int32 cast produces.
        cell_feats_f = np.nan_to_num(cell_feats_f, nan=0.0,
                                     posinf=0.0, neginf=0.0)
    cell_feats_np = cell_feats_f.astype(np.int32)

    cell_xys   = jnp.array(cell_xys_np)
    cell_feats = jnp.array(cell_feats_np)

    # --- Precompute steps_arr per method ---
    # Cached per (method, integer). interpolate is a per-call choice, so both
    # variants are precomputed: the floor-based LUT needs R's integer steps,
    # the spline path needs the continuous ones.
    steps_by_method = {}
    for method in steps_methods:
        for integer in (False, True):
            arr = calculate_steps(
                ksite_features.T, method=method, scalar=steps_scalar,
                use_pca=False, integer=integer,
            ).astype(np.float32)
            steps_by_method[(method, integer)] = jnp.array(arr)

    return LamapJaxContext(
        data=data,
        output_profile=output_profile,
        height=height,
        width=width,
        cell_xys=cell_xys,
        cell_feats=cell_feats,
        luts=luts,
        site_coords=site_coords,
        steps_by_method=steps_by_method,
        land_idx=land_idx,
        steps_scalar=float(steps_scalar),
        feature_scales=feature_scales,
    )


def _to_grid(surface_flat, land_idx, height, width):
    """Lay a flat result back onto the (height, width) grid.

    With masking off, land_idx is None and this is a plain reshape. With it on,
    surface_flat holds only the computed cells; everything else becomes NaN so
    a nodata cell is visibly absent rather than carrying a plausible value.
    """
    if land_idx is None:
        return surface_flat.reshape(height, width)
    full = np.full(height * width, np.nan, dtype=np.float32)
    full[land_idx] = surface_flat
    return full.reshape(height, width)


def par_lamap_jax(
    df,
    raster_path: str,
    output_path: str,
    maxsites,
    weightfun=None,
    weightparams=None,
    interpolate: bool = False,
    nosupport: float = 0.0,
    steps_method: str = 'std',
    steps_scalar: float = 1.0,
    steps=None,
    normalization=None,
    save_surface: bool = True,
    context: "LamapJaxContext | None" = None,
    mask_nodata: bool = True,
    feature_scales: "dict | None" = None,
    score: str = "probability",
    **kwargs,   # absorb unused Numba-only params (num_workers, pca, etc.)
):
    """
    JAX equivalent of par_lamap_numba — runs LAMAP over an entire raster.

    Args:
        df:           knownsite DataFrame with columns [id, px, py, features...]
        raster_path:  Path to multi-band raster TIF (features must match df columns)
        output_path:  Where to write the output surface TIF
        maxsites:     Max nearest sites per cell (None = all)
        weightfun:    'exponential' | 'uniform' | None
        weightparams: [rate] or [rate, max_dist]. rate is the decay for
                      'exponential' and a fraction of the neighbourhood radius
                      for 'uniform'; max_dist, when > 0, sets that radius in
                      absolute distance instead of taking it per cell.
        interpolate:  True = Hyman spline; False = floor-based O(1) (default, matches R)
        nosupport:    Value for out-of-support cells (unused by JAX; kept for API compat)
        steps_method: 'std' (default) | 'adaptive' | ...
        steps:        Explicit steps array (overrides steps_method when provided)
        normalization: None (default, matches R) | 'minmax' | 'standard'
        save_surface: If True, write surface TIF to output_path
        feature_scales: {band_name: factor} applied to the raster cells before
                      rounding; the site samples in df must carry the same
                      factors (LAMAPDataLoader.applied_feature_scales). Written
                      to the output's tags.
        score:        "probability" (default), LAMAP's union probability, or
                      "neg_log_complement", -log(1 - probability), which ranks
                      cells identically but does not saturate at 1 in float32.
                      Rank by it (AUC, gain, top-q maps) when many cells reach
                      1, e.g. with all sites. Written to the output's tags.

    Returns:
        (surface, output_profile) — numpy (H, W) float32 array and rasterio profile
    """
    import rasterio
    import time as _time

    if weightparams is None:
        weightparams = np.array([0.5])

    # --- Build or reuse the HP-independent context ---
    if context is None:
        ctx = build_lamap_context(
            df,
            raster_path=raster_path,
            normalization=normalization,
            steps_methods=(steps_method,) if steps is None else (),
            steps_scalar=steps_scalar,
            mask_nodata=mask_nodata,
            feature_scales=feature_scales,
        )
        logger.info(f"[JAX]   LUT build: shape={ctx.luts.luts.shape}")
    else:
        ctx = context
        if feature_scales is not None and feature_scales != ctx.feature_scales:
            raise ValueError(
                f"feature_scales {feature_scales} differ from those the context was "
                f"built with ({ctx.feature_scales}); build a new context.")

    output_profile = ctx.output_profile
    height         = ctx.height
    width          = ctx.width
    luts           = ctx.luts
    site_coords    = ctx.site_coords
    cell_xys       = ctx.cell_xys
    cell_feats     = ctx.cell_feats

    # --- Steps ---
    if steps is not None:
        steps_jax = jnp.array(np.asarray(steps, dtype=np.float32))
    elif ((steps_method, not interpolate) in ctx.steps_by_method
          and (steps_method != 'std' or steps_scalar == ctx.steps_scalar)):
        steps_jax = ctx.steps_by_method[(steps_method, not interpolate)]
    else:
        # A method not in the cached set, or 'std' with another scalar than the
        # context's: computed from the same rounded samples the LUTs hold.
        from pylamap.utils_common import (prepare_data, calculate_steps, feature_columns,
                                          round_site_features)
        if hasattr(df, "columns"):
            df, _ = round_site_features(df, feature_columns(df))
        ksite_features = prepare_data(df)[:, 3:]
        steps_arr = calculate_steps(
            ksite_features.T, method=steps_method, scalar=steps_scalar,
            use_pca=False, integer=not interpolate,
        ).astype(np.float32)
        steps_jax = jnp.array(steps_arr)
    logger.info(f"[JAX] Steps: {np.asarray(steps_jax)}")

    # --- Compile + run ---
    n_sites = luts.luts.shape[0]
    jax_maxsites = min(maxsites, n_sites) if maxsites is not None else n_sites

    # JAX's runtime grows with the lookup-table width (bands x widest integer
    # range), Numba's with k. In the band benchmark Numba overtook JAX only for
    # small k and wide tables (12 bands, range 4,413: 8.2 against 11.7 s at
    # k = 15; 8 bands, range 3,272, JAX still faster).
    n_vars, lut_width = int(luts.luts.shape[1]), int(luts.luts.shape[2])
    if maxsites is not None and jax_maxsites <= 20 and n_vars * lut_width > WIDE_LUT_CELLS:
        logger.warning(
            f"Wide lookup tables ({n_vars} bands, widest integer range {lut_width:,}): "
            f"for k = {jax_maxsites} the Numba backend may be faster "
            f"(par_lamap_numba, or --backend numba).")
    wfun = None if (weightfun is None or weightfun == "none") else weightfun
    _check_score(score)
    batch_fn = make_lamap_batch_fn(jax_maxsites, weightfun=wfun, interpolate=interpolate,
                                   score=score)

    decay_val    = jnp.array(float(weightparams[0]), dtype=jnp.float32)
    max_dist_val = jnp.array(
        float(weightparams[1]) if len(weightparams) > 1 else 0.0,
        dtype=jnp.float32,
    )

    # Skip the warmup probe (and its print) if this (maxsites, weightfun,
    # interpolate) kernel was already compiled in this process — JAX has
    # the trace cached, so the first real call is fast.
    kernel_key = (int(jax_maxsites), str(wfun), bool(interpolate), score)
    if kernel_key not in _COMPILED_KERNELS:
        logger.info(f"[JAX] Compiling kernel for {kernel_key}...")
        batch_fn(cell_xys[:10], cell_feats[:10], steps_jax, site_coords,
                 luts.mins, luts.luts, luts.lens, luts.coeffs,
                 decay_val, max_dist_val).block_until_ready()
        _COMPILED_KERNELS.add(kernel_key)

    # Chunked vmap to bound peak memory. The dominant intermediate inside
    # the compiled kernel is the (chunk, n_sites) distance tensor from
    # ``site_coords - cell_xy[None,:]`` — running the full raster at once
    # OOMs on ampere_gpu / 32G allocations for Sagalassos-scale grids.
    # Override via ``PYLAMAP_JAX_CHUNK`` (set 0 to disable chunking).
    import os as _os
    try:
        chunk_size = int(_os.environ.get('PYLAMAP_JAX_CHUNK', '200000'))
    except ValueError:
        chunk_size = 200_000
    n_cells = int(cell_xys.shape[0])

    logger.info(f"[JAX] Running on {height}×{width} = {n_cells:,} cells "
                f"(maxsites={jax_maxsites}, "
                f"chunk={chunk_size if chunk_size > 0 else 'none'})...")
    t1 = _time.perf_counter()

    if chunk_size <= 0 or chunk_size >= n_cells:
        surface_flat = batch_fn(cell_xys, cell_feats, steps_jax, site_coords,
                                luts.mins, luts.luts, luts.lens, luts.coeffs,
                                decay_val, max_dist_val).block_until_ready()
        surface = _to_grid(np.array(surface_flat, dtype=np.float32),
                           ctx.land_idx, height, width)
    else:
        surface_flat_np = np.empty(n_cells, dtype=np.float32)
        last_report = t1
        for start in range(0, n_cells, chunk_size):
            end = min(start + chunk_size, n_cells)
            chunk = batch_fn(
                cell_xys[start:end], cell_feats[start:end], steps_jax, site_coords,
                luts.mins, luts.luts, luts.lens, luts.coeffs,
                decay_val, max_dist_val,
            ).block_until_ready()
            surface_flat_np[start:end] = np.asarray(chunk, dtype=np.float32)
            del chunk
            now = _time.perf_counter()
            if now - last_report > 10.0 or end == n_cells:
                logger.info(f"[JAX]   {end:,}/{n_cells:,} cells "
                            f"({end/n_cells*100:.1f}%, t={now-t1:.1f}s)")
                last_report = now
        surface = _to_grid(surface_flat_np, ctx.land_idx, height, width)

    logger.info(f"[JAX] Done in {_time.perf_counter()-t1:.2f}s")

    if save_surface:
        output_profile.update(dtype=rasterio.float32, count=1, compress='lzw')
        # The profile is inherited from the input raster. When that raster is
        # untiled, GDAL still reports blockxsize/blockysize, but rejects them
        # on write unless TILED=YES — so an untiled input would emit a
        # CPLE_IllegalArg warning on every save. Drop them and let GDAL choose.
        if not output_profile.get('tiled', False):
            output_profile.pop('blockxsize', None)
            output_profile.pop('blockysize', None)
        with rasterio.open(output_path, 'w', **output_profile) as dst:
            dst.write(surface, 1)
            dst.update_tags(pylamap_score=score)
            if ctx.feature_scales:
                dst.update_tags(pylamap_feature_scales=json.dumps(ctx.feature_scales))
        logger.info(f"[JAX] Surface saved to {output_path}")

    return surface, output_profile


def detect_backend(requested: str) -> str:
    """
    Resolve 'auto' to 'gpu' or 'cpu' based on JAX device availability.
    Returns 'gpu' or 'cpu'.
    """
    if requested == 'cpu':
        return 'cpu'
    try:
        gpus = jax.devices('gpu')
        if len(gpus) > 0:
            return 'gpu'
    except Exception:
        pass
    if requested == 'gpu':
        raise RuntimeError(
            "Backend 'gpu' requested but no JAX GPU device found. "
            "Install jax[cuda] or use --backend jax (CPU) or --backend numba."
        )
    return 'cpu'


