import numpy as np
import numba as nb

training_densities_type = nb.types.Array(nb.float64, 2, 'C')


@nb.njit
def multicdf_numba(observed_min, observed_max, pcdfobj, interpolate=True):
    """
    Compute marginal CDF values or interval masses for each observed variable.

    observed_min, observed_max: arrays of same length
    pcdfobj: list of arrays with shape [n_points, 3] (value, pdf, cdf)
    interpolate: linear interpolation if True
    """
    n_vars = observed_min.shape[0]
    mcdf_vals = np.empty(n_vars)
    
    for i in range(n_vars):
        training_densities_var = pcdfobj[i]
        values = training_densities_var[:, 0]
        cdfs = training_densities_var[:, 2]

        min_val = values[0]
        max_val = values[-1]

        a = observed_min[i]
        b = observed_max[i]

        if interpolate:
            # Clamp to support
            a_clamped = max(a, min_val)
            b_clamped = min(b, max_val)
            # If completely out of support
            if b < min_val:
                mcdf_vals[i] = 0.0
            elif a > max_val:
                mcdf_vals[i] = 1.0
            else:
                # Interval mass using interpolated CDFs
                cdf_a = np.interp(a_clamped, values, cdfs)
                cdf_b = np.interp(b_clamped, values, cdfs)
                mcdf_vals[i] = max(0.0, cdf_b - cdf_a)
        else:
            # Interval mass for discrete points
            left = np.searchsorted(values, a, side='left')
            right = np.searchsorted(values, b, side='right')
            mcdf_vals[i] = (right - left) / max(values.size, 1)

    return mcdf_vals

@nb.njit
def jdensity(observed, steps, pcdfs, spline_coeffs, sites_included,
             nosupport=np.nan, partial=True, interpolate=True):
    """
    Compute interval-mass [CDF(obs-step), CDF(obs+step)] for each variable.

    Args:
        observed:      (n_vars,) float64 observed feature values.
        steps:         (n_vars,) float64 half-widths (std-based, may be non-integer).
        pcdfs:         typed List of (n, 3) arrays [value, pdf, cdf] per var.
        spline_coeffs: typed List of (n-1, 4) Hyman coefficient arrays per var.
                       Required when interpolate=True; pass empty list otherwise.
        interpolate:   False — O(1) floor-based integer index (CDF at floor endpoints).
                       True  — O(1) Hyman (1983) monotone cubic spline at the
                               continuous endpoint. More accurate for CDFs with
                               high local curvature (aspect, curvature, distance maps).
                               Uses precomputed coefficients from spline_coeffs.
                               Matches R's splinefun(method="hyman") exactly.

    Returns: (n_vars, 2) float64 array of [CDF(lo), CDF(hi)] per variable.
    """
    n_variables = observed.shape[0]

    observed_min = observed - steps
    observed_max = observed + steps

    jdensities = np.empty((n_variables, 2))

    for i in range(n_variables):
        training_densities_var = pcdfs[i]
        values = training_densities_var[:, 0]
        cdfs   = training_densities_var[:, 2]

        min_val = values[0]
        max_val = values[-1]

        a = observed_min[i]
        b = observed_max[i]

        if interpolate:
            # Hyman (1983) monotone cubic spline — O(1) on integer grid.
            # idx = floor(x) - min_val; t = x - floor(x); p(t) = a+t*(b+t*(c+t*d))
            coeffs = spline_coeffs[i]   # (n-1, 4)
            n_cdf  = len(cdfs)

            if b < min_val:
                jdensities[i, 0] = 0.0
                jdensities[i, 1] = 0.0
            elif a >= max_val:
                # R findOverlap case 6 (obs_min >= support max): no mass. At
                # a == max_val, 1 - CDF(max) would leak the mass of non-finite
                # samples, which R keeps in the denominator.
                jdensities[i, 0] = 1.0
                jdensities[i, 1] = 1.0
            else:
                # Lower endpoint
                a_c   = max(a, min_val)
                idx_a = int(np.floor(a_c)) - int(min_val)
                idx_a = min(idx_a, n_cdf - 2)   # clamp to valid interval
                t_a   = a_c - (min_val + idx_a)
                ca    = coeffs[idx_a]
                jdensities[i, 0] = min(1.0, max(0.0,
                    ca[0] + t_a * (ca[1] + t_a * (ca[2] + t_a * ca[3]))))
                # R partial=TRUE: obs_min below support → lo = 0.0
                # (multicdf returns nosupport=0 for out-of-support, not spline(min_val))
                if a < min_val:
                    jdensities[i, 0] = 0.0

                # Upper endpoint
                b_c   = min(b, max_val)
                idx_b = int(np.floor(b_c)) - int(min_val)
                # t from the clamped interval: b_c == max_val evaluates the
                # last interval at t = 1, i.e. CDF(max), as R's splinefun does.
                idx_b = min(idx_b, n_cdf - 2)
                t_b   = b_c - (min_val + idx_b)
                cb    = coeffs[idx_b]
                jdensities[i, 1] = min(1.0, max(0.0,
                    cb[0] + t_b * (cb[1] + t_b * (cb[2] + t_b * cb[3]))))
                # R partial=TRUE: obs_max above support → hi = 1.0
                if b > max_val:
                    jdensities[i, 1] = 1.0

        else:
            # Discrete interval mass — O(1) integer index (interpolate=False).
            # densdf_new guarantees contiguous integer values: [min_val..max_val].
            idx_a = int(np.floor(a)) - int(min_val)
            idx_b = int(np.floor(b)) - int(min_val)

            # R findOverlap case 6 (obs_min >= support max): no mass, including
            # at equality, where 1 - CDF(max) would otherwise leak the mass of
            # non-finite samples that R keeps in the denominator.
            if idx_a >= len(cdfs) - 1:
                jdensities[i, 0] = 1.0
                jdensities[i, 1] = 1.0
                continue

            if idx_a < 0:
                jdensities[i, 0] = 0.0
            elif idx_a >= len(cdfs):
                jdensities[i, 0] = 1.0
            else:
                jdensities[i, 0] = cdfs[idx_a]

            if idx_b < 0:
                jdensities[i, 1] = 0.0
            elif idx_b >= len(cdfs):
                jdensities[i, 1] = 1.0
            else:
                jdensities[i, 1] = cdfs[idx_b]

    return jdensities


