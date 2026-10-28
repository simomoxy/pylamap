import numpy as np
import numba as nb
from typing import List, Tuple

# Argparse helpers live in utils_common so the CLI can build its parser
# without importing numba. Re-exported here for backwards compatibility.
from pylamap.utils_common import int_or_none, str_to_none, str2bool


@nb.njit
def calculate_site_coords(x_vals: np.ndarray, y_vals: np.ndarray) -> Tuple[float, float]:
    """
    Calculate the center coordinates for a site.
    
    Parameters:
    -----------
    x_vals : np.ndarray
        Array of x coordinates
    y_vals : np.ndarray
        Array of y coordinates
    
    Returns:
    --------
    Tuple of (x_center, y_center)
    """
    x_center = (np.min(x_vals) + np.max(x_vals)) / 2
    y_center = (np.min(y_vals) + np.max(y_vals)) / 2
    return x_center, y_center

@nb.njit
def known_site_coords(
    site_ids: np.ndarray, 
    x_coords: np.ndarray, 
    y_coords: np.ndarray
) -> np.ndarray:
    """
    Calculate site center coordinates for unique site IDs.
    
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
    # Manual implementation of unique and inverse indices
    unique_sites = np.zeros(0, dtype=site_ids.dtype)
    sites_mask = np.zeros(len(site_ids), dtype=np.bool_)
    
    for i, site_id in enumerate(site_ids):
        if not np.any(unique_sites == site_id):
            unique_sites = np.append(unique_sites, site_id)
            sites_mask[i] = True

    # First-appearance order, as R's unique() in knownsiteCoords(). The site
    # index breaks ties between equidistant sites (stable sort), so sorting by
    # id here selects a different k-th neighbour than R whenever the input is
    # not already id-sorted (11 of 74,009 cells on the 300x300 Cyprus crop).
    # get_unique_ids must use the same order so coordinates and ECDFs pair up.

    # Preallocate output array
    site_coords = np.zeros((len(unique_sites), 3), dtype=x_coords.dtype)
    
    # Calculate center coordinates for each unique site
    for i, site_id in enumerate(unique_sites):
        # Find indices for current site
        site_mask = site_ids == site_id
        site_x = x_coords[site_mask]
        site_y = y_coords[site_mask]
        
        # Calculate and store site coordinates
        x_center, y_center = calculate_site_coords(site_x, site_y)
        site_coords[i] = [site_id, x_center, y_center]
    
    return site_coords


@nb.njit
def get_unique_ids(data):
    """
    Get unique IDs from data array
    
    Args:
        data: 2D array where first column is ID
        
    Returns:
        Array of unique IDs
    """
    if len(data) == 0:
        return np.zeros(0, dtype=data.dtype)
    
    unique_ids = nb.typed.List()
    for i in range(len(data)):
        site_id = data[i, 0]
        is_unique = True
        
        for j in range(len(unique_ids)):
            if unique_ids[j] == site_id:
                is_unique = False
                break
                
        if is_unique:
            unique_ids.append(site_id)
    
    # First-appearance order, matching known_site_coords and R's unique().
    result = np.zeros(len(unique_ids), dtype=data.dtype)
    for i in range(len(unique_ids)):
        result[i] = unique_ids[i]

    return result

@nb.njit
def filter_by_id(data, site_id):
    """
    Filter data by site ID
    
    Args:
        data: 2D array
        site_id: ID to filter by
        
    Returns:
        Filtered data
    """
    # Count matching rows
    count = 0
    for i in range(len(data)):
        if data[i, 0] == site_id:
            count += 1
    
    # Create filtered array
    result = np.zeros((count, data.shape[1] - 3), dtype=data.dtype)
    idx = 0
    
    for i in range(len(data)):
        if data[i, 0] == site_id:
            result[idx] = data[i, 3:]
            idx += 1
    
    return result


@nb.njit
def densdf_new(traindf):
    """
    Numba-optimized function to calculate density.
    Matches R's densdf: fills in zeros for all integer values between min and max.
    """
    n_cols = traindf.shape[1]
    result = nb.typed.List.empty_list(nb.types.float64[:, ::1])
    
    for col in range(n_cols):
        # Non-finite values (e.g. aspect on flat ground) are excluded from the
        # support but kept in the denominator, as R's table(x)/nobs does: the
        # variable's CDF then ends at the finite fraction rather than at 1.
        # Left in, floor(NaN) cast to int is undefined and the support, and
        # every LUT index derived from it, becomes platform-dependent.
        all_data = traindf[:, col]
        total_obs = len(all_data)
        col_data = all_data[np.isfinite(all_data)].copy()

        if len(col_data) == 0:
            empty_result = np.zeros((0, 2), dtype=np.float64)
            result.append(empty_result)
            continue
        
        # Get value frequencies
        unique_values_list = []
        frequencies_list = []
        
        # Count occurrences
        sorted_data = np.sort(col_data)
        count = 1
        for i in range(1, len(sorted_data)):
            if sorted_data[i] == sorted_data[i-1]:
                count += 1
            else:
                unique_values_list.append(sorted_data[i-1])
                frequencies_list.append(count)
                count = 1
        unique_values_list.append(sorted_data[-1])
        frequencies_list.append(count)
        
        # Convert to arrays
        unique_vals = np.array(unique_values_list)
        freqs = np.array(frequencies_list)
        
        # Normalize by total observations (like R: x[,2]/nobs)
        densities = freqs / total_obs
        
        # R's key step: expand to fill ALL integers between min and max with zeros
        min_val = int(np.floor(np.min(col_data)))
        max_val = int(np.ceil(np.max(col_data)))
        expanded_size = max_val - min_val + 1
        
        expanded_values = np.arange(min_val, max_val + 1, dtype=np.float64)
        expanded_densities = np.zeros(expanded_size, dtype=np.float64)
        
        # Fill in actual densities where they exist
        for i in range(len(unique_vals)):
            val = unique_vals[i]
            idx = int(val - min_val)
            if 0 <= idx < expanded_size:
                expanded_densities[idx] = densities[i]
        
        density_array = np.column_stack((expanded_values, expanded_densities))
        result.append(density_array)
    
    return result


@nb.njit
def pdf_integral(density):
    """
    Calculate the integral of a PDF using the trapezoidal rule.

    Args:
        density: Array with columns [value, pdf]
        
    Returns:
        Integral value
    """
    total = 0.0
    for i in range(len(density) - 1):  # Ignore last row to match `[:-1]`
        pdf_val = density[i, 1]
        dx = density[i + 1, 0] - density[i, 0]  # Difference in x-values
        total += pdf_val * dx  # Weighted sum
    
    return total


@nb.njit
def hyman_monotone_coeffs_numba(cdfun):
    """
    Compute Hyman (1983) monotone cubic spline coefficients for a CDF array
    defined on a contiguous integer grid (h=1 everywhere — densdf_new guarantee).

    Algorithm: R's FMM spline (fmm_spline in splines.c), then R's
    hyman_filter and Hermite conversion (spl_coef_conv).
    This matches R's splinefun(method="hyman") exactly, including at flat-to-rising
    transitions in sparse landscape features (Sagalassos DEM has gaps up to 248
    consecutive zero-density integers).

    Because h=1, the interval index at query time is O(1):
        idx = int(floor(x)) - min_val   (no searchsorted needed)
        t   = x - floor(x)             (fractional part in [0, 1))
        CDF(x) = a + t*(b + t*(c + t*d))   [Horner evaluation]

    Args:
        cdfun: (n,) float64 array of CDF values on integer grid.

    Returns:
        (n-1, 4) float64 array of [a, b, c, d] per interval.
    """
    n      = len(cdfun)
    coeffs = np.zeros((max(n - 1, 0), 4), dtype=np.float64)
    if n < 2:
        return coeffs

    # Secants (h=1 everywhere → delta = simple difference)
    delta = np.empty(n - 1, dtype=np.float64)
    for i in range(n - 1):
        delta[i] = cdfun[i + 1] - cdfun[i]

    # --- FMM spline slopes: port of fmm_spline() in R's splines.c ---
    # R's splinefun(method="hyman") starts from the Forsythe-Malcolm-Moler
    # spline, whose end conditions match the third derivative to the divided
    # differences of the first and last four knots. A not-a-knot start differs
    # everywhere, since the system is global (|dCDF| up to 6e-3 on an 8-knot
    # slope CDF, Cyprus crop).
    x  = np.arange(n, dtype=np.float64)
    b  = np.zeros(n, dtype=np.float64)
    c  = np.zeros(n, dtype=np.float64)
    d  = np.zeros(n, dtype=np.float64)
    nm1 = n - 1
    if n < 3:
        b[0] = (cdfun[1] - cdfun[0]) / (x[1] - x[0])
        b[1] = b[0]
    else:
        d[0] = x[1] - x[0]
        c[1] = (cdfun[1] - cdfun[0]) / d[0]
        for i in range(1, nm1):
            d[i]     = x[i + 1] - x[i]
            b[i]     = 2.0 * (d[i - 1] + d[i])
            c[i + 1] = (cdfun[i + 1] - cdfun[i]) / d[i]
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
        b[nm1] = (cdfun[nm1] - cdfun[n - 2]) / d[n - 2] + d[n - 2] * (c[n - 2] + 2.0 * c[nm1])
        for i in range(nm1):
            b[i] = (cdfun[i + 1] - cdfun[i]) / d[i] - d[i] * (c[i + 1] + 2.0 * c[i])

    # --- Hyman (1983) filter: port of stats:::hyman_filter ---
    m = b.copy()
    for i in range(n):
        s0 = delta[0] if i == 0 else delta[i - 1]
        s1 = delta[n - 2] if i == n - 1 else delta[i]
        t1 = min(abs(s0), abs(s1))
        sig = s1 if s0 * s1 > 0.0 else m[i]
        if sig >= 0.0:
            m[i] = min(max(0.0, m[i]), 3.0 * t1)
        else:
            m[i] = max(min(0.0, m[i]), -3.0 * t1)

    # --- Hermite cubic coefficients ---
    for i in range(n - 1):
        coeffs[i, 0] = cdfun[i]
        coeffs[i, 1] = m[i]
        coeffs[i, 2] = 3.0 * delta[i] - 2.0 * m[i] - m[i + 1]
        coeffs[i, 3] = -2.0 * delta[i] + m[i] + m[i + 1]

    return coeffs


array_type = nb.types.Array(nb.float64, 2, 'C')


@nb.njit
def pcdf_numba(traindf, interpolate=False):
    """
    Compute PCDF for a site's training data with optional Hyman (1983) spline precomputation.

    Args:
        traindf:     (n_obs, n_vars) float64 array of integer-rounded feature values.
        interpolate: If True, precompute Hyman (1983) monotone cubic spline
                     coefficients for use in jdensity(interpolate=True).
                     If False, spline_coeffs is an empty typed list (unused).

    Returns:
        pcdfs:              typed List of (n, 3) arrays [value, pdf, cdf] per var.
        pdf_total_integrals: (n_vars,) float64 array of PDF integrals.
        spline_coeffs:      typed List of (n-1, 4) float64 Hyman coefficient arrays
                            per var (populated when interpolate=True, empty otherwise).

    Note on spline_coeffs return type: always a typed List[Array(float64, 2, C)]
    for consistent Numba typing regardless of the interpolate flag. When
    interpolate=False the list is empty and jdensity ignores it.
    """
    traindf_densities = densdf_new(traindf)
    n_cols = len(traindf_densities)

    pdf_total_integrals = np.zeros(n_cols)
    pcdfs         = nb.typed.List.empty_list(array_type)
    spline_coeffs = nb.typed.List.empty_list(array_type)  # (n-1, 4) per var

    for i in range(n_cols):
        density = traindf_densities[i]
        values  = density[:, 0]
        pdfun   = density[:, 1]

        # No renormalisation: densdf_new already divides by the sample count,
        # as R does, and a variable with non-finite samples must keep a total
        # mass below 1 to match R's CDF.
        # Cumulative sum → CDF
        cdfun = np.zeros(len(pdfun))
        cumulative_sum = 0.0
        for j in range(len(pdfun)):
            cumulative_sum += pdfun[j]
            cdfun[j] = cumulative_sum

        # Store PCDF array [value, pdf, cdf]
        pcdf_array = np.zeros((len(values), 3))
        pcdf_array[:, 0] = values
        pcdf_array[:, 1] = pdfun
        pcdf_array[:, 2] = cdfun
        pcdfs.append(pcdf_array)

        pdf_total_integrals[i] = pdf_integral(density)

        # Precompute Hyman spline coefficients when interpolation is enabled
        if interpolate:
            spline_coeffs.append(hyman_monotone_coeffs_numba(cdfun))

    return pcdfs, pdf_total_integrals, spline_coeffs


site_array_type     = nb.types.ListType(nb.types.Array(nb.float64, 2, 'C'))
integrals_list_type = nb.types.Array(nb.float64, 1, 'C')


@nb.njit
def known_site_pcdfs_numba(data, interpolate=False):
    """
    Compute per-site PCDFs for all known sites.

    Args:
        data:        (n_pixels, n_cols) float64 array: [id, px, py, features...]
        interpolate: If True, precompute Hyman (1983) spline coefficients per site.

    Returns:
        site_pcdfs:         typed List[List[(n,3) array]]   — [value, pdf, cdf] per var
        site_integrals:     typed List[(n_vars,) array]     — PDF integral per var
        site_spline_coeffs: typed List[List[(n-1,4) array]] — Hyman coeffs per var
                            (empty inner lists when interpolate=False)
    """
    site_pcdfs         = nb.typed.List.empty_list(site_array_type)
    site_integrals     = nb.typed.List.empty_list(integrals_list_type)
    site_spline_coeffs = nb.typed.List.empty_list(site_array_type)

    unique_sites = get_unique_ids(data)

    for i in range(len(unique_sites)):
        site_data = filter_by_id(data, unique_sites[i])
        pcdfs, pdf_total_integrals, spline_coeffs = pcdf_numba(site_data, interpolate)

        site_pcdfs.append(pcdfs)
        site_integrals.append(pdf_total_integrals)
        site_spline_coeffs.append(spline_coeffs)

    return site_pcdfs, site_integrals, site_spline_coeffs



def prepare_data(knownsitedf):
    """
    Prepare input data for Numba functions.
    
    This function converts input data to NumPy arrays
    suitable for Numba compilation.
    
    Parameters:
    -----------
    knownsitedf : pandas.DataFrame or similar
        Input dataframe with site data
    
    Returns:
    --------
    np.ndarray: Prepared data array
    """
    import pandas as pd
    
    # Convert to NumPy array if not already
    if isinstance(knownsitedf, pd.DataFrame):
        knownsitedf = knownsitedf.to_numpy()
    
    # Ensure data is float dtype and contiguous
    return np.ascontiguousarray(knownsitedf, dtype=np.float64)

@nb.njit
def order_sites(observed_xy: np.ndarray, knownsite_xy: np.ndarray,
                 spatial_hash=None, cell_index=0, raster_width=0, grid_size=0,
                 maxsites_for_argpartition=None) -> np.ndarray:
    """
    Orders known sites by distance from observed point (vectorized).

    Args:
        observed_xy: Coordinates of observed point
        knownsite_xy: Coordinates of known sites
        spatial_hash: Precomputed spatial hash (None = use all sites)
        cell_index: Linear cell index (for spatial hash lookup)
        raster_width: Raster width (for spatial hash lookup)
        grid_size: Grid cell size (for spatial hash lookup)
        maxsites_for_argpartition: If set, use argpartition_k for top-k (faster)

    Returns:
        Sorted distances and indices
    """
    # SPATIAL HASH OPTIMIZATION: only consider candidate sites
    if spatial_hash is not None and len(spatial_hash) > 0:
        # Compute grid cell from linear index
        row = cell_index // raster_width
        col = cell_index % raster_width
        grid_row = row // grid_size
        grid_col = col // grid_size

        # Look up candidates from spatial hash
        key = (grid_row, grid_col)
        if key in spatial_hash:
            candidate_indices = spatial_hash[key]
            n_candidates = len(candidate_indices)

            # Compute distances only to candidates
            candidate_sites = knownsite_xy[candidate_indices]
            deltas = candidate_sites - observed_xy
            dists = np.sqrt(np.sum(deltas * deltas, axis=1))

            # Use argpartition if maxsites is specified and smaller than candidate count
            if (maxsites_for_argpartition is not None and
                maxsites_for_argpartition > 0 and
                maxsites_for_argpartition < n_candidates):
                # Find top-k using argpartition (faster for small k)
                k = maxsites_for_argpartition
                # Get indices of k smallest within candidates
                local_k = min(k, n_candidates)
                local_order = argpartition_k(dists, local_k)
                # Sort only those k elements
                sorted_local = np.argsort(dists[local_order], kind='mergesort')
                # Map back to original indices
                result_indices = candidate_indices[local_order[sorted_local]]
                result_dists = dists[local_order[sorted_local]]
            else:
                # Sort all candidates (stable; see the note in the main path)
                order = np.argsort(dists, kind='mergesort')
                result_indices = candidate_indices[order]
                result_dists = dists[order]

            result = np.column_stack((result_dists, result_indices.astype(np.float64)))
            return result
        else:
            # Fallback: use all sites (shouldn't happen with proper threshold)
            pass

    # Original: compute distances to all sites
    # Vectorized distance computation: (n_sites, 2) - (2,) → (n_sites, 2)
    deltas = knownsite_xy - observed_xy
    # Euclidean distance: sqrt(sum(deltas^2, axis=1))
    dists = np.sqrt(np.sum(deltas * deltas, axis=1))

    # ARGPARTITION OPTIMIZATION: use argpartition_k for top-k instead of full sort
    if maxsites_for_argpartition is not None and maxsites_for_argpartition > 0:
        k = min(maxsites_for_argpartition, len(dists))
        if k < len(dists):
            # Find indices of k smallest (unsorted)
            k_smallest_indices = argpartition_k(dists, k)
            # Sort only those k elements (k log k vs n log n).
            # Stable, for the tie-breaking reason documented below.
            order_k = np.argsort(dists[k_smallest_indices], kind='mergesort')
            # Map back to original indices (indices_k are the actual site indices)
            indices_k = k_smallest_indices[order_k]
            dists_k = dists[indices_k]
            result = np.column_stack((dists_k, indices_k.astype(np.float64)))
            return result

    # Fallback: full sort (for maxsites=None or maxsites >= n_sites)
    # kind='mergesort' is required for correctness, not speed. Sites at exactly
    # equal distance from a cell must be ordered by index so that all backends
    # select the same neighbourhood: R's order() (benchmark/R/utils.R:129) and
    # JAX's lax.top_k both resolve ties to the lower index, whereas NumPy's
    # default quicksort is unstable and resolves them arbitrarily.
    # Numba accepts 'mergesort' but not 'stable'.
    order = np.argsort(dists, kind='mergesort')
    result = np.column_stack((dists[order], order.astype(np.float64)))
    return result


@nb.njit
def argpartition_k(distances: np.ndarray, k: int) -> np.ndarray:
    """
    Find indices of k smallest elements using introselect (quickselect variant).

    This is O(n + k log k) vs O(n log n) for full sort.
    For n=108, k=15: ~168 ops vs ~740 ops for sort (~4.4× faster).

    NOTE: This implementation has a bug and is currently disabled in order_sites.
    The optimization provides marginal benefit (<2×) and adds complexity.
    Using full argsort instead for correctness and simplicity.

    Args:
        distances: Array of distances
        k: Number of smallest elements to find

    Returns:
        Indices of k smallest elements (not sorted by distance)
    """
    # DISABLED: Use full sort instead (correct and simpler)
    n = distances.shape[0]  # Use shape[0] instead of len() for Numba compatibility
    if k >= n:
        return np.arange(n, dtype=np.int64)
    if k <= 0:
        return np.empty(0, dtype=np.int64)

    # Fallback to full sort for correctness. Stable, so equidistant sites are
    # taken in index order — see the note in order_sites.
    order = np.argsort(distances.flatten(), kind='mergesort')  # Ensure 1D for Numba
    return order[:k].astype(np.int64)

@nb.njit
def convert_to_int64_array(iterable) -> np.ndarray:
    """
    Convert input to a NumPy int64 array without using try-except
    """
    # Handle different input types
    if len(iterable) == 0:
        return np.empty(0, dtype=np.int64)
    
    # Check if first element can be converted to int64
    first_elem = iterable[0]
    if isinstance(first_elem, (int, np.integer)):
        return np.array(list(iterable), dtype=np.int64)
    
    return np.empty(0, dtype=np.int64)

@nb.njit
def n_choose_k(n: int, k: int) -> int:
    # compute binomial coefficient n choose k
    if k < 0 or k > n:
        return 0
    if k == 0 or k == n:
        return 1
    if k > n - k:
        k = n - k
    result = 1
    for i in range(1, k + 1):
        result = result * (n - k + i) // i
    return result

@nb.njit
def combinations_numba(pool: np.ndarray, k: int) -> np.ndarray:
    """
    Return an array of shape (k, C(n,k)), each column is one combination.
    the returned indices are 0-based indices into pool (i.e. 0..n-1).
    """
    n = pool.shape[0]
    total = n_choose_k(n, k)
    if total == 0:
        # return empty array with shape (k,0)
        return np.empty((k, 0), dtype=np.int64)

    out = np.empty((k, total), dtype=np.int64)

    # initialize first combination indices (0-based positions into pool)
    comb = np.empty(k, dtype=np.int64)
    for i in range(k):
        comb[i] = i  # 0,1,2,...,k-1

    col = 0
    while True:
        # write current combination to column `col`

        # write 0-based indices (positions in pool)
        for r in range(k):
            out[r, col] = comb[r]
        col += 1

        # generate next combination in lexicographic order
        # find rightmost index that can be incremented
        i = k - 1
        while i >= 0 and comb[i] == (n - k + i):
            i -= 1
        if i < 0:
            break  # no more combinations
        comb[i] += 1
        # reset subsequent positions
        j = i + 1
        while j < k:
            comb[j] = comb[j - 1] + 1
            j += 1

    return out


@nb.njit
def prep_combinations(n: int) -> List:
    """
    Generate combinations for lengths 1..n.
    Returns a numba.typed.List where element for length `k` is an int64 array
    of shape (k, choose(n,k)) with each column representing a combination.
    the array contains 0-based indices (0..n-1)
    """
    all_combinations = nb.typed.List()
    # create pool: 1..n (useful if one_based True)
    pool = np.arange(1, n + 1, dtype=np.int64)

    for length in range(1, n + 1):
        arr = combinations_numba(pool, length)
        all_combinations.append(arr)

    return all_combinations


@nb.njit
def weight_uniform(distances: np.ndarray, param: float, log_space=False) -> np.ndarray:
    """
    Uniform weighting function — raw distance threshold, matching
    ``benchmark/R/weight.R:w_uniform``.

    Args:
        distances: Array of distances
        param: Maximum distance beyond which the weight is 0

    Returns:
        Weights array
    """
    if log_space:
        log_weights = np.log(np.where(distances <= param, 1.0, 0.0))
        return log_weights
    else:
        return np.where(distances <= param, 1.0, 0.0)

@nb.njit
def weight_exponential(distances: np.ndarray, params: np.ndarray, log_space=False) -> np.ndarray:
    """
    Exponential weighting function
    
    Args:
        distances: Array of distances
        params: [decay_rate, max_distance]
    
    Returns:
        Weights array
    """
    max_dist = params[1] if len(params) > 1 else np.max(distances)
    
    # Handle edge case where max_dist is 0
    if max_dist == 0.0:
        # Only distances of 0 get weight 1, all others get weight 0
        return np.where(distances == 0.0, 1.0, 0.0)
    
    if log_space:
        return (-distances / max_dist) * params[0]
    else:
        return np.exp((-distances / max_dist) * params[0])

@nb.njit    
def weight(distances: np.ndarray, weight_fun: str, params: np.ndarray, log_space=False) -> np.ndarray:
    """
    Wrapper for weighting functions
    
    Args:
        distances: Array of distances
        weight_fun: Type of weighting ('uniform' or 'exponential')
        params: Parameters for weighting function
    
    Returns:
        Weights array
    """
    if weight_fun == 'uniform':
        # Same convention as exponential: params[1], when given, is an absolute
        # threshold; otherwise params[0] is a fraction of the cell's own
        # neighbourhood radius. The fraction is dataset-independent and is the
        # form to sweep; the absolute form is the one R can reproduce, since
        # a per-cell radius has no fixed distance equivalent.
        if len(params) > 1 and params[1] > 0.0:
            threshold = params[1]
        elif distances.size > 0:
            threshold = params[0] * np.max(distances)
        else:
            threshold = params[0]
        return weight_uniform(distances, threshold, log_space=log_space)
    elif weight_fun == 'exponential':
        return weight_exponential(distances, params, log_space=log_space)
    else:
        raise ValueError(f"Unknown weight function: {weight_fun}")
    