import json
import os
import rasterio
import pandas as pd
import numpy as np
import numba as nb
import time
from time import time as timeit
from typing import Dict, List, Optional, Tuple
from pylamap.lamap import lamap, lamap_log_space, lamap_ie
from pylamap.utils import prepare_data, known_site_coords, known_site_pcdfs_numba
from pylamap.utils_common import quantize_raster, calculate_steps

import logging
import psutil

logger = logging.getLogger(__name__)


def normalize_array_minmax(array: np.ndarray) -> np.ndarray:
        """
        Normalize array using min/max normalization (NumPy implementation).
        
        Parameters:
        -----------
        array : np.ndarray
            Input array to normalize
        feature_name : str
            Name of the feature for getting normalization stats
            
        Returns:
        --------
        np.ndarray
            Normalized array in range [0, 1]
        """
        min_val, max_val = np.nanmin(array), np.nanmax(array)
        # Avoid division by zero
        range_val = max_val - min_val
        if range_val == 0:
            range_val = 1e-10
            
        normalized = (array - min_val) / range_val
        return np.clip(normalized, 0.0, 1.0)   
    
def normalize_standard(array: np.ndarray) -> np.ndarray:
    """Standard score normalization (z-score)."""
    mean = np.nanmean(array)
    std = np.nanstd(array)
    if std == 0:
        std = 1e-10
    normalized = (array - mean) / std
    return normalized     
    
def normalize_array(array: np.ndarray, method: str='minmax') -> np.ndarray:
    """Normalize array using specified method."""
    if method == 'minmax':
        return normalize_array_minmax(array)
    elif method == 'standard':
        return normalize_standard(array)
    else:
        return array
        
# calculate_steps is imported from utils_common: this module used to carry a
# byte-identical copy, which is exactly how the two backends drifted apart.


def get_observed_data(raster_data: np.ndarray) -> np.ndarray:
    """
    Extract data for a single raster cell
    
    Args:
        cell_index: Cell index
        raster_data: Raster data array
        raster_transform: Raster georeferencing transform
    
    Returns:
        Observed data point with x, y, and variable values
    """
    rows, cols = raster_data.shape[1:]

    # Get row and column indices as 2D arrays
    col_indices, row_indices = np.meshgrid(np.arange(cols), np.arange(rows))
    # Extract values for all cells
    values = raster_data[:, row_indices, col_indices].reshape(raster_data.shape[0], -1).T
    coords = np.vstack([col_indices.ravel(), row_indices.ravel()]).T  # Each row is (x, y) pair

    return np.column_stack([coords, values])



@nb.njit
def par_lamap_caller(
    cell_index: int,
    raster_data: np.ndarray,
    knownsite_pcdfs: np.ndarray,
    knownsite_integrals: np.ndarray,
    knownsite_interpolated: np.ndarray,
    knownsite_coords: np.ndarray,
    steps: np.ndarray,
    maxsites: Optional[int],
    weightfun: Optional[str],
    weightparams: Optional[np.ndarray],
    combinations: Optional[List[np.ndarray]],
    nosupport: Optional[float]= np.nan,
    partial: Optional[bool] = True,
    interpolate: Optional[bool] = False,
    log_space: Optional[bool] = False,
    spatial_hash=None,
    raster_width=0,
    spatial_hash_grid_size=0,
) -> np.ndarray:
    """
    Parallel wrapper for LAMAP computation.

    Args:
        cell_index: Cell index to process
        raster_data: Raster data array (n_cells, 2+n_vars)
        ... (other arguments same as lamap function)

    Returns:
        LAMAP value for the cell
    """
    observed_cell = raster_data[cell_index:cell_index+1]
    if log_space:
        lamap_output = lamap_log_space(
                observed=observed_cell,
                knownsite_pcdfs=knownsite_pcdfs, knownsite_integrals=knownsite_integrals, knownsite_interpolated=knownsite_interpolated,
                knownsite_coords=knownsite_coords,
                steps=steps,
                maxsites=maxsites,
                weightfun=weightfun,
                weightparams=weightparams,
                combinations=combinations,
                nosupport=nosupport,
                partial=partial,
                interpolate=interpolate,
                spatial_hash=spatial_hash,
                cell_index=cell_index,
                raster_width=raster_width,
                spatial_hash_grid_size=spatial_hash_grid_size,
                maxsites_for_argpartition=maxsites,
        )
    else:
        lamap_output = lamap(
                observed=observed_cell,
                knownsite_pcdfs=knownsite_pcdfs, knownsite_integrals=knownsite_integrals, knownsite_interpolated=knownsite_interpolated,
                knownsite_coords=knownsite_coords,
                steps=steps,
                maxsites=maxsites,
                weightfun=weightfun,
                weightparams=weightparams,
                combinations=combinations,
                nosupport=nosupport,
                partial=partial,
                interpolate=interpolate,
                spatial_hash=spatial_hash,
                cell_index=cell_index,
                raster_width=raster_width,
                spatial_hash_grid_size=spatial_hash_grid_size,
                maxsites_for_argpartition=maxsites,
        )

    return lamap_output

@nb.njit(parallel=True, cache=True)
def par_lamap_caller_numba(
    raster_data,
    results: np.ndarray,
    knownsite_pcdfs: np.ndarray,
    knownsite_integrals: np.ndarray,
    knownsite_interpolated: np.ndarray,
    knownsite_coords: np.ndarray,
    steps: np.ndarray,
    maxsites: Optional[int],
    weightfun: Optional[str],
    weightparams: Optional[np.ndarray],
    combinations: Optional[List[np.ndarray]],
    nosupport: Optional[float]= np.nan,
    partial: Optional[bool] = True,
    interpolate: Optional[bool] = False,
    block: Optional[int]=16,
    log_space: Optional[bool] = False,
    spatial_hash=None,
    raster_width=0,
    spatial_hash_grid_size=0,
    ) -> np.ndarray:
    """
    Numba-optimized parallel processing of raster data rows.
    """
    nrows = raster_data.shape[0]
    nblocks = (nrows + block - 1) // block   # ceil division

    for b in nb.prange(nblocks):
        start = b * block
        end = min(start + block, nrows)
        for j in range(start, end):
            results[j]  = par_lamap_caller(
                    cell_index=j,
                    raster_data=raster_data,
                    knownsite_pcdfs=knownsite_pcdfs, knownsite_integrals=knownsite_integrals, knownsite_interpolated=knownsite_interpolated,
                    knownsite_coords=knownsite_coords,
                    steps=steps,
                    maxsites=maxsites,
                    weightfun=weightfun,
                    weightparams=weightparams,
                    combinations=combinations,
                    nosupport=nosupport,
                    partial=partial,
                    interpolate=interpolate,
                    log_space=log_space,
                    spatial_hash=spatial_hash,
                    raster_width=raster_width,
                    spatial_hash_grid_size=spatial_hash_grid_size,
                )
    return results


@nb.njit
def par_lamap_caller_ie(
    cell_index: int,
    raster_data: np.ndarray,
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
    raster_width=0,
    spatial_hash_grid_size=0,
) -> np.ndarray:
    """Same as par_lamap_caller but uses inclusion-exclusion union (matches R)."""
    observed_cell = raster_data[cell_index:cell_index+1]
    return lamap_ie(
        observed=observed_cell,
        knownsite_pcdfs=knownsite_pcdfs, knownsite_integrals=knownsite_integrals,
        knownsite_interpolated=knownsite_interpolated,
        knownsite_coords=knownsite_coords,
        steps=steps, maxsites=maxsites, weightfun=weightfun, weightparams=weightparams,
        combinations=combinations, nosupport=nosupport, partial=partial,
        interpolate=interpolate, spatial_hash=spatial_hash,
        cell_index=cell_index, raster_width=raster_width,
        spatial_hash_grid_size=spatial_hash_grid_size, maxsites_for_argpartition=maxsites,
    )


@nb.njit(parallel=True, cache=True)
def par_lamap_caller_numba_ie(
    raster_data,
    results: np.ndarray,
    knownsite_pcdfs: np.ndarray,
    knownsite_integrals: np.ndarray,
    knownsite_interpolated: np.ndarray,
    knownsite_coords: np.ndarray,
    steps: np.ndarray,
    maxsites: Optional[int],
    weightfun: Optional[str],
    weightparams: Optional[np.ndarray],
    combinations: Optional[List[np.ndarray]],
    nosupport: Optional[float] = np.nan,
    partial: Optional[bool] = True,
    interpolate: Optional[bool] = False,
    block: Optional[int] = 16,
    spatial_hash=None,
    raster_width=0,
    spatial_hash_grid_size=0,
) -> np.ndarray:
    """Parallel IE-union version of par_lamap_caller_numba."""
    nrows = raster_data.shape[0]
    nblocks = (nrows + block - 1) // block
    for b in nb.prange(nblocks):
        start = b * block
        end = min(start + block, nrows)
        for j in range(start, end):
            results[j] = par_lamap_caller_ie(
                cell_index=j,
                raster_data=raster_data,
                knownsite_pcdfs=knownsite_pcdfs, knownsite_integrals=knownsite_integrals,
                knownsite_interpolated=knownsite_interpolated,
                knownsite_coords=knownsite_coords,
                steps=steps, maxsites=maxsites, weightfun=weightfun,
                weightparams=weightparams, combinations=combinations,
                nosupport=nosupport, partial=partial, interpolate=interpolate,
                spatial_hash=spatial_hash, raster_width=raster_width,
                spatial_hash_grid_size=spatial_hash_grid_size,
            )
    return results


# Utility function to create Numba-compatible list of PDFs
def create_numba_pdf_list(pdf_list):
    """
    Convert a list of PDFs to a Numba-typed list.
    
    Parameters:
    -----------
    pdf_list : List[np.ndarray]
        List of numpy arrays representing PDFs
    
    Returns:
    --------
    nb.typed.List
        Numba-typed list of PDFs
    """
    numba_list = nb.typed.List()
    for pdf in pdf_list:
        numba_list.append(pdf)
    return numba_list

def par_lamap_numba(
    df: pd.DataFrame,
    raster_path: str,
    output_path: str,
    maxsites: Optional[int],
    weightfun: Optional[str]=None,
    weightparams: Optional[np.ndarray]=None,
    combinations: Optional[List[np.ndarray]]=None,
    nosupport: Optional[float]=np.nan,
    partial: Optional[bool]=True,
    interpolate=False,
    benchmark=False,
    seed=42,
    num_combinations=10,
    num_workers=10,
    period='late_prehistory',
    pca=None,
    dataset: Optional[bool]=False,
    sample_fraction: Optional[float]=1.0,
    save_surface=False,
    fold=None,
    steps_method='std',
    steps=None,
    steps_scalar: float = 1.0,
    normalization=None,
    log_space: Optional[bool] = False,
    use_spatial_hash: bool = False,
    spatial_hash_grid_size: int = 50,
    mask_nodata: bool = True,
    feature_scales: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """
    Parallel LAMAP computation for entire raster

    Args:
        raster_path: Path to input raster
        output_path: Path to output raster
        ... (other arguments same as lamap function)
        use_spatial_hash: If True, use spatial hashing to reduce candidate sites (faster)
        spatial_hash_grid_size: Grid cell size for spatial hashing (default: 50px)
        feature_scales: {band_name: factor} applied to the raster cells before
            rounding; the site samples in df must carry the same factors
            (LAMAPDataLoader.applied_feature_scales). Written to the output's tags.

    Returns:
        Output LAMAP raster
    """

    use_pca = pca is not None
    
    # Read raster data
    from pylamap.io import read_band_names
    from pylamap.utils_common import (feature_columns, raster_band_scales, round_site_features,
                                      site_raster_agreement, warn_if_sites_off_raster)
    scales = raster_band_scales(feature_scales, read_band_names(raster_path))
    with rasterio.open(raster_path) as src:
        # Scaled, then quantized on read, so this backend sees the same integer
        # grid as the JAX kernel and as R's round() in parlamap.R.
        data = quantize_raster(src.read() * scales[:, None, None])   # (c, h, w)
        output_profile = src.profile.copy()
    for i in range(data.shape[0]):
        band = data[i]
        norm_band = normalize_array(band, method=normalization)
        data[i] = norm_band
    
    if pca is not None:
        X = data.reshape(data.shape[0], -1).T   # (h*w, c)
        X_pca = pca.transform(X)       # (h*w, n_components)

        # reshape back to (n_components, h, w)
        data = X_pca.reshape(data.shape[1], data.shape[2], -1).transpose(2, 0, 1)
    
    # Site samples go on the cells' integer grid. Not under PCA or
    # normalisation, whose values are continuous by construction.
    if not use_pca and normalization is None and hasattr(df, "columns"):
        bands = feature_columns(df)
        df, unrounded = round_site_features(df, bands)
        if unrounded:
            logger.warning(f"Site samples rounded to integers on {unrounded}; "
                           f"the ECDF needs integer samples, as the cells are rounded.")
        warn_if_sites_off_raster(site_raster_agreement(df, data, bands))

    # Prepare knownsite data first to calculate steps from it (like R does)
    prepared_data = prepare_data(df)
    
    if steps is None:
        # Calculate steps from knownsite data, not full raster (matches R behavior)
        # Extract feature columns (excluding id, px, py which are first 3 columns)
        ksite_features = prepared_data[:, 3:]  # Skip id, px, py columns
        # Transpose to get (n_features, n_observations) for calculate_steps
        ksite_features_transposed = ksite_features.T
        # integer=not interpolate matches R's max(1, round(sd)); the floor-based
        # LUT needs obs +/- step on the integer grid, as R's exact match does.
        steps = calculate_steps(ksite_features_transposed, method=steps_method,
                                scalar=steps_scalar, use_pca=use_pca, pca_components=3,
                                integer=not interpolate)
    else:
        steps = np.array(steps, dtype=np.float64)
        
    # Diagnostic: bands whose step is clamped to 1 by the integer grid
    # integrate over far more than their own spread and stop discriminating.
    from pylamap.utils_common import check_step_resolution, feature_columns
    check_step_resolution(prepared_data[:, 3:].T,
                          feature_names=(feature_columns(df)
                                         if hasattr(df, "columns") else None),
                          scalar=steps_scalar)

    logger.info("Using steps: %s", steps)
    
    logger.info("Using data.shape: %s", data.shape)
    
    start_time = timeit()
    raster_data = get_observed_data(data)

    # Nodata cells lie outside the study area but still index into the ECDFs and
    # return a finite probability, so an unmasked surface assigns archaeological
    # potential to sea. Exclude them here and scatter the results back below;
    # the JAX backend applies the same rule via land_mask() so both surfaces
    # cover an identical cell set.
    land_idx = None
    if mask_nodata:
        from pylamap.utils_common import land_mask
        land_flat = land_mask(data).ravel()
        if not land_flat.all():
            land_idx = np.flatnonzero(land_flat)
            raster_data = raster_data[land_idx]
            logger.info(f"Land cells: {land_idx.size:,} / {land_flat.size:,} "
                        f"({100 * land_idx.size / land_flat.size:.1f}%) — nodata excluded")
    
    # Extract columns for coordinates function
    site_ids = prepared_data[:, 0]
    x_coords = prepared_data[:, 1]
    y_coords = prepared_data[:, 2]
    
    # Calculate site coordinates
    coords = known_site_coords(site_ids, x_coords, y_coords)

    if maxsites is None:
        maxsites = len(coords)

    # === SPATIAL HASHING OPTIMIZATION (easy to revert: set use_spatial_hash=False) ===
    # NOTE: Benchmarking on Cyprus (108 sites) shows spatial hash provides NO BENEFIT
    #       and can be 1-2% slower due to dict lookup overhead. Only beneficial for
    #       1000+ sites or highly clustered distributions. Default: False (disabled).
    spatial_hash = None
    if use_spatial_hash:
        from pylamap.spatial import build_spatial_hash, compute_optimal_threshold
        # Get dimensions from data (before get_observed_data flattens it)
        height, width = data.shape[1], data.shape[2]

        logger.info(f"[SPATIAL HASH] Building spatial hash (grid_size={spatial_hash_grid_size})...")
        logger.warning("[SPATIAL HASH] For <1000 sites, this typically provides NO speedup.")
        t_hash = timeit()
        # Compute threshold to cover 99.9% of cells
        distance_threshold = compute_optimal_threshold(coords, height, width, maxsites, percentile=99.9)
        logger.info(f"[SPATIAL HASH] Distance threshold: {distance_threshold:.1f}px")

        # Build the hash
        spatial_hash = build_spatial_hash(coords, spatial_hash_grid_size, height, width, distance_threshold)
        logger.info(f"[SPATIAL HASH] Built in {timeit() - t_hash:.2f}s ({len(spatial_hash)} grid cells)")
    # === END SPATIAL HASHING ===
    
    numba_pcdfs, numba_integrals, numba_interpolated = known_site_pcdfs_numba(prepared_data, interpolate=interpolate)
    
    results = np.zeros(raster_data.shape[0], dtype=np.float64)
    logger.info("Starting main computation")
    
    if benchmark:
        total_time, avg_cpu, peak_mem, lamap_results = run_benchmark(
            num_workers,
            raster_data=raster_data,
            results=results,
            knownsite_pcdfs=numba_pcdfs, knownsite_integrals=numba_integrals, knownsite_interpolated=numba_interpolated,
            knownsite_coords=coords,
            steps=steps,
            maxsites=maxsites,
            weightfun=weightfun,
            weightparams=weightparams,
            combinations=combinations,
            nosupport=nosupport,
            partial=partial,
            log_space=log_space,
        )
        
        benchmark_results = {
            'Language': 'Python-Numba',
            'Workers': num_workers,
            'Time': total_time,
            'Avg_CPU': avg_cpu,
            'Peak_Mem': peak_mem,
            'Sample_Fraction': 1.0,
            'Seed': seed,
            'Max_Sites': maxsites,
            'Combinations': num_combinations,
            'Steps': [list(steps)],
            'Period': period,
            }
        
        name = f"numba_period={period}_nw={num_workers}_sf={sample_fraction}_seed={seed}_sites={maxsites}_pca={pca}_dataset={dataset}"
        name += f"_fold={fold}" if fold is not None else ""
        
        logger.info("%s", benchmark_results)

    else:
        # Get dimensions from original data (before get_observed_data flattens it)
        height, width = data.shape[1], data.shape[2]
        lamap_results = par_lamap_caller_numba(
            raster_data=raster_data,
            results=results,
            knownsite_pcdfs=numba_pcdfs, knownsite_integrals=numba_integrals, knownsite_interpolated=numba_interpolated,
            knownsite_coords=coords,
            steps=steps,
            maxsites=maxsites,
            weightfun=weightfun,
            weightparams=weightparams,
            combinations=combinations,
            nosupport=nosupport,
            partial=partial,
            interpolate=interpolate,
            spatial_hash=spatial_hash,
            raster_width=width,
            spatial_hash_grid_size=spatial_hash_grid_size if use_spatial_hash else 0,
        )
    logger.info(f"LAMAP time: {timeit() - start_time:.2f} seconds")

    # Reshape results to match input raster
    if land_idx is None:
        lamap_surface = np.array(lamap_results).reshape(data.shape[1:])
    else:
        # NaN, not nosupport: a masked cell was never evaluated, which is a
        # different statement from "evaluated and found unsupported".
        full = np.full(data.shape[1] * data.shape[2], np.nan, dtype=np.float64)
        full[land_idx] = np.asarray(lamap_results, dtype=np.float64)
        lamap_surface = full.reshape(data.shape[1:])
    
    if save_surface:
        # Write output raster
        output_profile.update(
            dtype=rasterio.float32,
            count=1,
            compress='lzw'
        )
        # As in the JAX backend: an untiled input still reports block sizes,
        # which GDAL rejects on write unless TILED=YES.
        if not output_profile.get('tiled', False):
            output_profile.pop('blockxsize', None)
            output_profile.pop('blockysize', None)
        
        with rasterio.open(output_path, 'w', **output_profile) as dst:
            dst.write(lamap_surface.astype(rasterio.float32), 1)
            if feature_scales:
                dst.update_tags(pylamap_feature_scales=json.dumps(feature_scales))
    
    end_time = timeit()
    logger.info(f"Total processing time: {end_time - start_time:.2f} seconds")
    
    return lamap_surface, output_profile


# Function to monitor system resources (CPU and memory usage)
def monitor_system_resources(done_event, cpu_usage, mem_usage):
    process = psutil.Process()
    while not done_event.is_set():
        cpu_usage.append(process.cpu_percent(interval=0.5) / psutil.cpu_count())  # CPU usage as a percentage
        mem_usage.append(process.memory_info().rss / 1024**2)  # Memory in MB


# Wrapper function to run the benchmark
def run_benchmark(workers, **kwargs):
    start_time = time.perf_counter()  # Start timer for benchmark

    # List to store CPU and memory usage
    cpu_usage = []
    mem_usage = []

    import threading
    # Done event to signal when monitoring should stop
    done_event = threading.Event()

    ## Start monitoring in a separate thread
    monitor_thread = threading.Thread(target=monitor_system_resources, args=(done_event, cpu_usage, mem_usage))
    monitor_thread.start()

    # Run the Numba-compiled function
    results = par_lamap_caller_numba(**kwargs)
    # Stop monitoring
    done_event.set()
    monitor_thread.join()
    # End timer for benchmark
    end_time = time.perf_counter()
    total_time = end_time - start_time  # Total execution time

    # Calculate average CPU usage and peak memory usage
    avg_cpu = np.mean(cpu_usage)
    peak_mem = np.max(mem_usage)

    # Return the benchmark results
    return total_time, avg_cpu, peak_mem, results