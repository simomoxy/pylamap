"""
Spatial hashing for fast k-nearest-site lookup.

Precomputes which sites are within a threshold distance for each grid cell,
reducing the number of distance computations from O(n_sites) to O(n_candidates).
"""

import numpy as np
import numba as nb


@nb.njit
def build_spatial_hash(site_coords: np.ndarray, grid_size: int, height: int, width: int,
                       distance_threshold: float) -> nb.typed.Dict:
    """
    Build a spatial hash for fast site lookup.

    Args:
        site_coords: (n_sites, 3) array with [site_id, x, y]
        grid_size: Size of each grid cell in pixels (e.g., 50)
        height: Raster height
        width: Raster width
        distance_threshold: Maximum distance to consider sites as candidates

    Returns:
        Dictionary mapping (grid_row, grid_col) to array of site indices
    """
    result = nb.typed.Dict()

    n_grid_rows = (height + grid_size - 1) // grid_size
    n_grid_cols = (width + grid_size - 1) // grid_size

    n_sites = site_coords.shape[0]

    # For each grid cell, find sites within distance_threshold
    for grid_row in range(n_grid_rows):
        cell_y_min = grid_row * grid_size
        cell_y_max = min((grid_row + 1) * grid_size, height)

        for grid_col in range(n_grid_cols):
            cell_x_min = grid_col * grid_size
            cell_x_max = min((grid_col + 1) * grid_size, width)

            # Center of the grid cell
            cell_center_x = (cell_x_min + cell_x_max) / 2.0
            cell_center_y = (cell_y_min + cell_y_max) / 2.0

            # Find sites within distance_threshold + cell_radius
            cell_radius = np.sqrt((cell_x_max - cell_x_min)**2 + (cell_y_max - cell_y_min)**2) / 2.0
            effective_threshold = distance_threshold + cell_radius

            candidates = []
            for site_idx in range(n_sites):
                site_x = site_coords[site_idx, 1]
                site_y = site_coords[site_idx, 2]

                # Quick bounding box check
                if (abs(site_x - cell_center_x) > effective_threshold or
                    abs(site_y - cell_center_y) > effective_threshold):
                    continue

                # Actual distance check
                dist = np.sqrt((site_x - cell_center_x)**2 + (site_y - cell_center_y)**2)
                if dist <= effective_threshold:
                    candidates.append(site_idx)

            if len(candidates) > 0:
                key = (grid_row, grid_col)
                result[key] = np.array(candidates, dtype=np.int64)

    return result


@nb.njit
def get_candidate_sites(cell_index: int, width: int, grid_size: int,
                        spatial_hash: nb.typed.Dict, site_coords: np.ndarray,
                        fallback_maxsites: int) -> np.ndarray:
    """
    Get candidate sites for a given cell using spatial hash.

    Args:
        cell_index: Linear cell index
        width: Raster width
        grid_size: Grid cell size
        spatial_hash: Precomputed spatial hash
        site_coords: All site coordinates
        fallback_maxsites: If no candidates found, return this many random sites

    Returns:
        Array of candidate site indices
    """
    row = cell_index // width
    col = cell_index % width

    grid_row = row // grid_size
    grid_col = col // grid_size

    key = (grid_row, grid_col)

    if key in spatial_hash:
        return spatial_hash[key]
    else:
        # Fallback: return all sites (shouldn't happen with proper threshold)
        return np.arange(len(site_coords), dtype=np.int64)


def compute_optimal_threshold(site_coords: np.ndarray, height: int, width: int,
                              maxsites: int, percentile: float = 99.9) -> float:
    """
    Compute distance threshold that includes at least maxsites sites for most cells.

    Samples random cells and finds the distance to the maxsites-th nearest site,
    then returns the percentile-th value.

    Args:
        site_coords: (n_sites, 3) array with [site_id, x, y]
        height: Raster height
        width: Raster width
        maxsites: Number of nearest sites needed
        percentile: Percentile to use (e.g., 99.9 covers 99.9% of cells)

    Returns:
        Distance threshold in pixels
    """
    n_samples = 1000
    rng = np.random.default_rng(42)

    n_sites = site_coords.shape[0]
    site_xy = site_coords[:, 1:3]

    kth_distances = []

    for _ in range(n_samples):
        # Random cell location
        sample_y = rng.integers(0, height)
        sample_x = rng.integers(0, width)

        # Distances to all sites
        deltas = site_xy - np.array([sample_x, sample_y])
        dists = np.sqrt(np.sum(deltas**2, axis=1))

        # Sort and get k-th nearest
        sorted_dists = np.sort(dists)
        kth_distances.append(sorted_dists[maxsites - 1])

    return np.percentile(kth_distances, percentile)
