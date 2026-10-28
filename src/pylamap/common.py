"""
Common LAMAP utilities (pure numpy, no numba/jax dependencies).

These functions are shared by both numba and jax backends.
"""

import numpy as np


def normalize_array_minmax(array: np.ndarray) -> np.ndarray:
    """Normalize array using min/max normalization."""
    min_val = array.min()
    max_val = array.max()
    if max_val > min_val:
        return (array - min_val) / (max_val - min_val)
    return array


def normalize_array(array: np.ndarray, method: str = 'minmax') -> np.ndarray:
    """Normalize array using specified method."""
    if method == 'minmax':
        return normalize_array_minmax(array)
    elif method == 'standard':
        # Z-score normalization: (x - mean) / std
        mean = array.mean()
        std = array.std()
        if std > 0:
            return (array - mean) / std
        return array
    elif method is None or method == 'none':
        return array
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def get_observed_data(raster_data: np.ndarray) -> np.ndarray:
    """
    Extract data for a single raster cell from multi-band raster.

    Args:
        raster_data: Multi-band raster array (bands, height, width)

    Returns:
        Array of observed values for all bands at each pixel
    """
    return raster_data
