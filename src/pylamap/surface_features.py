"""
Surface Feature Encoder for LAMAP outputs.

Minimal implementation for HPC - no webapp dependency.
Extracts 7D normalized features from probability surfaces.
"""

import numpy as np
import skimage.measure as measure


class SegmentationFeatureEncoder:
    """
    Extracts and normalizes surface features from LAMAP probability maps.

    Features (7D):
    1. morans_i: Spatial autocorrelation [-1, 1] → [0, 1]
    2. components: Number of connected components (log, inverted)
    3. area: Mean area of components (log)
    4. variance: Prediction variance [0, 0.25] → [0, 1]
    5. perimeter_ratio: Perimeter/sqrt(area) (log, inverted)
    6. entropy: Shannon entropy (mean per pixel, inverted)
    7. mean_confidence: Average probability [0, 1]

    All features normalized to [0, 1].
    """

    BINARY_THRESHOLD = 0.5

    BOUNDS = {
        'morans_i': (-1.0, 1.0),
        'components_log': (0, np.log(50000)),
        'area_log': (0, np.log(10000)),
        'variance': (0.0, 1.0),
        'perimeter_log': (0, np.log(5)),
        'entropy': (0.0, 1.0),
        'mean_confidence': (0.0, 1.0),
    }

    def __init__(self, bounds: dict = None, binary_threshold: float = 0.5):
        if bounds:
            self.BOUNDS.update(bounds)
        self.binary_threshold = binary_threshold

    def _domain(self, mask: np.ndarray, valid: np.ndarray = None) -> np.ndarray:
        """The cells the statistics are computed over.

        `valid=None` keeps the historical behaviour: the whole raster is the domain. Pass a boolean
        mask when the surface carries nodata (masked runs return NaN outside the study area), so the
        statistics are computed on the study area rather than over NaN or over a fill value that
        would be counted as landscape structure.
        """
        if valid is None:
            valid = np.ones(mask.shape, dtype=bool)
        elif valid.shape != mask.shape:
            raise ValueError(f"valid mask {valid.shape} does not match surface {mask.shape}")
        elif not valid.any():
            raise ValueError("valid mask selects no cells")
        # Checked whether or not a mask was supplied. Every statistic here is a mean, a variance or a
        # threshold, so a NaN in the domain propagates into the returned vector instead of raising --
        # a masked LAMAP run handed in without its mask would silently encode to NaN features.
        if not np.isfinite(mask[valid]).all():
            raise ValueError(
                f"{int((~np.isfinite(mask[valid])).sum())} of {int(valid.sum())} cells in the "
                "domain are non-finite. A nodata-masked surface needs its `valid` mask passed.")
        return valid

    def _binary(self, mask: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """Thresholded surface, with everything outside the domain as background.

        Indexed rather than compared directly so a NaN outside the domain never reaches a comparison.
        Cells outside the domain are background, so they join no component and contribute no area.
        """
        binary = np.zeros(mask.shape, dtype=np.uint8)
        binary[valid] = (mask[valid] >= self.binary_threshold)
        return binary

    def morans_i(self, mask: np.ndarray, valid: np.ndarray = None) -> float:
        """Spatial autocorrelation normalized to [0, 1]."""
        v = self._domain(mask, valid)
        mask = mask.astype(float)
        mean = mask[v].mean()
        var = np.var(mask[v])
        if var == 0:
            return 0.5

        # Deviations are zeroed outside the domain so they cannot enter either sum, and the lagged
        # product is taken only where both the cell and its neighbour are in the domain -- the
        # standard treatment for a lattice with missing cells.
        dev = np.where(v, mask - mean, 0.0)
        pair = v & np.roll(v, 1, axis=0)
        numerator = np.sum(np.where(pair, dev * np.roll(dev, 1, axis=0), 0.0))
        denominator = np.sum(dev[v] ** 2)
        morans = numerator / denominator if denominator > 0 else 0
        morans = np.clip(morans, -1, 1)
        return (morans + 1) / 2

    def n_components(self, mask: np.ndarray, valid: np.ndarray = None) -> float:
        """Number of components (log, inverted - fewer is better)."""
        binary = self._binary(mask, self._domain(mask, valid))
        labeled = measure.label(binary)
        n = labeled.max()

        if n <= 1:
            return 1.0

        log_n = np.log(n)
        min_log, max_log = self.BOUNDS['components_log']
        norm = np.clip((log_n - min_log) / (max_log - min_log), 0, 1)
        return 1 - norm

    def mean_area(self, mask: np.ndarray, valid: np.ndarray = None) -> float:
        """Mean component area (log - larger is better)."""
        binary = self._binary(mask, self._domain(mask, valid))
        labeled = measure.label(binary)
        regions = measure.regionprops(labeled)

        if len(regions) == 0:
            return 0.0

        areas = [r.area for r in regions]
        mean_area = np.mean(areas)

        log_area = np.log(mean_area + 1)
        min_log, max_log = self.BOUNDS['area_log']
        return np.clip((log_area - min_log) / (max_log - min_log), 0, 1)

    def variance(self, mask: np.ndarray, valid: np.ndarray = None) -> float:
        """Variance normalized to [0, 1]."""
        var = np.var(mask[self._domain(mask, valid)])
        max_var = 0.25
        return np.clip(var / max_var, 0, 1)

    def perimeter_ratio(self, mask: np.ndarray, valid: np.ndarray = None) -> float:
        """Perimeter/sqrt(area) (log, inverted - lower is better)."""
        binary = self._binary(mask, self._domain(mask, valid))
        labeled = measure.label(binary)
        regions = measure.regionprops(labeled)

        if len(regions) == 0:
            return 0.0

        ratios = []
        for r in regions:
            if r.area > 0:
                ratios.append(r.perimeter / np.sqrt(r.area))

        if not ratios:
            return 0.0

        mean_ratio = np.mean(ratios)
        log_ratio = np.log(mean_ratio + 1)
        min_log, max_log = self.BOUNDS['perimeter_log']
        norm = np.clip((log_ratio - min_log) / (max_log - min_log), 0, 1)
        return 1 - norm

    def entropy(self, mask: np.ndarray, valid: np.ndarray = None) -> float:
        """Shannon entropy (mean per pixel, inverted - lower is better)."""
        values = np.clip(mask[self._domain(mask, valid)], 1e-10, 1.0 - 1e-10)
        mean_entropy = -np.mean(values * np.log(values + 1e-10))
        max_entropy = 0.7
        norm = mean_entropy / max_entropy
        return 1.0 - np.clip(norm, 0, 1)

    def mean_confidence(self, mask: np.ndarray, valid: np.ndarray = None) -> float:
        """Mean probability [0, 1]."""
        return float(np.clip(np.mean(mask[self._domain(mask, valid)]), 0, 1))

    def encode(self, mask: np.ndarray, valid: np.ndarray = None) -> np.ndarray:
        """Extract all 7D features normalized to [0, 1].

        `valid` is an optional boolean mask of the cells that are part of the surface. Without it the
        whole raster is used, which is only correct for a surface with no nodata.
        """
        return np.array([
            self.morans_i(mask, valid),
            self.n_components(mask, valid),
            self.mean_area(mask, valid),
            self.variance(mask, valid),
            self.perimeter_ratio(mask, valid),
            self.entropy(mask, valid),
            self.mean_confidence(mask, valid),
        ], dtype=np.float32)

    def get_features(self, mask: np.ndarray, valid: np.ndarray = None) -> dict:
        """Return features as dict (for oracle compatibility)."""
        vec = self.encode(mask, valid)
        return {
            'log_variance': vec[3],  # For backward compatibility
            'morans_i': vec[0],
            'n_components': vec[1],
            'log_area': vec[2],
            'perimeter_ratio': vec[4],
            'entropy': vec[5],
            'mean_confidence': vec[6],
        }
