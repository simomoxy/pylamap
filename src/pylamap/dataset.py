import re
import logging
import numpy as np
import pandas as pd
import rasterio

from pathlib import Path
from sklearn.decomposition import PCA
from typing import Union, Tuple, Optional, Dict, Any, List, NamedTuple

from pylamap.io import read_band_names
from pylamap.utils_common import nodata_mask, suggest_feature_scale

logger = logging.getLogger(__name__)

class BoundingBox(NamedTuple):
    """Bounding box representation."""
    minx: float
    maxx: float
    miny: float
    maxy: float
    mint: float
    maxt: float

def parse_bounding_box_string(s: str) -> BoundingBox:
    """
    Parse bounding box string format.
    
    Parameters:
    -----------
    s : str
        Bounding box string in format: 
        "BoundingBox(minx=..., maxx=..., miny=..., maxy=..., mint=..., maxt=...)"
    
    Returns:
    --------
    BoundingBox
        Parsed bounding box
    """
    # Use regex to extract the values
    match = re.match(
        r"BoundingBox\(minx=(.*?), maxx=(.*?), miny=(.*?), maxy=(.*?), mint=(.*?), maxt=(.*?)\)", s
    )
    if not match:
        raise ValueError(f"Invalid bounding box format: {s}")
    
    minx, maxx, miny, maxy, mint, maxt = map(float, match.groups())
    return BoundingBox(minx=minx, maxx=maxx, miny=miny, maxy=maxy, mint=mint, maxt=maxt)

class LAMAPDataLoader:
    """
    LAMAP Data Loader with k-fold cross-validation support.
    Supports both uniform and stratified k-fold splits.
    """
    
    def __init__(self,
                 features: Optional[List[str]] = None,
                 feature_path: Optional[str] = None,
                 label_path: Optional[str] = None,
                 uniform_kfold_dir: Optional[str] = None,
                 meta_patches_path: Optional[str] = None,
                 period: str = "",
                 dataset: str = "",
                 kfold: int = 5,
                 use_pca: bool = False,
                 pca_components: int = 3,
                 normalization: str = 'minmax',
                 discretize_features: bool = True,
                 original_label_path: Optional[str] = None,
                 site_coordinates_csv: Optional[str] = None,
                 site_source: Optional[str] = None,
                 site_id_col: Optional[str] = None,
                 site_sheet_name: Union[str, int] = 0,
                 feature_scales: Optional[Union[Dict[str, float], str]] = None):
        """
        Initialize LAMAP Data Loader.

        Parameters:
        -----------
        features : List[str], optional
            Feature names, e.g. ['dem', 'slope', 'aspect'], one per raster
            band in band order. Defaults to the band descriptions stored in
            feature_path (``band_1..band_n`` for bands that carry none), so
            any number of bands works without being declared here. When given
            explicitly the length must equal the raster's band count.
        feature_path : str
            Path to the multiband feature raster (any GDAL-supported raster format)
        label_path : str, optional
            Path to the label raster with site IDs. Required unless
            site_source is given.
        uniform_kfold_dir : str, optional
            Directory containing per-fold label mask files
        meta_patches_path : str, optional
            Path to CSV with patch metadata for stratified k-fold
        period : str
            Period identifier (e.g. 'bronze_age')
        dataset : str
            Dataset identifier (e.g. 'DEM')
        kfold : int
            Number of folds (default: 5)
        use_pca : bool
            Whether to apply PCA to features (default: False)
        pca_components : int
            Number of PCA components when use_pca=True (default: 3)
        normalization : str
            Normalization method: 'minmax', 'standard', or None (default: 'minmax')
        discretize_features : bool
            Round raw feature values to integers before use (default: True).
            This matters for R's densdf-style ECDF, which expects discrete
            values (e.g. DEM/slope/aspect). Set to False when feature_path
            already holds continuous values, such as pre-computed PCA
            scores — rounding those would destroy the components.
        original_label_path : str, optional
            Path to original (non-inflated) label raster for ID transfer
        site_coordinates_csv : str, optional
            Path to CSV with site coordinates for pixel-based ID assignment
            onto an existing label raster (requires label_path)
        site_source : str, optional
            Path to site point locations, used in place of a label raster:
            CSV/Excel (.csv, .xlsx, .xls) with 'x'/'y' columns, or any
            vector format geopandas can read (Shapefile, GeoPackage,
            GeoJSON, ...) with point geometries. Reprojected to the
            feature raster's CRS automatically. When set, label_path is
            not needed for load_full_data().
        site_id_col : str, optional
            Column holding the site id in a vector site_source. Defaults to
            a sequential id if omitted. Ignored for CSV/Excel and for
            label_path.
        site_sheet_name : str or int, default 0
            Sheet to read when site_source is an Excel file. Ignored otherwise.
        feature_scales : dict or 'auto', optional
            Per-band multipliers applied before discretisation, as
            ``{band_name: factor}``. Bands not named keep a factor of 1.

            LAMAP integrates over ``observed +/- max(1, round(sd))`` on an
            integer grid, so a band whose sd is below ~0.5 in its native units
            has its window clamped to +/-1 and stops discriminating between
            cells. Scaling such a band moves it onto a range where one integer
            is a meaningful increment.

            Left at None (the default) nothing is scaled and
            ``check_step_resolution`` reports any band that needs it. Scaling
            is NOT applied automatically, because the factor has to reach every
            backend: R computes its own steps from the raster it reads
            (``run_benchmark.R``, ``max(1, round(sd))``), so a factor applied
            inside this loader alone would make the backends integrate
            different windows. For cross-backend work, bake the factor into the
            feature stack instead, so every backend reads the same values.

            ``'auto'`` derives a factor per band from the raster's valid cells
            and logs what it applied; the factors are recorded on
            ``applied_feature_scales``. Record them with any surface you keep,
            since the surface cannot be reproduced without them.
        """
        if label_path is None and site_source is None:
            raise ValueError("Either label_path or site_source must be provided")
        if feature_path is None:
            raise ValueError("feature_path must be provided")

        # The raster is the authority on how many variables LAMAP sees. Reading
        # the names from it lets the same code serve a one-band DEM and an
        # arbitrarily deep stack; a caller-supplied list is still honoured, but
        # is checked against the file so a stale list cannot silently drop or
        # misname bands (_load_features zips names against band index).
        band_names = read_band_names(feature_path)
        if features is None:
            features = band_names
            logger.info(f"Feature names read from raster: {features}")
        elif len(features) != len(band_names):
            raise ValueError(
                f"{len(features)} feature name(s) given but {feature_path} has "
                f"{len(band_names)} band(s): {band_names}. Pass one name per "
                f"band, or omit `features` to use the raster's own names."
            )

        if use_pca and pca_components > len(band_names):
            raise ValueError(
                f"pca_components={pca_components} exceeds the {len(band_names)} "
                f"band(s) in {feature_path}."
            )

        self.n_bands = len(band_names)
        self.raw_features = list(features)
        self.features = features if not use_pca else [f'pca_{i+1}' for i in range(pca_components)]
        self.feature_path = feature_path
        self.label_path = label_path
        self.uniform_kfold_dir = Path(uniform_kfold_dir) if uniform_kfold_dir else None
        self.meta_patches_path = meta_patches_path
        self.period = period
        self.dataset = dataset
        self.kfold = kfold
        self.use_pca = use_pca
        self.pca_components = pca_components
        self.normalization = normalization
        self.discretize_features = discretize_features
        self.original_label_path = original_label_path
        self.site_coordinates_csv = site_coordinates_csv
        self.site_source = site_source
        self.site_id_col = site_id_col
        self.site_sheet_name = site_sheet_name
        self.feature_scales = feature_scales
        # Filled in by _load_features; record it with any surface you keep.
        self.applied_feature_scales: Dict[str, float] = {}

        # Cache for loaded data
        self._feature_cache = {}
        self._label_cache = None
        self._meta_patches = None
        self._original_label_cache = None
        self._site_coordinates_df = None

        # PCA components
        self.pca = None
        self.scaler = None
        
    def _load_tiff(self, path: str) -> np.ndarray:
        """Load a TIFF file as numpy array."""
        try:
            with rasterio.open(path) as src:
                data = src.read()  # Read first band
                return data.astype(np.float64)
        except Exception as e:
            logger.error(f"Error loading TIFF file {path}: {e}")
            raise
    
    def _normalize_array_minmax(self, array: np.ndarray, feature_name: str) -> np.ndarray:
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
    
    def _normalize_standardize(self, array: np.ndarray, feature_name: str) -> np.ndarray:
        """
        Standardize array using z-score normalization (NumPy implementation).
        
        Parameters:
        -----------
        array : np.ndarray
            Input array to standardize
        feature_name : str
            Name of the feature for getting normalization stats
            
        Returns:
        --------
        np.ndarray
            Standardized array with mean 0 and std 1
        """
        mean_val, std_val = np.nanmean(array), np.nanstd(array)
        # Avoid division by zero
        if std_val == 0:
            std_val = 1e-10
            
        standardized = (array - mean_val) / std_val
        return standardized

    def _normalize_array(self, array: np.ndarray, feature_name: str) -> np.ndarray:
        """
        Normalize array based on specified normalization method.
        
        Parameters:
        -----------
        array : np.ndarray
            Input array to normalize
        feature_name : str
            Name of the feature for getting normalization stats
            
        Returns:
        --------
        np.ndarray
            Normalized array
        """
        if self.normalization == 'minmax':
            return self._normalize_array_minmax(array, feature_name)
        elif self.normalization == 'standard':
            return self._normalize_standardize(array, feature_name)
        else:
            return array  # No normalization

    
    def _resolve_feature_scales(self, features: np.ndarray) -> Dict[str, float]:
        """Resolve ``feature_scales`` into one factor per band, in band order.

        Factors are derived from the raster's own valid cells rather than from
        the loaded site samples, so the value does not shift when a different
        set of sites is loaded.
        """
        spec = self.feature_scales
        if spec is None:
            return {name: 1.0 for name in self.raw_features}
        if isinstance(spec, dict):
            unknown = set(spec) - set(self.raw_features)
            if unknown:
                raise ValueError(
                    f"feature_scales names bands that are not in "
                    f"{self.feature_path}: {sorted(unknown)}. "
                    f"Available: {self.raw_features}"
                )
            return {name: float(spec.get(name, 1.0)) for name in self.raw_features}
        if spec != "auto":
            raise ValueError(
                f"feature_scales must be a dict, 'auto', or None; got {spec!r}"
            )

        scales = {}
        for i, name in enumerate(self.raw_features):
            col = features[i][~nodata_mask(features[i])]
            sd = float(np.std(col, ddof=1)) if col.size > 1 else 0.0
            scales[name] = float(suggest_feature_scale(sd))
        return scales

    def _load_features(self) -> Dict[str, np.ndarray]:
        """Load and cache all feature arrays."""
        features = self._load_tiff(self.feature_path)

        # Scaling is applied before discretisation, because its whole purpose
        # is to change where the integer grid falls relative to the data.
        self.applied_feature_scales = self._resolve_feature_scales(features)
        changed = {k: v for k, v in self.applied_feature_scales.items() if v != 1.0}
        if changed:
            logger.info(f"Applying feature scales: {changed}")
            for i, name in enumerate(self.raw_features):
                s = self.applied_feature_scales[name]
                if s != 1.0:
                    features[i] = features[i] * s

        if self.discretize_features:
            features = np.round(features)
        features = self._apply_pca(features)
        if not self._feature_cache:
            logger.info("Loading feature data...")
            for i,feature_name in enumerate(self.features):
                feature_data = self._normalize_array(features[i], feature_name) #  #
                self._feature_cache[feature_name] = feature_data
        
        return self._feature_cache
    
    def _apply_pca(self, feature_data: np.array) -> np.array:
        """
        Apply PCA to reduce feature dimensionality and renormalize to [0, 1] range.
        
        Parameters:
        -----------
        feature_data : np.array
            Input raster original features
            
        Returns:
        --------
        np.array
            raster data with PCA-transformed features normalized to [0, 1]
        """
        if not self.use_pca:
            return feature_data
        
        logger.info(f"Applying PCA to reduce features to {self.pca_components} components")
        
        c,h,w = feature_data.shape
        X = feature_data.reshape(c, -1).T  # (h*w, c)

        # Nodata cells must not reach the decomposition. Rasters that encode
        # nodata as NaN would make sklearn raise, and rasters that encode it as
        # a sentinel (-32768) would silently dominate the covariance, so both
        # are excluded here and written back as NaN afterwards.
        valid = ~nodata_mask(X).any(axis=1)
        if not valid.any():
            raise ValueError("PCA received no valid (non-nodata) pixels")

        if self.pca is None:
            self.pca = PCA(n_components=self.pca_components)
            self.pca.fit(X[valid])
        X_pca = np.full((X.shape[0], self.pca_components), np.nan, dtype=np.float64)
        X_pca[valid] = self.pca.transform(X[valid])

        # reshape back to (n_components, h, w)
        pca_features = X_pca.reshape(h, w, -1).transpose(2, 0, 1)

        return pca_features
    
    def verify_coordinate_system(self):
        """
        Verify that CSV coordinates and raster coordinates are in the same CRS.
        """
        if not self.site_coordinates_csv:
            logger.warning("No CSV file provided for coordinate verification")
            return
        
        site_coords_df = self._load_site_coordinates()
        if site_coords_df is None:
            return
        
        # Get raster bounds and CRS
        with rasterio.open(self.feature_path) as src:
            raster_bounds = src.bounds
            raster_crs = src.crs
        
        logger.info("=== Coordinate System Verification ===")
        logger.info(f"Raster CRS: {raster_crs}")
        logger.info(f"Raster bounds: {raster_bounds}")
        
        # Check if CSV coordinates are within raster bounds
        csv_x_min, csv_x_max = site_coords_df['x'].min(), site_coords_df['x'].max()
        csv_y_min, csv_y_max = site_coords_df['y'].min(), site_coords_df['y'].max()
        
        logger.info(f"CSV X range: ({csv_x_min}, {csv_x_max})")
        logger.info(f"CSV Y range: ({csv_y_min}, {csv_y_max})")
        
        # Check if CSV coordinates are within raster bounds
        csv_in_bounds = (
            csv_x_min >= raster_bounds.left and csv_x_max <= raster_bounds.right and
            csv_y_min >= raster_bounds.bottom and csv_y_max <= raster_bounds.top
        )
        
        if csv_in_bounds:
            logger.info("✓ CSV coordinates are within raster bounds")
        else:
            logger.warning("✗ CSV coordinates are outside raster bounds!")
            logger.warning("This suggests a coordinate system mismatch.")
            logger.warning("Please ensure CSV and raster use the same CRS (e.g., EPSG:32636)")
        
        # Test coordinate conversion for a sample point
        sample_row = site_coords_df.iloc[0]
        with rasterio.open(self.feature_path) as src:
            pixel_x, pixel_y = ~src.transform * (sample_row['x'], sample_row['y'])
        
        logger.info(f"Sample CSV point ({sample_row['x']}, {sample_row['y']}) -> pixels ({pixel_x}, {pixel_y})")
        
        # Check if converted pixel coordinates are valid
        if (0 <= pixel_x < src.width and 0 <= pixel_y < src.height):
            logger.info("✓ Coordinate conversion successful")
        else:
            logger.warning("✗ Coordinate conversion produced invalid pixel coordinates")
        
        logger.info("=== End Verification ===")
    
    def diagnose_coordinate_system(self, sample_bbox_str: Optional[str] = None) -> None:
        """
        Diagnose coordinate system issues by comparing raster and bbox coordinates.
        
        Parameters:
        -----------
        sample_bbox_str : str, optional
            Sample bbox string to test conversion. If None, uses first bbox from metadata.
        """
        logger.info("=== Coordinate System Diagnosis ===")
        
        # Load raster info
        with rasterio.open(self.feature_path) as src:
            raster_transform = src.transform
            raster_crs = src.crs
            raster_bounds = src.bounds
            raster_shape = src.shape
            
        logger.info(f"Raster CRS: {raster_crs}")
        logger.info(f"Raster bounds (spatial): {raster_bounds}")
        logger.info(f"Raster shape (pixels): {raster_shape}")
        logger.info(f"Raster transform: {raster_transform}")
        
        # Test bbox conversion
        if sample_bbox_str is None and self.meta_patches_path:
            meta_patches = self._load_meta_patches()
            if len(meta_patches) > 0:
                sample_bbox_str = meta_patches.iloc[0]['bbox']
        
        if sample_bbox_str:
            logger.info(f"Testing bbox: {sample_bbox_str}")
            bbox = parse_bounding_box_string(sample_bbox_str)
            logger.info(f"Parsed bbox: {bbox}")
            
            # Check if bbox is within raster bounds
            bbox_in_bounds = (
                bbox.maxx >= raster_bounds.left and bbox.minx <= raster_bounds.right and
                bbox.maxy >= raster_bounds.bottom and bbox.miny <= raster_bounds.top
            )
            logger.info(f"Bbox within raster bounds: {bbox_in_bounds}")
            
            if bbox_in_bounds:
                # Test coordinate conversion
                result = self._convert_bbox_to_pixel_coords(bbox, raster_transform, raster_shape)
                col_min, col_max, row_min, row_max = result
                if all(x is not None for x in result):
                    logger.info(f"Converted to pixels: cols=({col_min}, {col_max}), rows=({row_min}, {row_max})")
                    patch_width = col_max - col_min
                    patch_height = row_max - row_min
                    logger.info(f"Patch size: {patch_width} x {patch_height} pixels")
                else:
                    logger.error("Coordinate conversion failed")
            else:
                logger.error("Bbox is outside raster bounds!")
                logger.info(f"  Bbox X range: ({bbox.minx}, {bbox.maxx})")
                logger.info(f"  Raster X range: ({raster_bounds.left}, {raster_bounds.right})")
                logger.info(f"  Bbox Y range: ({bbox.miny}, {bbox.maxy})")
                logger.info(f"  Raster Y range: ({raster_bounds.bottom}, {raster_bounds.top})")
        
        # Check label statistics
        labels = self._load_labels()
        total_sites = np.sum(labels > 0)
        logger.info(f"Total sites in label image: {total_sites}")
        
        if total_sites > 0:
            site_coords = np.column_stack(np.where(labels > 0))
            logger.info(f"Site coordinate ranges: rows=({site_coords[:, 0].min()}, {site_coords[:, 0].max()}), "
                       f"cols=({site_coords[:, 1].min()}, {site_coords[:, 1].max()})")
        
        logger.info("=== End Diagnosis ===")
        
    def _transfer_ids_from_csv(self, raw_labels: np.ndarray) -> np.ndarray:
        """Transfer site IDs from CSV without recursion."""
        site_coords_df = self._load_site_coordinates()
        if site_coords_df is None:
            return self._fallback_labeling(raw_labels)
        
        # Get raster transform for coordinate conversion
        with rasterio.open(self.feature_path) as src:
            raster_transform = src.transform
        
        # Create output array
        labeled_array = np.zeros_like(raw_labels, dtype=np.int32)
        
        # Convert CSV coordinates to pixel coordinates
        csv_pixel_coords = []
        for _, row in site_coords_df.iterrows():
            try:
                pixel_x, pixel_y = ~raster_transform * (float(row['x']), float(row['y']))
                csv_pixel_coords.append((float(pixel_y), float(pixel_x), float(row['id'])))
            except (ValueError, TypeError) as e:
                logger.warning(f"Error converting coordinates for row {row}: {e}")
                continue
        
        if not csv_pixel_coords:
            return self._fallback_labeling(raw_labels)
        
        csv_pixel_coords = np.array(csv_pixel_coords)
        
        # For each site, assign IDs to nearby pixels
        for site_id in np.unique(csv_pixel_coords[:, 2]):
            site_mask = csv_pixel_coords[:, 2] == site_id
            site_points = csv_pixel_coords[site_mask, :2]
            
            if len(site_points) == 0:
                continue
            
            # Use nearest point approach instead of centroid
            for point_y, point_x in site_points:
                # Round to integer coordinates
                center_y, center_x = int(round(point_y)), int(round(point_x))
                
                # Assign this site ID to pixels within inflation radius
                inflation_radius = 295
                y_min = max(0, center_y - inflation_radius)
                y_max = min(raw_labels.shape[0], center_y + inflation_radius + 1)
                x_min = max(0, center_x - inflation_radius)
                x_max = min(raw_labels.shape[1], center_x + inflation_radius + 1)
                
                # Create circular mask
                y_indices, x_indices = np.ogrid[y_min:y_max, x_min:x_max]
                distance_sq = (y_indices - center_y)**2 + (x_indices - center_x)**2
                circle_mask = distance_sq <= inflation_radius**2
                
                # Only assign to pixels that are actually sites
                site_pixels = raw_labels[y_min:y_max, x_min:x_max] > 0
                assign_mask = circle_mask & site_pixels
                
                labeled_array[y_min:y_max, x_min:x_max][assign_mask] = int(site_id)
        
        return labeled_array
        
    def _transfer_ids_from_original(self, inflated_labels: np.ndarray) -> np.ndarray:
        """Transfer site IDs from original labels without recursion."""
        try:
            # Load original labels directly
            with rasterio.open(self.original_label_path) as src:
                original_labels = src.read().astype(np.float64)
            
            if original_labels.ndim > 2:
                original_labels = original_labels[0]
            
            # Label connected components in original image
            from scipy import ndimage
            labeled_original, num_sites = ndimage.label(original_labels > 0)
            
            # Create output array
            labeled_inflated = np.zeros_like(inflated_labels, dtype=np.int32)
            
            # For each original site, find corresponding inflated pixels
            for site_id in range(1, num_sites + 1):
                site_coords = np.column_stack(np.where(labeled_original == site_id))
                if len(site_coords) == 0:
                    continue
                
                # Use centroid of original site
                centroid_y = np.mean(site_coords[:, 0])
                centroid_x = np.mean(site_coords[:, 1])
                
                # Find inflated pixels near centroid
                inflation_radius = 295
                y_min = max(0, int(centroid_y - inflation_radius))
                y_max = min(inflated_labels.shape[0], int(centroid_y + inflation_radius + 1))
                x_min = max(0, int(centroid_x - inflation_radius))
                x_max = min(inflated_labels.shape[1], int(centroid_x + inflation_radius + 1))
                
                # Create circular mask and assign site ID
                y_indices, x_indices = np.ogrid[y_min:y_max, x_min:x_max]
                distance_sq = (y_indices - centroid_y)**2 + (x_indices - centroid_x)**2
                circle_mask = distance_sq <= inflation_radius**2
                
                site_pixels = inflated_labels[y_min:y_max, x_min:x_max] > 0
                assign_mask = circle_mask & site_pixels
                
                labeled_inflated[y_min:y_max, x_min:x_max][assign_mask] = site_id
            
            return labeled_inflated
        
        except Exception as e:
            logger.warning(f"Error transferring from original labels: {e}")
            return self._fallback_labeling(inflated_labels)
        
    def transfer_site_ids_to_inflated_labels(self, create_new_tif: bool = False) -> Optional[str]:
        """
        Transfer site IDs from original labels to inflated labels using spatial proximity.
        
        Parameters:
        -----------
        create_new_tif : bool
            If True, creates a new TIFF file with proper site IDs
            
        Returns:
        --------
        Optional[str]
            Path to the new TIFF file if created, None otherwise
        """
        if not self.original_label_path:
            logger.warning("No original label path provided for ID transfer")
            return None
        
        # Load both original and inflated labels
        original_labels = self._load_original_labels()
        inflated_labels = self._load_labels()
        
        if original_labels is None:
            logger.warning("Could not load original labels")
            return None
        
        # Ensure we're working with 2D arrays
        if original_labels.ndim > 2:
            original_labels = original_labels[0]  # Take first band
        if inflated_labels.ndim > 2:
            inflated_labels = inflated_labels[0]  # Take first band
        
        # Label connected components in original image (each gets unique ID)
        from scipy import ndimage
        
        # Create labeled array from original sites
        labeled_original, num_sites = ndimage.label(original_labels > 0)
        
        logger.info(f"Found {num_sites} unique sites in original labels")
        
        # Create output array for inflated labels with proper IDs
        inflated_with_ids = np.zeros_like(inflated_labels, dtype=np.int32)
        
        # For each site in original labels, find corresponding pixels in inflated labels
        for site_id in range(1, num_sites + 1):
            # Get coordinates of this site in original labels
            site_coords = np.column_stack(np.where(labeled_original == site_id))
            
            if len(site_coords) == 0:
                continue
            
            # Calculate centroid of the original site
            centroid_y = np.mean(site_coords[:, 0])
            centroid_x = np.mean(site_coords[:, 1])
            
            # Find all inflated pixels within a reasonable distance from centroid
            # This handles the inflation while maintaining site identity
            y_coords, x_coords = np.where(inflated_labels > 0)
            
            # Calculate distance from each inflated pixel to centroid
            distances = np.sqrt((y_coords - centroid_y)**2 + (x_coords - centroid_x)**2)
            
            # Assign this site ID to inflated pixels within maximum inflation radius
            max_inflation_radius = 300  # Adjust based on your known inflation radius (295)
            nearby_mask = distances <= max_inflation_radius
            
            if np.any(nearby_mask):
                inflated_with_ids[y_coords[nearby_mask], x_coords[nearby_mask]] = site_id
                logger.debug(f"Site {site_id}: assigned to {np.sum(nearby_mask)} inflated pixels")
        
        # Handle any remaining inflated pixels that didn't get assigned (should be rare)
        unassigned_mask = (inflated_labels > 0) & (inflated_with_ids == 0)
        if np.any(unassigned_mask):
            logger.warning(f"{np.sum(unassigned_mask)} pixels remain unassigned")
            # Assign new IDs to remaining pixels (cluster them)
            from sklearn.cluster import DBSCAN
            unassigned_coords = np.column_stack(np.where(unassigned_mask))
            
            if len(unassigned_coords) > 0:
                clustering = DBSCAN(eps=10, min_samples=1).fit(unassigned_coords)
                for i, cluster_id in enumerate(np.unique(clustering.labels_)):
                    if cluster_id >= 0:  # Skip noise points
                        cluster_mask = clustering.labels_ == cluster_id
                        new_site_id = num_sites + i + 1
                        inflated_with_ids[unassigned_coords[cluster_mask, 0], 
                                        unassigned_coords[cluster_mask, 1]] = new_site_id
        
        if create_new_tif:
            # Save the new labeled TIFF
            output_path = self.label_path.replace('.tif', '_with_ids.tif')
            
            # Copy metadata from original label file
            with rasterio.open(self.label_path) as src:
                profile = src.profile
                profile.update(dtype=rasterio.int32, count=1)
            
            with rasterio.open(output_path, 'w', **profile) as dst:
                dst.write(inflated_with_ids.astype(np.int32), 1)
            
            logger.info(f"Created new labeled TIFF with proper site IDs: {output_path}")
            return output_path
        
        # Update the internal label cache with proper IDs
        self._label_cache = inflated_with_ids
        return None

    def _load_labels(self) -> np.ndarray:
        """Load label data with proper site IDs, avoiding recursion."""
        if self._label_cache is None:
            logger.info(f"Loading labels from {self.label_path}")

            with rasterio.open(self.label_path) as src:
                raw_labels = src.read().astype(np.float64)

            unique_ids = np.unique(raw_labels)
            total_sites = len(unique_ids) - 1 if 0 in unique_ids else len(unique_ids)
            logger.info(f"Label unique site IDs: {unique_ids}")
            logger.info(f"Total sites in labels: {total_sites}")
            self._label_cache = raw_labels

        return self._label_cache
    
    def _load_meta_patches(self) -> pd.DataFrame:
        """Load meta patches data."""
        if self._meta_patches is None and self.meta_patches_path:
            self._meta_patches = pd.read_csv(self.meta_patches_path)
        return self._meta_patches
    
    def _load_original_labels(self) -> np.ndarray:
        """Load original non-inflated labels."""
        if self.original_label_path and self._original_label_cache is None:
            self._original_label_cache = self._load_tiff(self.original_label_path)
        return self._original_label_cache
    
    def _load_site_coordinates(self) -> Optional[pd.DataFrame]:
        """Load site coordinates from CSV file with proper data type handling."""
        if self.site_coordinates_csv and self._site_coordinates_df is None:
            try:
                # Load CSV with explicit dtype conversion
                self._site_coordinates_df = pd.read_csv(self.site_coordinates_csv)
                
                # Convert columns to numeric, coercing errors to NaN
                for col in ['x', 'y', 'id']:
                    if col in self._site_coordinates_df.columns:
                        self._site_coordinates_df[col] = pd.to_numeric(self._site_coordinates_df[col], errors='coerce')
                
                # Drop rows with NaN values in essential columns
                self._site_coordinates_df = self._site_coordinates_df.dropna(subset=['x', 'y'])
                
                # If ID column has issues, create sequential IDs
                if 'id' not in self._site_coordinates_df.columns or self._site_coordinates_df['id'].isna().all():
                    self._site_coordinates_df['id'] = range(1, len(self._site_coordinates_df) + 1)
                
                logger.info(f"Loaded {len(self._site_coordinates_df)} site coordinates from {self.site_coordinates_csv}")
                logger.info(f"Data types: {self._site_coordinates_df.dtypes.to_dict()}")
                
            except Exception as e:
                logger.warning(f"Could not load site coordinates: {e}")
                self._site_coordinates_df = None
        
        return self._site_coordinates_df
    
    def _convert_bbox_to_pixel_coords(self, bbox: BoundingBox, 
                                raster_transform: rasterio.Affine,
                                raster_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
        """
        Convert bounding box coordinates to pixel coordinates.
        
        Parameters:
        -----------
        bbox : BoundingBox
            Bounding box in spatial coordinates
        raster_transform : rasterio.Affine
            Raster transformation matrix
        raster_shape : Tuple[int, int]
            Shape of the raster (height, width)
            
        Returns:
        --------
        Tuple[int, int, int, int]
            Pixel coordinates (col_min, col_max, row_min, row_max)
        """
        try:
            if len(raster_shape) > 2:
                raster_shape = raster_shape[1:]  # Use height, width
            # Convert spatial coordinates to pixel coordinates
            # Note: rasterio uses (x, y) order for spatial coordinates
            result_min = ~raster_transform * (bbox.minx, bbox.miny)
            result_max = ~raster_transform * (bbox.maxx, bbox.maxy)
            
            # Handle case where transform returns more than 2 values
            # Take only the first two values (x, y coordinates)
            col_min, row_max = result_min[0], result_min[1]
            col_max, row_min = result_max[0], result_max[1]
            
            # Round to integers
            col_min, col_max = int(np.floor(col_min)), int(np.ceil(col_max))
            row_min, row_max = int(np.floor(row_min)), int(np.ceil(row_max))
            
            # Ensure valid bounds within raster
            height, width = raster_shape
            col_min = max(0, min(col_min, width))
            col_max = max(0, min(col_max, width))
            row_min = max(0, min(row_min, height))
            row_max = max(0, min(row_max, height))
            
            # Check if bounds are valid
            if col_min >= col_max or row_min >= row_max:
                logger.debug(f"Invalid pixel bounds after conversion: "
                        f"cols=({col_min}, {col_max}), rows=({row_min}, {row_max}) "
                        f"for bbox {bbox}")
                return None, None, None, None
            
            logger.debug(f"Converted bbox {bbox} to pixel coords: "
                        f"cols=({col_min}, {col_max}), rows=({row_min}, {row_max})")
            
            return col_min, col_max, row_min, row_max
            
        except Exception as e:
            logger.warning(f"Error converting bbox {bbox} to pixel coordinates: {e}")
            return None, None, None, None
        
    def transfer_site_ids_from_csv(self, create_new_tif: bool = False) -> Optional[str]:
        """
        Transfer site IDs from CSV file to inflated labels using coordinate matching.
        
        Parameters:
        -----------
        create_new_tif : bool
            If True, creates a new TIFF file with proper site IDs
            
        Returns:
        --------
        Optional[str]
            Path to the new TIFF file if created, None otherwise
        """
        if not self.site_coordinates_csv:
            logger.warning("No site coordinates CSV provided for ID transfer")
            return None
        
        # Load site coordinates from CSV
        site_coords_df = self._load_site_coordinates()
        if site_coords_df is None:
            logger.warning("Could not load site coordinates from CSV")
            return None
        
        # Load inflated labels
        inflated_labels = self._load_tiff(self.label_path)
        if inflated_labels.ndim > 2:
            inflated_labels = inflated_labels[0]  # Take first band
        
        # Get raster transform for coordinate conversion
        with rasterio.open(self.feature_path) as src:
            raster_transform = src.transform
            raster_crs = src.crs
        
        logger.info(f"Raster CRS: {raster_crs}")
        logger.info(f"CSV coordinates sample: {site_coords_df[['x', 'y']].head().values}")
        
        # Create output array for inflated labels with proper IDs
        inflated_with_ids = np.zeros_like(inflated_labels, dtype=np.int32)
        
        # Convert CSV coordinates to pixel coordinates
        csv_pixel_coords = []
        for _, row in site_coords_df.iterrows():
            # Convert spatial coordinates to pixel coordinates
            pixel_x, pixel_y = ~raster_transform * (row['x'], row['y'])
            csv_pixel_coords.append((pixel_y, pixel_x, row['id']))  # (row, col, site_id)
        
        csv_pixel_coords = np.array(csv_pixel_coords)
        logger.info(f"Converted {len(csv_pixel_coords)} CSV coordinates to pixel space")
        
        # For each site in CSV, find corresponding pixels in inflated labels
        assigned_count = 0
        for site_id in np.unique(csv_pixel_coords[:, 2]):
            # Get all CSV points for this site
            site_mask = csv_pixel_coords[:, 2] == site_id
            site_csv_coords = csv_pixel_coords[site_mask, :2]  # (row, col) coordinates
            
            if len(site_csv_coords) == 0:
                continue
            
            # Calculate centroid of the CSV points for this site
            centroid_y = np.mean(site_csv_coords[:, 0])
            centroid_x = np.mean(site_csv_coords[:, 1])
            
            # Find all inflated pixels
            y_coords, x_coords = np.where(inflated_labels > 0)
            
            # Calculate distance from each inflated pixel to centroid
            distances = np.sqrt((y_coords - centroid_y)**2 + (x_coords - centroid_x)**2)
            
            # Assign this site ID to inflated pixels within inflation radius
            inflation_radius = 295  # Your known inflation radius
            nearby_mask = distances <= inflation_radius
            
            if np.any(nearby_mask):
                inflated_with_ids[y_coords[nearby_mask], x_coords[nearby_mask]] = site_id
                assigned_count += np.sum(nearby_mask)
                logger.debug(f"Site {int(site_id)}: assigned to {np.sum(nearby_mask)} inflated pixels")
        
        logger.info(f"Assigned {assigned_count} pixels to {len(np.unique(csv_pixel_coords[:, 2]))} sites from CSV")
        
        # Handle any remaining inflated pixels that didn't get assigned
        unassigned_mask = (inflated_labels > 0) & (inflated_with_ids == 0)
        if np.any(unassigned_mask):
            unassigned_count = np.sum(unassigned_mask)
            logger.warning(f"{unassigned_count} pixels remain unassigned from CSV")
            
            # Option 1: Assign new IDs to remaining pixels
            from sklearn.cluster import DBSCAN
            unassigned_coords = np.column_stack(np.where(unassigned_mask))
            
            if len(unassigned_coords) > 0:
                clustering = DBSCAN(eps=10, min_samples=1).fit(unassigned_coords)
                max_existing_id = np.max(csv_pixel_coords[:, 2]) if len(csv_pixel_coords) > 0 else 0
                
                for i, cluster_id in enumerate(np.unique(clustering.labels_)):
                    if cluster_id >= 0:  # Skip noise points
                        cluster_mask = clustering.labels_ == cluster_id
                        new_site_id = max_existing_id + i + 1
                        inflated_with_ids[unassigned_coords[cluster_mask, 0], 
                                        unassigned_coords[cluster_mask, 1]] = new_site_id
            
            logger.info(f"Assigned {unassigned_count} unassigned pixels to new site IDs")
        
        if create_new_tif:
            # Save the new labeled TIFF
            output_path = self.label_path.replace('.tif', '_csv_ids.tif')
            
            # Copy metadata from original label file
            with rasterio.open(self.label_path) as src:
                profile = src.profile
                profile.update(dtype=rasterio.int32, count=1)
            
            with rasterio.open(output_path, 'w', **profile) as dst:
                dst.write(inflated_with_ids.astype(np.int32), 1)
            
            logger.info(f"Created new labeled TIFF with CSV-based site IDs: {output_path}")
            return output_path
        
        # Update the internal label cache with proper IDs
        self._label_cache = inflated_with_ids
        return None
    
    def _fallback_labeling(self, labels: np.ndarray) -> np.ndarray:
        """Fallback labeling using connected components."""
        from scipy import ndimage
        labeled, num_sites = ndimage.label(labels > 0)
        logger.info(f"Fallback: assigned {num_sites} site IDs via connected components")
        return labeled
        
    def _load_points_from_source(self) -> np.ndarray:
        """
        Load sites directly from self.site_source (CSV or vector file) and
        convert to pixel coordinates against the feature raster's grid.

        Returns:
        --------
        np.ndarray
            Array of shape (n_sites, 3) with (y, x, site_id), same layout
            as _extract_sites_from_mask.
        """
        from pylamap.io import load_site_points

        with rasterio.open(self.feature_path) as src:
            raster_transform = src.transform
            raster_crs = src.crs

        points_df = load_site_points(
            self.site_source, id_col=self.site_id_col, target_crs=raster_crs,
            sheet_name=self.site_sheet_name,
        )

        rows, cols = rasterio.transform.rowcol(
            raster_transform, points_df['x'].to_numpy(), points_df['y'].to_numpy()
        )
        site_data = np.column_stack([
            np.asarray(rows, dtype=np.int32),
            np.asarray(cols, dtype=np.int32),
            points_df['id'].to_numpy(dtype=np.int32),
        ])
        return site_data

    def _extract_sites_from_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Extract site coordinates from mask with proper site IDs.

        Returns:
        --------
        np.ndarray
            Array of shape (n_sites, 3) with (y, x, site_id)
        """
        # Ensure we're working with a 2D array
        if mask.ndim > 2:
            mask = mask.squeeze()
        
        # Get all non-zero pixels and their site IDs
        y_coords, x_coords = np.where(mask > 0)
        site_ids = mask[y_coords, x_coords]
        
        # Convert coordinates to integers for indexing, but keep as float for DataFrame
        y_coords_int = y_coords.astype(np.int32)  # For indexing
        x_coords_int = x_coords.astype(np.int32)  # For indexing
        site_ids_float = site_ids.astype(np.int32)  # For DataFrame
        
        # Stack coordinates with site IDs
        site_data = np.column_stack([y_coords_int, x_coords_int, site_ids_float])
        
        return site_data

    
    def _create_dataframe(self, site_data: np.ndarray, features: Dict[str, np.ndarray]) -> pd.DataFrame:
        """
        Create DataFrame with proper site IDs and boundary checking.
        """
        n_sites = len(site_data)

        # Use integer coordinates for indexing, but store as float in DataFrame
        y_coords_int = site_data[:, 0].astype(np.int32)  # For indexing
        x_coords_int = site_data[:, 1].astype(np.int32)  # For indexing

        feature_shape = next(iter(features.values())).shape
        logger.info(f"Feature array shape: {feature_shape}")
        logger.info(f"Y coordinates range: {y_coords_int.min()} to {y_coords_int.max()}")
        logger.info(f"X coordinates range: {x_coords_int.min()} to {x_coords_int.max()}")
        
        # Check for out-of-bounds coordinates and filter them
        valid_mask = (
            (y_coords_int >= 0) & 
            (y_coords_int < feature_shape[0]) &
            (x_coords_int >= 0) & 
            (x_coords_int < feature_shape[1])
        )
        
        if not np.all(valid_mask):
            invalid_count = np.sum(~valid_mask)
            logger.warning(f"Filtering {invalid_count} out-of-bounds coordinates")
            
            # Filter out invalid coordinates
            y_coords_int = y_coords_int[valid_mask]
            x_coords_int = x_coords_int[valid_mask]
            site_ids = site_data[valid_mask, 2].astype(np.float64)
            n_sites = len(y_coords_int)
        else:
            site_ids = site_data[:, 2].astype(np.float64)
        
        logger.info(f"Using {n_sites} valid site coordinates after filtering")
        
        # Create base DataFrame with coordinates and proper site IDs
        df_data = {
            'id': site_ids,  # Site IDs
            'px': x_coords_int.astype(np.float64),     # x coordinates (as float)
            'py': y_coords_int.astype(np.float64),     # y coordinates (as float)
        }
        
        # Add feature values at site locations - use integer coordinates for indexing
        for feature_name, feature_array in features.items():
            # Double-check bounds (should be redundant but safe)
            valid_indices = (
                (y_coords_int >= 0) & (y_coords_int < feature_array.shape[0]) &
                (x_coords_int >= 0) & (x_coords_int < feature_array.shape[1])
            )
            
            if not np.all(valid_indices):
                logger.error("Still have invalid indices after filtering!")
                # Handle remaining invalid indices
                feature_values = np.full(n_sites, np.nan, dtype=np.float64)
                feature_values[valid_indices] = feature_array[y_coords_int[valid_indices], x_coords_int[valid_indices]]
            else:
                feature_values = feature_array[y_coords_int, x_coords_int]
            
            df_data[feature_name] = feature_values.astype(np.float64)
        
        df = pd.DataFrame(df_data)
        
        return df
    
    def get_pca_info(self) -> Optional[Dict[str, Any]]:
        """
        Get information about the PCA transformation.
        
        Returns:
        --------
        Optional[Dict[str, Any]]
            Dictionary with PCA information if PCA is used, None otherwise
        """
        if not self.use_pca or self.pca is None:
            return None
        
        return {
            'explained_variance_ratio': self.pca.explained_variance_ratio_,
            'total_explained_variance': sum(self.pca.explained_variance_ratio_),
            'components': self.pca.components_,
            'n_components': self.pca.n_components_,
            'feature_names': [col for col in self.features if col not in ['id', 'px', 'py']]
        }
    
    def load_full_data(self) -> pd.DataFrame:
        """
        Load full dataset without k-fold splitting.
        
        Returns:
        --------
        pd.DataFrame
            Complete dataset in required format
        """
        logger.info("Loading full dataset...")

        # Load features
        features = self._load_features()

        # Extract site coordinates: vector/CSV point source takes priority
        # over a label raster mask when both were somehow given.
        if self.site_source is not None:
            site_coords = self._load_points_from_source()
            logger.info(f"Found {len(site_coords)} sites from site_source")
        else:
            labels = self._load_labels()
            site_coords = self._extract_sites_from_mask(labels)
            logger.info(f"Found {len(site_coords)} sites")

        # Create DataFrame
        df = self._create_dataframe(site_coords, features)
        return df
    
    def load_uniform_kfold(self, fold_id: int) -> pd.DataFrame:
        """
        Load data for specific uniform k-fold.
        
        Parameters:
        -----------
        fold_id : int
            Fold identifier
            
        Returns:
        --------
        pd.DataFrame
            Fold-specific dataset
        """
        if not self.uniform_kfold_dir:
            raise ValueError("uniform_kfold_dir not specified")
        
        logger.info(f"Loading uniform k-fold data for fold {fold_id}...")
        
        # Load features
        features = self._load_features()
        
        # Load fold-specific mask
        fold_mask_path = self.uniform_kfold_dir / f"{self.period}_labels_radius=295_train_fold_{fold_id}.tif"
        fold_mask = self._load_tiff(str(fold_mask_path))
        
        # Extract site coordinates
        site_coords = self._extract_sites_from_mask(fold_mask)
        logger.info(f"Found {len(site_coords)} sites in fold {fold_id}")
        
        # Create DataFrame
        df = self._create_dataframe(site_coords, features)
        return df
    
    def load_stratified_kfold(self, fold_id: int, split: str = 'train') -> pd.DataFrame:
        """
        Load data for specific stratified k-fold.
        
        Parameters:
        -----------
        fold_id : int
            Fold identifier
        split : str
            Either 'train' or 'val' - determines which patches to use
            
        Returns:
        --------
        pd.DataFrame
            Fold-specific dataset
        """
        if not self.meta_patches_path:
            raise ValueError("meta_patches_path not specified")
        
        logger.info(f"Loading stratified k-fold data for fold {fold_id} ({split} split)...")
        
        # Load metadata and features
        meta_patches = self._load_meta_patches()
        features = self._load_features()
        
        # Filter patches for this fold based on split
        if split == 'train':
            fold_patches = meta_patches[meta_patches['fold'] != fold_id]
        elif split == 'val':
            fold_patches = meta_patches[meta_patches['fold'] == fold_id]
        else:
            raise ValueError(f"Invalid split: {split}. Must be 'train' or 'val'")
        
        if len(fold_patches) == 0:
            raise ValueError(f"No patches found for fold {fold_id} ({split} split)")
        
        logger.info(f"Found {len(fold_patches)} patches in fold {fold_id} ({split} split)")
        
        # Parse bounding boxes
        bboxes = [parse_bounding_box_string(bbox_str) for bbox_str in fold_patches['bbox']]
        
        # Load labels and get raster info for coordinate conversion
        labels = self._load_labels()
        
        # Get raster transform and CRS from one of the feature files
        with rasterio.open(self.feature_path) as src:
            raster_transform = src.transform
            raster_crs = src.crs
            raster_bounds = src.bounds
            
        logger.info(f"Raster CRS: {raster_crs}")
        logger.info(f"Raster bounds: {raster_bounds}")
        logger.info(f"Raster shape: {labels.shape}")
        logger.info(f"Sample bbox: {bboxes[0] if bboxes else 'None'}")
        
        # Check if bounding boxes are within raster bounds
        valid_bboxes = []
        for bbox in bboxes:
            # Check if bbox intersects with raster bounds
            if (bbox.maxx >= raster_bounds.left and bbox.minx <= raster_bounds.right and
                bbox.maxy >= raster_bounds.bottom and bbox.miny <= raster_bounds.top):
                valid_bboxes.append(bbox)
            else:
                logger.debug(f"Bbox {bbox} is outside raster bounds {raster_bounds}")
        
        if not valid_bboxes:
            logger.warning(f"No valid bboxes found for fold {fold_id} ({split} split)")
            logger.warning(f"Raster bounds: {raster_bounds}")
            logger.warning(f"Sample bboxes: {bboxes[:3] if len(bboxes) >= 3 else bboxes}")
            raise ValueError(f"No valid patches found for fold {fold_id} ({split} split)")
        
        logger.info(f"Found {len(valid_bboxes)} valid patches (out of {len(bboxes)})")
        
        # Extract all sites from these patches
        all_site_coords = []

        for i,bbox in enumerate(valid_bboxes):
            # Convert bbox to pixel coordinates
            result = self._convert_bbox_to_pixel_coords(bbox, raster_transform, labels.shape)
            col_min, col_max, row_min, row_max = result
            
            if any(x is None for x in result):
                logger.debug(f"Skipping bbox with invalid pixel coordinates: {bbox}")
                continue
            
            logger.debug(f"Processing patch: rows={row_min}:{row_max}, cols={col_min}:{col_max}")
            
            # Extract patch region from labels
            if len(labels.shape) == 3:
                patch_labels = labels[0, row_min:row_max, col_min:col_max]  # Take first band
            else:
                patch_labels = labels[row_min:row_max, col_min:col_max]
            site_count = np.sum(patch_labels > 0)

            # Check if patch has any positive labels
            if np.sum(patch_labels > 0) == 0:
                logger.debug(f"No sites found in patch {bbox}")
                continue
            
            # Get site coordinates within patch
            patch_site_coords = self._extract_sites_from_mask(patch_labels)
            
            # Adjust coordinates to global coordinate system
            if len(patch_site_coords) > 0:
                patch_site_coords[:, 0] += row_min  # Adjust row coordinates
                patch_site_coords[:, 1] += col_min  # Adjust col coordinates
                all_site_coords.append(patch_site_coords)
                logger.debug(f"Found {len(patch_site_coords)} sites in patch")
        
        if not all_site_coords:
            logger.warning(f"No sites found in any patches for fold {fold_id} ({split} split)")
            # Let's check if there are any sites in the entire label image
            total_sites = np.sum(labels > 0)
            logger.warning(f"Total sites in entire label image: {total_sites}")
            raise ValueError(f"No sites found in fold {fold_id} ({split} split)")
        
        # Combine all site coordinates
        site_coords = np.vstack(all_site_coords)
        
        logger.info(f"Total sites in fold {fold_id} ({split} split): {len(site_coords)}")
        
        # Create DataFrame
        df = self._create_dataframe(site_coords, features)
        return df
    
    def load_data(self, mode: str = 'full', fold_id: Optional[int] = None, split: str = 'train') -> pd.DataFrame:
        """
        Main data loading function with mode selection.
        
        Parameters:
        -----------
        mode : str
            Loading mode: 'full', 'uniform_kfold', or 'stratified_kfold'
        fold_id : int, optional
            Fold identifier (required for k-fold modes)
        split : str
            Split type for stratified k-fold: 'train' or 'val'
            
        Returns:
        --------
        pd.DataFrame
            Loaded dataset in required format
        """
        if mode == 'full':
            return self.load_full_data()
        elif mode == 'uniform_kfold':
            if fold_id is None:
                raise ValueError("fold_id required for uniform_kfold mode")
            return self.load_uniform_kfold(fold_id)
        elif mode == 'stratified_kfold':
            if fold_id is None:
                raise ValueError("fold_id required for stratified_kfold mode")
            return self.load_stratified_kfold(fold_id, split)
        else:
            raise ValueError(f"Unknown mode: {mode}")
    
    def get_all_kfold_data(self, mode: str = 'stratified_kfold') -> Dict[int, Dict[str, pd.DataFrame]]:
        """
        Get all k-fold data splits at once.
        
        Parameters:
        -----------
        mode : str
            K-fold mode: 'uniform_kfold' or 'stratified_kfold'
            
        Returns:
        --------
        Dict[int, Dict[str, pd.DataFrame]]
            Dictionary with structure: {fold_id: {'train': df, 'val': df}}
        """
        all_data = {}
        
        for fold in range(self.kfold):
            all_data[fold] = {}
            
            if mode == 'uniform_kfold':
                # For uniform k-fold, we only have the validation fold
                all_data[fold]['val'] = self.load_data(mode, fold_id=fold)
            elif mode == 'stratified_kfold':
                # For stratified k-fold, we have both train and val
                all_data[fold]['train'] = self.load_data(mode, fold_id=fold, split='train')
                all_data[fold]['val'] = self.load_data(mode, fold_id=fold, split='val')
            else:
                raise ValueError(f"Invalid mode for k-fold: {mode}")
        
        return all_data
