"""
Label Creation Module
=====================

Functions for creating archaeological site labels with circular inflation.
ALIGNED across Cyprus and Sagalassos pipelines.
"""

import os
import logging
import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS, Transformer

logger = logging.getLogger(__name__)


def inflate_labels_with_radius(df, dem_path, output_folder, period, target_radii=[1, 100, 295, 500],
                               coord_cols=('Longitude', 'Latitude'), source_crs='EPSG:4326'):
    """
    Create inflated circular labels with specified radii in meters.

    ALIGNED: Same function for both Cyprus and Sagalassos.
    - Direct circle creation from point coordinates
    - Exact metric radii (not scaling from existing shapes)
    - Circular mask using Euclidean distance

    Args:
        df: DataFrame with settlements
        dem_path: Reference DEM path
        output_folder: Where to save labels
        period: Period name
        target_radii: List of radii in meters (default: [1, 100, 295, 500])
        coord_cols: Tuple of (lon_col, lat_col)
        source_crs: CRS of input coordinates (default: EPSG:4326)

    Returns:
        dict: Paths to label rasters for each radius
    """
    period_df = df[df['consolidated_period'] == period].copy()
    period_df = period_df.drop_duplicates(subset=['ID'])

    logger.info(f"Inflating labels for {period}: {len(period_df)} sites")

    output_paths = {}

    with rasterio.open(dem_path) as dem:
        dem_crs = dem.crs
        dem_transform = dem.transform
        width = dem.width
        height = dem.height

        # Ensure DEM is in a projected CRS so pixel size is in meters
        if dem_crs is None or not dem_crs.is_projected:
            raise ValueError(f"DEM CRS must be projected (meters), got {dem_crs}")

        # Calculate pixel size in meters
        pixel_size_meters = abs(dem_transform.a)
        logger.info(f"  Pixel size: {pixel_size_meters:.2f}m (projected CRS)")

        # Get site coordinates
        csv_crs = CRS.from_string(source_crs)
        transformer = Transformer.from_crs(csv_crs, dem_crs, always_xy=True) if csv_crs != dem_crs else None

        site_coords = []
        for _, row in period_df.iterrows():
            lon, lat = row[coord_cols[0]], row[coord_cols[1]]

            # Transform coordinates if needed
            if transformer is not None:
                x, y = transformer.transform(lon, lat)
            else:
                x, y = lon, lat

            # Convert to pixel coordinates
            px = int((x - dem_transform.c) / dem_transform.a)
            py = int((y - dem_transform.f) / dem_transform.e)

            if 0 <= px < width and 0 <= py < height:
                site_coords.append((px, py))

        logger.info(f"  Valid sites within DEM bounds: {len(site_coords)}")

        # Create inflated labels for each radius
        for radius_m in target_radii:
            labels = np.zeros((height, width), dtype=np.uint8)

            if radius_m == 1:
                # Special case: 1m radius = single pixel per site (no inflation)
                for px, py in site_coords:
                    labels[py, px] = 1
            else:
                # Create circular masks for larger radii
                radius_px = int(radius_m / pixel_size_meters)

                for px, py in site_coords:
                    # Create circular mask
                    y_min = max(0, py - radius_px)
                    y_max = min(height, py + radius_px + 1)
                    x_min = max(0, px - radius_px)
                    x_max = min(width, px + radius_px + 1)

                    y_indices, x_indices = np.ogrid[y_min:y_max, x_min:x_max]
                    distance_sq = (y_indices - py)**2 + (x_indices - px)**2
                    circle_mask = distance_sq <= radius_px**2

                    labels[y_min:y_max, x_min:x_max][circle_mask] = 1

            # Save
            output_path = os.path.join(output_folder, f"{period}_labels_radius={radius_m}.tif")
            meta = dem.meta.copy()
            meta.update({'dtype': rasterio.uint8, 'count': 1, 'nodata': 0})

            with rasterio.open(output_path, 'w', **meta) as dst:
                dst.write(labels, 1)

            pixel_count = np.sum(labels)
            logger.info(f"  Radius {radius_m}m: {pixel_count} pixels marked")
            output_paths[radius_m] = output_path

    return output_paths


def inflate_labels_with_site_ids(df, dem_path, output_folder, period, target_radii=[1, 100, 295, 500],
                                 coord_cols=('Longitude', 'Latitude'), source_crs='EPSG:4326'):
    """
    Create inflated circular labels with site IDs (not binary).

    ALIGNED: Same for both datasets.
    Each site gets a unique integer ID so overlapping sites can be distinguished.

    Args:
        df: DataFrame with settlements (must have 'ID' column)
        dem_path: Reference DEM path
        output_folder: Where to save labels
        period: Period name
        target_radii: List of radii in meters
        coord_cols: Tuple of (lon_col, lat_col)
        source_crs: CRS of input coordinates

    Returns:
        dict: Paths to label rasters with IDs for each radius
    """
    period_df = df[df['consolidated_period'] == period].copy()
    period_df = period_df.drop_duplicates(subset=['ID'])

    logger.info(f"Creating ID-based labels for {period}: {len(period_df)} sites")

    # Create numeric ID mapping for string IDs
    unique_ids = sorted(period_df['ID'].unique())
    id_to_numeric = {site_id: idx + 1 for idx, site_id in enumerate(unique_ids)}
    logger.info(f"  Mapped {len(unique_ids)} unique site IDs to numeric values")

    output_paths = {}

    with rasterio.open(dem_path) as dem:
        dem_crs = dem.crs
        dem_transform = dem.transform
        width = dem.width
        height = dem.height

        pixel_size_meters = abs(dem_transform.a)
        logger.info(f"  Pixel size: {pixel_size_meters:.2f}m")

        # Get site coordinates WITH IDs
        csv_crs = CRS.from_string(source_crs)
        transformer = Transformer.from_crs(csv_crs, dem_crs, always_xy=True) if csv_crs != dem_crs else None

        site_data = []  # List of (px, py, site_id)
        for _, row in period_df.iterrows():
            lon, lat = row[coord_cols[0]], row[coord_cols[1]]
            site_id = id_to_numeric[row['ID']]  # Convert string ID to numeric

            if transformer is not None:
                x, y = transformer.transform(lon, lat)
            else:
                x, y = lon, lat

            px = int((x - dem_transform.c) / dem_transform.a)
            py = int((y - dem_transform.f) / dem_transform.e)

            if 0 <= px < width and 0 <= py < height:
                site_data.append((px, py, site_id))

        # Create inflated labels for each radius
        for radius_m in target_radii:
            labels = np.zeros((height, width), dtype=np.int32)  # int32 for site IDs

            if radius_m == 1:
                # Special case: 1m radius = single pixel per site
                for px, py, site_id in site_data:
                    labels[py, px] = site_id
            else:
                # Create circular masks for larger radii
                radius_px = int(radius_m / pixel_size_meters)

                for px, py, site_id in site_data:
                    # Create circular mask
                    y_min = max(0, py - radius_px)
                    y_max = min(height, py + radius_px + 1)
                    x_min = max(0, px - radius_px)
                    x_max = min(width, px + radius_px + 1)

                    y_indices, x_indices = np.ogrid[y_min:y_max, x_min:x_max]
                    distance_sq = (y_indices - py)**2 + (x_indices - px)**2
                    circle_mask = distance_sq <= radius_px**2

                    # Assign site_id (will overwrite if sites overlap)
                    labels[y_min:y_max, x_min:x_max][circle_mask] = site_id

            # Save with _with_ids suffix
            output_path = os.path.join(output_folder, f"{period}_labels_radius={radius_m}_with_ids.tif")
            meta = dem.meta.copy()
            meta.update({'dtype': rasterio.int32, 'count': 1, 'nodata': 0})

            with rasterio.open(output_path, 'w', **meta) as dst:
                dst.write(labels, 1)

            unique_ids_present = np.unique(labels[labels > 0])
            logger.info(f"  Radius {radius_m}m: {len(unique_ids_present)} unique site IDs")
            output_paths[radius_m] = output_path

    return output_paths
