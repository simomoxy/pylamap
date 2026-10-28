import logging
import re
from pathlib import Path
from typing import List, Optional, Union

import pandas as pd

logger = logging.getLogger(__name__)

TABLE_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def _sanitize_band_name(name: str) -> str:
    """Reduce a GDAL band description to a DataFrame-safe column name."""
    slug = re.sub(r"\W+", "_", name.strip()).strip("_").lower()
    return slug or ""


def read_band_names(path: str, fallback_prefix: str = "band") -> List[str]:
    """Return one column name per band of a raster, in band order.

    LAMAP treats the feature set as whatever the raster provides: the number
    of variables is read from the file rather than fixed by the caller, so a
    single-band DEM and a 40-band stack go through the same code path. Names
    come from each band's GDAL description where one is set, and fall back to
    ``{fallback_prefix}_{i}`` (1-based) where it is not.

    Names are lowercased and reduced to word characters so they can be used as
    DataFrame columns, and duplicates are suffixed, because downstream code
    addresses features by column name and two identical names would silently
    collapse into one.

    Args:
        path: Path to any GDAL-readable raster.
        fallback_prefix: Stem used for bands with no description.

    Returns:
        List of ``count`` unique column names, in band order.
    """
    import rasterio

    with rasterio.open(path) as src:
        descriptions = src.descriptions
        count = src.count

    names: List[str] = []
    seen: dict = {}
    for i in range(count):
        desc = descriptions[i] if i < len(descriptions) else None
        name = _sanitize_band_name(desc) if desc else ""
        if not name:
            name = f"{fallback_prefix}_{i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 1
        names.append(name)
    return names


def load_site_points(
    path: str,
    id_col: Optional[str] = None,
    target_crs=None,
    sheet_name: Union[str, int] = 0,
) -> pd.DataFrame:
    """
    Load site locations from any point source into a DataFrame[id, x, y].

    Parameters
    ----------
    path : str
        CSV/Excel (.csv, .xlsx, .xls) with 'x'/'y' columns, or any vector
        file geopandas can read (Shapefile, GeoPackage, GeoJSON, ...)
        containing point geometries.
    id_col : str, optional
        Column to use as site id for vector sources. Defaults to a
        sequential id (1..N) if omitted. Ignored for CSV/Excel, which use
        their own 'id' column (or generate one the same way if absent).
    target_crs : optional
        CRS to reproject vector geometries into before extracting x/y —
        pass the feature raster's CRS so pixel lookup is correct. Ignored
        for CSV/Excel, which are assumed to already be in the raster's CRS.
    sheet_name : str or int, default 0
        Sheet to read for Excel sources. Ignored otherwise.
    """
    suffix = Path(path).suffix.lower()

    if suffix in TABLE_EXTENSIONS:
        df = pd.read_excel(path, sheet_name=sheet_name) if suffix != ".csv" else pd.read_csv(path)
        missing = {"x", "y"} - set(df.columns)
        if missing:
            raise ValueError(f"Site source {path} is missing required column(s): {missing}")
        if "id" not in df.columns:
            df["id"] = range(1, len(df) + 1)
        return df[["id", "x", "y"]]

    import geopandas as gpd

    gdf = gpd.read_file(path)
    if not (gdf.geom_type == "Point").all():
        raise ValueError(f"{path} contains non-point geometries; only point sites are supported")

    if target_crs is not None and gdf.crs is not None and gdf.crs != target_crs:
        logger.info(f"Reprojecting {path} from {gdf.crs} to {target_crs}")
        gdf = gdf.to_crs(target_crs)

    return pd.DataFrame({
        "id": gdf[id_col].to_numpy() if id_col else range(1, len(gdf) + 1),
        "x": gdf.geometry.x.to_numpy(),
        "y": gdf.geometry.y.to_numpy(),
    })
