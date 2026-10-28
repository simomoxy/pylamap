"""
Synthetic landscape generator for the pyLAMAP quickstart.

Produces a small, fully self-contained dataset with the same *shape* as the
real Cyprus survey data used in the paper:

  * ``landscape.tif`` — a 5-band integer GeoTIFF, bands
    ``[dem, aspect, slope, curvature, water]`` (the same band order the
    ``pylamap`` CLI expects for ``--dataset DEM``)
  * ``sites.csv``     — the knownsite table, columns ``[id, px, py, <bands>]``,
    one row per site *pixel* (a site is a patch, not a point)

Nothing here is archaeology. The bands are analytic surfaces, chosen only so
that the environmental niche the synthetic sites occupy is actually learnable
and the quickstart produces a surface with visible structure. Use it to verify
an install and to see the expected input format — not to draw conclusions.

For real data, see ``examples/README.md``.

The sampling deliberately mirrors the positive-unlabelled setting archaeology
actually operates in: of the 6,400 cells on the default map, only ~8 are
*confirmed* sites. Every other cell is unlabelled — not known to be empty.
LAMAP consumes only the confirmed positives, which is precisely why it suits
this regime.
"""

from __future__ import annotations

import numpy as np

# Band order matters: it must match the raster band order, since LAMAP pairs
# knownsite feature columns with raster bands positionally.
BAND_NAMES = ["dem", "aspect", "slope", "curvature", "water"]

# 30 m cells on a UTM 36N grid — plausible Cyprus georeferencing, so the output
# opens in QGIS somewhere sensible rather than at the origin.
PIXEL_SIZE = 30.0
ORIGIN_X = 500_000.0
ORIGIN_Y = 3_900_000.0
EPSG = 32636


def _rescale(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Linearly rescale ``a`` onto ``[lo, hi]``."""
    amin, amax = float(a.min()), float(a.max())
    if amax <= amin:
        return np.full_like(a, lo, dtype=np.float64)
    return lo + (hi - lo) * (a - amin) / (amax - amin)


def make_synthetic_landscape(
    height: int = 80,
    width: int = 80,
    n_sites: int = 8,
    site_radius: int = 2,
    seed: int = 0,
):
    """Build a synthetic environment plus a set of known site patches.

    Returns ``(bands, site_centres, potential)`` where ``bands`` is a dict of
    2-D integer arrays keyed by :data:`BAND_NAMES`, ``site_centres`` is an
    ``(n_sites, 2)`` array of ``(row, col)`` pixel coordinates, and
    ``potential`` is the latent suitability surface the sites were drawn from
    (returned so the quickstart can score its own recovery of it).

    Feature bands are rounded to integers. That is not cosmetic: with
    ``normalization=None`` pyLAMAP keeps features as integers end to end, which
    is what makes the O(1) LUT lookup possible and what matches R's ``densdf``.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]

    # --- Terrain -----------------------------------------------------------
    # A regional tilt with a few hills superimposed, rescaled to metres.
    dem = 0.6 * (xx / width) + 0.2 * (yy / height)
    for _ in range(5):
        cy, cx = rng.integers(0, height), rng.integers(0, width)
        sigma = rng.uniform(8.0, 20.0)
        dem += rng.uniform(0.4, 1.0) * np.exp(
            -((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2)
        )
    dem = _rescale(dem, 0.0, 500.0)

    # Terrain derivatives, exactly as a real DEM preprocessing chain would.
    gy, gx = np.gradient(dem)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = (np.degrees(np.arctan2(-gx, gy)) + 360.0) % 360.0
    curvature = _rescale(
        np.gradient(gx, axis=1) + np.gradient(gy, axis=0), -50.0, 50.0
    )

    # --- Hydrology ---------------------------------------------------------
    # A sinuous river; "water" is distance to it, in cells.
    river_col = width / 2.0 + 0.28 * width * np.sin(2 * np.pi * yy / height)
    water = np.minimum(np.abs(xx - river_col), 60.0)

    # --- Latent site potential --------------------------------------------
    # An environmental niche (gentle ground, mid elevation, near water) times a
    # handful of spatial clusters standing in for cultural/territorial effects.
    niche = (
        np.exp(-(((slope - 4.0) / 5.0) ** 2))
        * np.exp(-(((dem - 220.0) / 90.0) ** 2))
        * np.exp(-((water / 12.0) ** 2))
    )
    margin = site_radius + 1
    clusters = np.zeros((height, width), dtype=np.float64)
    for cy, cx in rng.integers(margin, min(height, width) - margin, size=(6, 2)):
        clusters += np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 6.0**2))
    potential = niche * (clusters / clusters.max())

    # --- Draw the confirmed sites -----------------------------------------
    # Greedily take the highest-potential cells, keeping site patches disjoint
    # and clear of the raster edge.
    centres: list[tuple[int, int]] = []
    scratch = potential.copy()
    scratch[:margin, :] = scratch[-margin:, :] = -np.inf
    scratch[:, :margin] = scratch[:, -margin:] = -np.inf
    min_sep = 2 * site_radius + 1
    while len(centres) < n_sites:
        idx = int(np.argmax(scratch))
        if not np.isfinite(scratch.flat[idx]):
            raise ValueError(
                f"could not place {n_sites} disjoint sites on a "
                f"{height}x{width} raster; use fewer sites or a larger grid"
            )
        cy, cx = divmod(idx, width)
        centres.append((cy, cx))
        r0, r1 = max(0, cy - min_sep), min(height, cy + min_sep + 1)
        c0, c1 = max(0, cx - min_sep), min(width, cx + min_sep + 1)
        scratch[r0:r1, c0:c1] = -np.inf

    bands = {
        "dem": np.round(dem).astype(np.int32),
        "aspect": np.round(aspect).astype(np.int32),
        "slope": np.round(slope).astype(np.int32),
        "curvature": np.round(curvature).astype(np.int32),
        "water": np.round(water).astype(np.int32),
    }
    return bands, np.array(centres, dtype=int), potential


def build_sites_dataframe(bands, site_centres, site_radius: int = 2):
    """Sample the raster at each site patch to build the knownsite table.

    One row per site pixel, columns ``[id, px, py, <band names>]``. ``px`` is
    the column index and ``py`` the row index — pyLAMAP works in pixel space,
    and :func:`pylamap.lamap_jax.build_lamap_context` pairs these against
    ``(col, row)`` cell coordinates.
    """
    import pandas as pd

    height, width = bands[BAND_NAMES[0]].shape
    rows = []
    for site_id, (cy, cx) in enumerate(site_centres, start=1):
        for dy in range(-site_radius, site_radius + 1):
            for dx in range(-site_radius, site_radius + 1):
                py, px = cy + dy, cx + dx
                if not (0 <= py < height and 0 <= px < width):
                    continue
                rows.append(
                    [float(site_id), float(px), float(py)]
                    + [float(bands[b][py, px]) for b in BAND_NAMES]
                )
    return pd.DataFrame(rows, columns=["id", "px", "py"] + BAND_NAMES)


def write_example_dataset(outdir, **kwargs):
    """Generate the dataset and write ``landscape.tif`` + ``sites.csv``.

    Extra keyword arguments are forwarded to :func:`make_synthetic_landscape`.
    Returns ``(raster_path, csv_path, df, potential)``.
    """
    import pathlib

    import rasterio
    from rasterio.transform import from_origin

    site_radius = kwargs.get("site_radius", 2)
    bands, centres, potential = make_synthetic_landscape(**kwargs)
    df = build_sites_dataframe(bands, centres, site_radius=site_radius)

    outdir = pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    raster_path = outdir / "landscape.tif"
    csv_path = outdir / "sites.csv"

    stack = np.stack([bands[b] for b in BAND_NAMES]).astype(np.int32)
    n_bands, height, width = stack.shape
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": n_bands,
        "dtype": "int32",
        "crs": f"EPSG:{EPSG}",
        "transform": from_origin(ORIGIN_X, ORIGIN_Y, PIXEL_SIZE, PIXEL_SIZE),
    }
    with rasterio.open(raster_path, "w", **profile) as dst:
        dst.write(stack)
        for i, name in enumerate(BAND_NAMES, start=1):
            dst.set_band_description(i, name)

    df.to_csv(csv_path, index=False)
    return raster_path, csv_path, df, potential


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--outdir", default="example_data", help="Output directory")
    ap.add_argument("--height", type=int, default=80)
    ap.add_argument("--width", type=int, default=80)
    ap.add_argument("--n-sites", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    raster_path, csv_path, df, _ = write_example_dataset(
        a.outdir, height=a.height, width=a.width, n_sites=a.n_sites, seed=a.seed
    )
    n_cells = a.height * a.width
    print(f"raster : {raster_path}  ({len(BAND_NAMES)} bands, {a.height}x{a.width})")
    print(f"sites  : {csv_path}  ({a.n_sites} sites, {len(df)} site pixels)")
    print(
        f"{a.n_sites} confirmed sites out of {n_cells:,} cells "
        f"({100 * a.n_sites / n_cells:.3f}% of the map)"
    )
