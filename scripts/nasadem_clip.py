"""Rebuild the NASADEM clip of Cyprus from the six public 1 arcsec tiles.

    python scripts/nasadem_clip.py <tile directory> nasadem_clip.tif

The tiles are merged on the grid of the clip the experiments used, 8412 x 4125 pixels from longitude
32.269583 to 34.606250 and latitude 34.562639 to 35.708472. Our clip came from the OpenTopography
API, which sets water to nodata. The public tiles hold elevation there instead, so the water mask of
our clip is shipped next to this script and applied. The result is checked against the values of our
clip and the script raises if they differ.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge

TILES = ["n34e032", "n34e033", "n34e034", "n35e032", "n35e033", "n35e034"]
MASK = Path(__file__).resolve().parent / "cyprus_nasadem_nodata.tif"
NODATA = -32768
#: sha256 of the int16 values of our clip, row major.
VALUES_SHA256 = "7a0c81c20369e237c443205fef484fbca7a5f0bf7506d998143a437d1b11e7f2"


def clip(tile_dir: Path, out: Path) -> None:
    paths = [tile_dir / f"NASADEM_HGT_{t}.tif" for t in TILES]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing tiles in {tile_dir}: {', '.join(missing)}")
    with rasterio.open(MASK) as m:
        water = m.read(1).astype(bool)
        grid = dict(crs=m.crs, transform=m.transform, width=m.width, height=m.height)
        bounds, res = tuple(m.bounds), m.res
    srcs = [rasterio.open(p) for p in paths]
    try:
        merged, transform = merge(srcs, bounds=bounds, res=res, nodata=NODATA)
    finally:
        for s in srcs:
            s.close()
    dem = merged[0].astype(np.int16)
    if dem.shape != water.shape or not transform.almost_equals(grid["transform"]):
        raise ValueError(f"merged grid {dem.shape} {transform} is not the clip grid "
                         f"{water.shape} {grid['transform']}")
    dem[water] = NODATA
    digest = hashlib.sha256(dem.tobytes()).hexdigest()
    if digest != VALUES_SHA256:
        raise ValueError(f"the rebuilt clip differs from ours (values sha256 {digest}). "
                         "The tiles may have been reprocessed since.")
    with rasterio.open(out, "w", driver="GTiff", count=1, dtype="int16", nodata=NODATA,
                       compress="deflate", **grid) as o:
        o.write(dem, 1)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    clip(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"wrote {sys.argv[2]}, identical to the clip the experiments used")
