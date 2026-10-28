"""Check a data store against the inputs the shipped results were computed from.

    python scripts/check_store.py data benchmark/cyprus_inputs.values.sha256 [prefix]

Each line of the listing names a file by its path in the store. A raster is compared by its values
and its grid: data type, shape, transform, EPSG code, nodata and band names. Compression and file
layout are ignored, since they change with the GDAL version while the values do not. Any other file
is compared by its bytes. With a prefix, such as `cyprus`, only the files under it are checked.
Prints OK, FAILED or MISSING per file and exits 1 unless every file is OK.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import rasterio

RASTERS = (".tif", ".tiff")


def value_digest(path: Path) -> str:
    """sha256 of a raster's grid and values, or of the bytes of any other file."""
    path = Path(path)
    if path.suffix.lower() not in RASTERS:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    with rasterio.open(path) as r:
        a = r.read()
        head = (f"{a.dtype.str} {a.shape} {tuple(r.transform)[:6]!r} EPSG:{r.crs.to_epsg()} "
                f"nodata={r.nodata!r} bands={list(r.descriptions)!r}")
    h = hashlib.sha256(head.encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        raise SystemExit(__doc__)
    root, listing = Path(argv[0]), Path(argv[1])
    prefix = argv[2] if len(argv) == 3 else ""
    entries = [line.split(None, 1) for line in listing.read_text().splitlines() if line.strip()]
    entries = [(sha, rel) for sha, rel in entries if rel.startswith(prefix)]
    if not entries:
        raise SystemExit(f"no file in {listing} starts with {prefix!r}")
    bad = 0
    for sha, rel in entries:
        p = root / rel
        if not p.is_file():
            status = "MISSING"
        elif value_digest(p) != sha:
            status = "FAILED"
        else:
            status = "OK"
        bad += status != "OK"
        print(f"{rel}: {status}")
    if bad:
        print(f"{bad} file(s) differ from the inputs of the shipped results")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
