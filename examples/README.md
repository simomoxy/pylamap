# Examples

## Quickstart (no data required)

```bash
pip install pylamap
python examples/quickstart.py
```

Generates a synthetic landscape, runs the JAX backend over all 6,400 cells, and
reports how well the resulting surface recovers the latent site potential.
Takes a few seconds on a laptop CPU. Expected output:

```
[1/3] raster example_output/landscape.tif  bands=['dem', 'aspect', 'slope', 'curvature', 'water']
      sites  example_output/sites.csv  8 sites / 200 site pixels
      8 confirmed sites out of 6,400 cells (0.125% of the map) — the rest are unlabelled, not known-empty
[2/3] running JAX backend over 6,400 cells ...
[3/3] surface example_output/lamap_surface.tif  0.60s (10,721 cells/s)
      range      : [0, 1]
      in support : 50.8% of cells nonzero
      rank AUC   : 0.914  (0.5 = chance)
```

The AUC is a wiring check, not a validation of LAMAP. The generator and the
model share an assumption — that sites occupy a compact environmental niche —
so a high score means the pipeline is correctly connected, nothing more. Real
equivalence and performance validation against the reference R implementation
lives in [`../benchmark/`](../benchmark).

`example_output/lamap_surface.tif` is georeferenced (EPSG:32636, 30 m cells) and
opens directly in QGIS.

## Input format

Two files, and this is the whole contract:

**Multi-band raster** — one band per environmental variable, integer-valued,
all bands on the same grid. Band *order* is what pairs bands to knownsite
columns; names are for humans.

**Knownsite table** — a `pandas.DataFrame` (or CSV) with columns
`[id, px, py, <one column per band, in band order>]`, **one row per site
pixel**:

| id | px | py | dem | aspect | slope | curvature | water |
|----|----|----|-----|--------|-------|-----------|-------|
| 1  | 34 | 12 | 218 | 271    | 3     | 2         | 4     |
| 1  | 35 | 12 | 219 | 268    | 3     | 1         | 5     |
| 2  | 61 | 44 | 205 | 12     | 5     | -3        | 7     |

A site is a *patch*, not a point — LAMAP builds an empirical CDF per site per
variable, so each site needs enough pixels to characterise its local
environment. `px` is the column index, `py` the row index; pyLAMAP works in
pixel space, not map coordinates.

Feature values must be **integers** when `normalization=None` (the default, and
the setting that matches R). This is not cosmetic: integer support is what
enables the O(1) lookup-table indexing, and it matches R's `densdf`.

## Real data

The synthetic generator is deliberately not archaeology. For actual site data,
the Cyprus settlement dataset used in the paper is openly available:

> Crawford, K. A. and Vella, M.-A. *Cyprus Dataset: Settlements from 11000 BCE
> to 1878 CE.* Journal of Open Archaeology Data.
> [doi:10.5334/joad.96](https://doi.org/10.5334/joad.96)

1,559 georeferenced settlements spanning the Late Epipalaeolithic (11000 BCE)
to the end of the Ottoman period (1878 CE), in CSV, shapefile, and text formats.

It ships point locations only — you supply the environmental rasters. Our
pipeline derives `[dem, aspect, slope, curvature, water]` from a NASADEM tile
(elevation, plus aspect/slope/curvature as terrain derivatives, plus distance
to water), rasterises the settlement points into per-period site masks, and
loads the pair with `pylamap.dataset.LAMAPDataLoader`. Use a projected CRS in
metres — LAMAP ranks sites by Euclidean distance, so degrees will distort the
neighbourhood selection.

## Files

| File | Purpose |
|------|---------|
| `quickstart.py` | End-to-end: generate → run → score |
| `synthetic_data.py` | The generator, importable (`write_example_dataset`) or standalone |
