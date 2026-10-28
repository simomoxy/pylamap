"""
Feature scaling and the integer grid.

Tests:
  1. Non-integer site samples are rounded before the ECDF is built, so every
     site's CDF ends at 1 and the surface equals that of pre-rounded samples.
  2. feature_scales applied to the raster cells gives the surface of a raster
     scaled on disk, in both backends, and is written to the output's tags.
  3. Site samples scaled without the raster raise a warning.
  4. A reused context honours a steps_scalar other than the one it was built
     with.
  5. The CLI parses --feature_scales.
"""

import json
import os
import tempfile
import warnings

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_bounds

SIZE = 20
CENTRES = [(4, 4), (4, 15), (15, 4), (15, 15)]
COMMON = dict(maxsites=4, weightfun=None, interpolate=False, nosupport=0.0,
              steps_method="std", normalization=None)


def _write(path, data, names=("a", "b")):
    with rasterio.open(path, "w", driver="GTiff", height=SIZE, width=SIZE, count=len(data),
                       dtype=rasterio.float32, crs="EPSG:32636",
                       transform=from_bounds(0, 0, SIZE, SIZE, SIZE, SIZE)) as dst:
        dst.write(data.astype(np.float32))
        dst.descriptions = names


def _sites(data):
    """Site table read off the raster: a 3 x 3 catchment around each centre."""
    rows = []
    for sid, (cy, cx) in enumerate(CENTRES, start=1):
        for py in range(cy - 1, cy + 2):
            for px in range(cx - 1, cx + 2):
                rows.append([sid, px, py, *data[:, py, px]])
    return pd.DataFrame(rows, columns=["id", "px", "py", "a", "b"]).astype(float)


@pytest.fixture
def rasters():
    """Band b in native units (sd well below 1) and the same raster with b x 100."""
    rng = np.random.default_rng(3)
    native = np.stack([rng.integers(0, 200, (SIZE, SIZE)).astype(float),
                       np.round(rng.normal(0, 0.3, (SIZE, SIZE)), 2)])
    scaled = native.copy()
    scaled[1] = np.round(native[1] * 100)
    with tempfile.TemporaryDirectory() as d:
        paths = {"native": os.path.join(d, "native.tif"),
                 "scaled": os.path.join(d, "scaled.tif"),
                 "out": os.path.join(d, "out.tif")}
        _write(paths["native"], native)
        _write(paths["scaled"], scaled)
        yield native, scaled, paths


def test_non_integer_samples_are_rounded(rasters):
    from pylamap.lamap_jax import build_lamap_context, par_lamap_jax

    _, scaled, paths = rasters
    df = _sites(scaled)
    jittered = df.assign(a=df["a"] + 0.3, b=df["b"] - 0.2)

    ctx = build_lamap_context(jittered, paths["scaled"], steps_methods=("std",))
    lens = np.asarray(ctx.luts.lens)
    last = np.take_along_axis(np.asarray(ctx.luts.luts), (lens - 1)[..., None], 2)[..., 0]
    assert np.allclose(last, 1.0)

    expected, _ = par_lamap_jax(df=df, raster_path=paths["scaled"], output_path=paths["out"],
                                save_surface=False, **COMMON)
    got, _ = par_lamap_jax(df=jittered, raster_path=paths["scaled"],
                           output_path=paths["out"], save_surface=False, **COMMON)
    assert np.array_equal(expected, got)


@pytest.mark.parametrize("backend", ["jax", "numba"])
def test_feature_scales_match_a_raster_scaled_on_disk(rasters, backend):
    if backend == "numba":
        pytest.importorskip("numba", reason="optional reference backend not installed")
        from pylamap.parlamap import par_lamap_numba as run
    else:
        from pylamap.lamap_jax import par_lamap_jax as run

    _, scaled, paths = rasters
    df = _sites(scaled)
    expected, _ = run(df=df, raster_path=paths["scaled"], output_path=paths["out"],
                      save_surface=False, **COMMON)
    got, _ = run(df=df, raster_path=paths["native"], output_path=paths["out"],
                 save_surface=True, feature_scales={"b": 100.0}, **COMMON)
    assert np.allclose(expected, got, atol=1e-6)
    with rasterio.open(paths["out"]) as src:
        assert json.loads(src.tags()["pylamap_feature_scales"]) == {"b": 100.0}


def test_sites_scaled_without_the_raster_warn(rasters):
    from pylamap.lamap_jax import par_lamap_jax

    _, scaled, paths = rasters
    with pytest.warns(UserWarning, match="not on the same grid"):
        par_lamap_jax(df=_sites(scaled), raster_path=paths["native"],
                      output_path=paths["out"], save_surface=False, **COMMON)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Site samples and raster cells")
        par_lamap_jax(df=_sites(scaled), raster_path=paths["scaled"],
                      output_path=paths["out"], save_surface=False, **COMMON)


def test_context_honours_another_steps_scalar(rasters):
    from pylamap.lamap_jax import build_lamap_context, par_lamap_jax

    _, scaled, paths = rasters
    df = _sites(scaled)
    ctx = build_lamap_context(df, paths["scaled"], steps_methods=("std",), steps_scalar=1.0)
    fresh, _ = par_lamap_jax(df=df, raster_path=paths["scaled"], output_path=paths["out"],
                             save_surface=False, steps_scalar=0.5, **COMMON)
    reused, _ = par_lamap_jax(df=df, raster_path=paths["scaled"], output_path=paths["out"],
                              save_surface=False, steps_scalar=0.5, context=ctx, **COMMON)
    assert np.array_equal(fresh, reused)


def test_cli_parses_feature_scales():
    import argparse
    from pylamap.run_parlamap import parse_feature_scales

    assert parse_feature_scales("auto") == "auto"
    assert parse_feature_scales("none") is None
    assert parse_feature_scales("curvature=100, slope=10") == {"curvature": 100.0, "slope": 10.0}
    with pytest.raises(argparse.ArgumentTypeError):
        parse_feature_scales("curvature")
