"""
Precision of the JAX union at both ends of [0, 1].

Tests:
  1. Where the union of many sites saturates, the float32 probability ties
     cells at exactly 1 that float64 still ranks apart, and
     score="neg_log_complement" restores the float64 order.
  2. The score equals -log(1 - P) of the float64 Numba surface.
  3. A union far below float32's spacing at 1 is not rounded to 0.
  4. A cell outside every site's support is exactly 0, as in Numba and R.
"""

import os
import tempfile
import warnings

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_bounds
from scipy.stats import spearmanr

SIZE = 30


def _case(n_sites, value_range, n_samples=60, seed=0):
    """Raster and site table whose sites all share one broad distribution."""
    rng = np.random.default_rng(seed)
    data = rng.integers(0, value_range, (2, SIZE, SIZE)).astype(np.float32)
    rows = []
    for sid in range(1, n_sites + 1):
        px, py = rng.integers(0, SIZE, 2)
        rows += [[sid, px, py, *rng.integers(0, value_range, 2)] for _ in range(n_samples)]
    df = pd.DataFrame(rows, columns=["id", "px", "py", "a", "b"]).astype(float)
    return data, df


@pytest.fixture
def run():
    numba = pytest.importorskip("numba", reason="optional reference backend not installed")
    from pylamap.lamap_jax import par_lamap_jax
    from pylamap.parlamap import par_lamap_numba

    with tempfile.TemporaryDirectory() as d:
        def _run(data, df, maxsites=None):
            path = os.path.join(d, "r.tif")
            with rasterio.open(path, "w", driver="GTiff", height=SIZE, width=SIZE, count=2,
                               dtype="float32", crs="EPSG:32636",
                               transform=from_bounds(0, 0, SIZE, SIZE, SIZE, SIZE)) as dst:
                dst.write(data)
                dst.descriptions = ("a", "b")
            kw = dict(df=df, raster_path=path, output_path=os.path.join(d, "o.tif"),
                      maxsites=maxsites, weightfun=None, nosupport=0.0, steps_method="std",
                      normalization=None, save_surface=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ref, _ = par_lamap_numba(**kw)
                prob, _ = par_lamap_jax(**kw)
                score, _ = par_lamap_jax(score="neg_log_complement", **kw)
            return np.asarray(ref, np.float64).reshape(SIZE, SIZE), prob, score
        yield _run


def test_score_ranks_saturated_cells_as_float64(run):
    ref, prob, score = run(*_case(n_sites=50, value_range=300))
    distinct = ref < 1.0
    tied = (prob == 1.0) & distinct
    assert tied.sum() > 50, "the case must saturate float32"

    # Among the cells float32 ties at 1, the score keeps float64's order up to
    # float32 rounding of the score itself.
    rho = spearmanr(score[tied], ref[tied])[0]
    assert rho > 0.9999
    assert np.unique(score[tied]).size > 0.9 * tied.sum()


def test_score_is_neg_log_complement_of_float64(run):
    ref, _, score = run(*_case(n_sites=50, value_range=300))
    expected = -np.log1p(-ref)
    ok = np.isfinite(expected) & (expected > 0)
    assert np.allclose(score[ok], expected[ok], rtol=1e-5)


def test_small_unions_are_not_rounded_to_zero(run):
    # One site whose samples are all 0 but one at 1000: a cell at 1000 falls in
    # the window of that one sample on each band, a union of (1e-4)^2 = 1e-8,
    # below float32's spacing of 6e-8 at 1.
    data = np.zeros((2, SIZE, SIZE), np.float32)
    data[:, :, SIZE // 2:] = 1000
    values = np.zeros(10_000)
    values[0] = 1000
    df = pd.DataFrame({"id": 1.0, "px": 0.0, "py": 0.0, "a": values, "b": values})
    ref, prob, _ = run(data, df, maxsites=1)
    tiny = (ref > 0) & (ref < 6e-8)
    assert tiny.sum() == SIZE * SIZE // 2
    # Each band's mass is a difference of float32 CDFs, 1 - 0.9999, which
    # carries a relative error of about 2e-4.
    assert np.allclose(prob[tiny], ref[tiny], rtol=1e-3, atol=0)


def test_unsupported_cells_are_exactly_zero(run):
    # Cells at 5000 lie outside the window of every sample on both bands.
    data = np.zeros((2, SIZE, SIZE), np.float32)
    data[:, :, SIZE // 2:] = 5000
    values = np.arange(100, dtype=float)
    df = pd.concat([pd.DataFrame({"id": float(i), "px": float(i), "py": 0.0,
                                  "a": values, "b": values}) for i in (1, 2, 3)])
    ref, prob, score = run(data, df, maxsites=3)
    assert np.all(ref[:, SIZE // 2:] == 0)
    assert np.all(prob[:, SIZE // 2:] == 0)
    assert np.all(score[:, SIZE // 2:] == 0)
    assert np.all(prob[:, :SIZE // 2] > 0)
