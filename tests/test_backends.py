"""
Backend correctness tests for pylamap.

Tests:
  1. Numba backend — valid output on synthetic site data
  2. JAX backend   — LUT lookup matches numpy reference (interpolate=False)
  3. JAX backend   — Hyman spline matches scipy PCHIP (interpolate=True)
  4. JAX backend   — out-of-support cells return 0.0
  5. JAX backend   — no NaN in spline coefficients for flat-segment CDFs
  6. Numba ≡ JAX   — both backends agree on same synthetic input
  7. numpy ≡ Numba — ECDF construction used by the JAX path matches the
                     Numba reference across site/variable/pixel scales

JAX is required. The Numba tests (1, 6 and 7) skip automatically when the
optional reference backend is absent:

    pip install -e '.[test]'
    pytest -v
"""

import numpy as np
import pytest
import jax
import jax.numpy as jnp

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_df(n_sites=5, n_vars=3, n_pixels_per_site=30, seed=42):
    """Build a minimal knownsite DataFrame with integer feature values."""
    rng = np.random.default_rng(seed)
    rows = []
    for site_id in range(1, n_sites + 1):
        px = rng.integers(10, 100)
        py = rng.integers(10, 100)
        for _ in range(n_pixels_per_site):
            feats = rng.integers(0, 200, size=n_vars)
            rows.append([float(site_id), float(px), float(py)] + list(feats.astype(float)))
    import pandas as pd
    cols = ["id", "px", "py"] + [f"feat{i}" for i in range(n_vars)]
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------------------
# Numba backend tests
# ---------------------------------------------------------------------------

class TestNumbaBackend:
    """Smoke tests: Numba path produces valid output on synthetic data."""

    def setup_method(self):
        pytest.importorskip("numba", reason="optional reference backend not installed")
        from pylamap.utils import prepare_data, known_site_pcdfs_numba, known_site_coords
        self.prepare_data = prepare_data
        self.known_site_pcdfs_numba = known_site_pcdfs_numba
        self.known_site_coords = known_site_coords

    def test_known_site_pcdfs_returns_three_lists(self):
        df = _make_synthetic_df()
        prepared = self.prepare_data(df)
        result = self.known_site_pcdfs_numba(prepared, interpolate=False)
        assert len(result) == 3, "expected (site_pcdfs, site_integrals, site_spline_coeffs)"

    def test_site_pcdfs_length_matches_sites(self):
        n_sites = 4
        df = _make_synthetic_df(n_sites=n_sites)
        prepared = self.prepare_data(df)
        site_pcdfs, _, _ = self.known_site_pcdfs_numba(prepared, interpolate=False)
        assert len(site_pcdfs) == n_sites

    def test_spline_coeffs_populated_when_interpolate_true(self):
        df = _make_synthetic_df(n_sites=3, n_vars=2)
        prepared = self.prepare_data(df)
        _, _, site_spline_coeffs = self.known_site_pcdfs_numba(prepared, interpolate=True)
        assert len(site_spline_coeffs) == 3
        # Each site has one (n-1, 4) coefficient array per variable
        for site_coeffs in site_spline_coeffs:
            assert len(site_coeffs) > 0

    def test_lamap_output_in_unit_interval(self):
        from pylamap.parlamap import par_lamap_numba
        import tempfile, os
        df = _make_synthetic_df(n_sites=5, n_vars=2)
        # Build a tiny synthetic raster in memory and pass via a temp TIF
        import rasterio
        from rasterio.transform import from_bounds
        rng = np.random.default_rng(0)
        data = rng.integers(0, 200, (2, 20, 20)).astype(np.float32)
        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as f:
            tmp_path = f.name
        transform = from_bounds(0, 0, 20, 20, 20, 20)
        with rasterio.open(tmp_path, "w", driver="GTiff",
                           height=20, width=20, count=2,
                           dtype=rasterio.float32,
                           crs="EPSG:4326", transform=transform) as dst:
            dst.write(data)
        try:
            surface, _ = par_lamap_numba(
                df=df, raster_path=tmp_path, output_path="/dev/null",
                maxsites=5, weightfun=None, weightparams=np.array([0.5]),
                interpolate=False, nosupport=0.0,
                steps_method="std", normalization=None,
                save_surface=False,
            )
            assert surface.shape == (20, 20)
            assert np.all(surface >= 0.0)
            assert np.all(surface <= 1.0)
        finally:
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# JAX backend tests
# ---------------------------------------------------------------------------

class TestJaxBackend:
    """Correctness tests for the JAX path."""

    def setup_method(self):
        import jax.numpy as jnp
        from pylamap.lamap_jax import (
            make_integer_test_data, build_integer_luts,
            query_luts_for_sites, query_luts_interval_mass_spline,
        )
        self.jnp = jnp
        self.make_integer_test_data = make_integer_test_data
        self.build_integer_luts = build_integer_luts
        self.query_luts_for_sites = query_luts_for_sites
        self.query_luts_interval_mass_spline = query_luts_interval_mass_spline

        rng = np.random.default_rng(42)
        self.n_sites, self.n_vars = 3, 2
        self.site_pcdfs = make_integer_test_data(self.n_sites, self.n_vars, rng)
        self.luts = build_integer_luts(self.site_pcdfs)

    def test_lut_lookup_matches_numpy_reference(self):
        """interpolate=False: O(1) LUT lookup must match numpy exact-match CDF."""
        jnp = self.jnp
        site = 0
        query_int = np.array([
            int(self.site_pcdfs[site][v][len(self.site_pcdfs[site][v]) // 2, 0])
            for v in range(self.n_vars)
        ], dtype=np.int32)

        def numpy_ecdf(obs_int, vals, cdfs):
            mask = vals == obs_int
            return cdfs[mask][0] if np.any(mask) else 0.0

        ref = np.array([
            numpy_ecdf(query_int[v],
                       self.site_pcdfs[site][v][:, 0],
                       self.site_pcdfs[site][v][:, 2])
            for v in range(self.n_vars)
        ])
        got = np.array(self.query_luts_for_sites(
            jnp.array(query_int),
            self.luts.mins[site:site+1],
            self.luts.luts[site:site+1],
            self.luts.lens[site:site+1],
        )[0])
        assert np.allclose(ref, got), f"LUT mismatch: ref={ref}, got={got}"

    def test_hyman_spline_matches_scipy_pchip(self):
        """interpolate=True: Hyman spline must agree with scipy PCHIP within 1e-4."""
        scipy_interp = pytest.importorskip(
            "scipy.interpolate", reason="scipy not installed"
        )
        PchipInterpolator = scipy_interp.PchipInterpolator
        jnp = self.jnp
        site = 0
        steps_cont = jnp.array([5.7, 3.2], dtype=jnp.float32)
        query_cont = jnp.array([
            float(self.site_pcdfs[site][v][len(self.site_pcdfs[site][v]) // 2, 0])
            for v in range(self.n_vars)
        ], dtype=jnp.float32)

        ref = []
        for v in range(self.n_vars):
            vals = self.site_pcdfs[site][v][:, 0].astype(np.float64)
            cdfs = self.site_pcdfs[site][v][:, 2].astype(np.float64)
            pchip = PchipInterpolator(vals, cdfs)
            min_v, max_v = float(vals[0]), float(vals[-1])
            x_hi = float(query_cont[v]) + float(steps_cont[v])
            x_lo = float(query_cont[v]) - float(steps_cont[v])
            cdf_hi = float(np.clip(pchip(np.clip(x_hi, min_v, max_v)), 0, 1))
            cdf_lo = float(np.clip(pchip(np.clip(x_lo, min_v, max_v)), 0, 1))
            if x_hi > max_v: cdf_hi = 1.0
            if x_lo < min_v: cdf_lo = 0.0
            ref.append(max(0.0, cdf_hi - cdf_lo))
        ref = np.array(ref)

        got = np.array(self.query_luts_interval_mass_spline(
            query_cont, steps_cont,
            self.luts.mins[site:site+1],
            self.luts.coeffs[site:site+1],
            self.luts.lens[site:site+1],
        )[0])
        assert np.allclose(ref, got, atol=1e-4), \
            f"Hyman/PCHIP mismatch: scipy={ref}, jax={got}"

    def test_no_nan_in_spline_coefficients(self):
        """Flat CDF segments must not produce NaN spline coefficients."""
        import jax.numpy as jnp
        nan_count = int(jnp.isnan(self.luts.coeffs).sum())
        assert nan_count == 0, f"Found {nan_count} NaN values in spline coefficients"

    def test_end_to_end_surface_without_numba(self):
        """
        par_lamap_jax must run start to finish with no Numba present — this is
        the default install, and it exercises known_site_pcdfs_numpy as the
        production ECDF path.
        """
        import rasterio, tempfile, os
        from rasterio.transform import from_bounds
        from pylamap.lamap_jax import par_lamap_jax

        rng = np.random.default_rng(3)
        df = _make_synthetic_df(n_sites=4, n_vars=2, n_pixels_per_site=40, seed=3)
        data = rng.integers(50, 150, (2, 12, 12)).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as f:
            raster_path = f.name
        transform = from_bounds(0, 0, 12, 12, 12, 12)
        with rasterio.open(raster_path, "w", driver="GTiff",
                           height=12, width=12, count=2,
                           dtype=rasterio.float32,
                           crs="EPSG:4326", transform=transform) as dst:
            dst.write(data)
        try:
            surface, _ = par_lamap_jax(
                df=df, raster_path=raster_path, output_path="/dev/null",
                maxsites=4, weightfun=None, weightparams=np.array([0.5]),
                interpolate=False, nosupport=0.0,
                steps_method="std", normalization=None,
                save_surface=False,
            )
            assert surface.shape == (12, 12)
            assert np.all(np.isfinite(surface)), "surface contains NaN/inf"
            assert np.all(surface >= 0.0) and np.all(surface <= 1.0)
        finally:
            os.unlink(raster_path)

    def test_out_of_support_returns_zero(self):
        """Queries below/above the CDF support must return 0."""
        jnp = self.jnp
        site = 0
        oob_query = np.array([
            int(self.site_pcdfs[site][0][0, 0]) - 5,
            int(self.site_pcdfs[site][1][-1, 0]) + 5,
        ], dtype=np.int32)
        got = np.array(self.query_luts_for_sites(
            jnp.array(oob_query),
            self.luts.mins[site:site+1],
            self.luts.luts[site:site+1],
            self.luts.lens[site:site+1],
        )[0])
        assert np.allclose(got, 0.0), \
            f"Out-of-support queries should give 0.0, got {got}"


# ---------------------------------------------------------------------------
# Numba ≡ JAX equivalence
# ---------------------------------------------------------------------------

class TestNumbaJaxEquivalence:
    """Both backends must agree on the same synthetic knownsite data."""

    def test_surface_values_agree(self):
        pytest.importorskip("numba", reason="optional reference backend not installed")
        import rasterio, tempfile, os
        from rasterio.transform import from_bounds
        from pylamap.parlamap import par_lamap_numba
        from pylamap.lamap_jax import par_lamap_jax

        rng = np.random.default_rng(7)
        df = _make_synthetic_df(n_sites=4, n_vars=2, n_pixels_per_site=40, seed=7)
        data = rng.integers(50, 150, (2, 10, 10)).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as f:
            raster_path = f.name
        transform = from_bounds(0, 0, 10, 10, 10, 10)
        with rasterio.open(raster_path, "w", driver="GTiff",
                           height=10, width=10, count=2,
                           dtype=rasterio.float32,
                           crs="EPSG:4326", transform=transform) as dst:
            dst.write(data)
        try:
            common_kwargs = dict(
                df=df, raster_path=raster_path, output_path="/dev/null",
                maxsites=4, weightfun=None, weightparams=np.array([0.5]),
                interpolate=False, nosupport=0.0,
                steps_method="std", normalization=None,
                save_surface=False,
            )
            numba_surface, _ = par_lamap_numba(**common_kwargs)
            jax_surface, _   = par_lamap_jax(**common_kwargs)

            assert numba_surface.shape == jax_surface.shape
            assert np.allclose(numba_surface, jax_surface, atol=1e-5), \
                (f"Numba and JAX surfaces differ: "
                 f"max_abs_diff={np.max(np.abs(numba_surface - jax_surface)):.2e}")
        finally:
            os.unlink(raster_path)


# ---------------------------------------------------------------------------
# numpy ≡ Numba ECDF construction
# ---------------------------------------------------------------------------

class TestNumpyNumbaEcdfEquivalence:
    """
    The JAX backend builds its known-site ECDFs with known_site_pcdfs_numpy.
    That is the sole producer of `site_pcdfs` on the JAX path, so it must match
    the Numba reference exactly — otherwise the two backends would silently
    diverge before the surface computation even starts.
    """

    @pytest.mark.parametrize("n_sites,n_vars,n_pixels", [
        (5, 3, 30),      # test scale
        (15, 8, 200),    # paper scale
        (60, 8, 300),    # large survey
    ])
    def test_matches_numba_reference(self, n_sites, n_vars, n_pixels):
        pytest.importorskip("numba", reason="optional reference backend not installed")
        from pylamap.utils import prepare_data, known_site_pcdfs_numba
        from pylamap.utils_common import known_site_pcdfs_numpy

        df = _make_synthetic_df(n_sites=n_sites, n_vars=n_vars,
                                n_pixels_per_site=n_pixels, seed=n_sites)
        prepared = prepare_data(df)

        got = known_site_pcdfs_numpy(prepared)
        ref, _, _ = known_site_pcdfs_numba(prepared, interpolate=False)

        assert len(got) == len(ref) == n_sites
        max_diff = 0.0
        for s in range(len(ref)):
            assert len(got[s]) == len(ref[s]) == n_vars
            for v in range(len(ref[s])):
                a = np.asarray(got[s][v])
                b = np.asarray(ref[s][v])
                assert a.shape == b.shape, \
                    f"site {s} var {v}: shape {a.shape} != {b.shape}"
                max_diff = max(max_diff, float(np.abs(a - b).max()))
        assert max_diff < 1e-12, f"numpy/numba ECDF mismatch: max_abs_diff={max_diff:.2e}"

    def test_constant_feature_column(self):
        """A site whose feature never varies collapses to a single-value support."""
        pytest.importorskip("numba", reason="optional reference backend not installed")
        import pandas as pd
        from pylamap.utils import prepare_data, known_site_pcdfs_numba
        from pylamap.utils_common import known_site_pcdfs_numpy

        # Two sites, second variable constant within each site.
        rows = []
        for site_id in (1.0, 2.0):
            for k in range(20):
                rows.append([site_id, 10.0, 20.0, float(50 + k), 7.0])
        df = pd.DataFrame(rows, columns=["id", "px", "py", "varying", "constant"])
        prepared = prepare_data(df)

        got = known_site_pcdfs_numpy(prepared)
        ref, _, _ = known_site_pcdfs_numba(prepared, interpolate=False)

        for s in range(len(ref)):
            for v in range(len(ref[s])):
                a, b = np.asarray(got[s][v]), np.asarray(ref[s][v])
                assert a.shape == b.shape
                assert np.allclose(a, b, atol=1e-12)
        # The constant column must yield a degenerate one-row PCDF with cdf==1.
        constant_pcdf = np.asarray(got[0][1])
        assert constant_pcdf.shape == (1, 3)
        assert constant_pcdf[0, 0] == 7.0
        assert np.isclose(constant_pcdf[0, 2], 1.0)
