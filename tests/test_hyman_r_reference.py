"""Hyman spline coefficients against R's splinefun(method="hyman").

Reference values were produced by R 4.x with

    f <- splinefun(seq_along(y) - 1, y, method = "hyman")
    f(seq(0, length(y) - 1, length.out = 9))

Short supports matter: the FMM end conditions act through the whole
tridiagonal system, and on 8-13 knots a not-a-knot start deviates from R by up
to 6e-3. `nanmass` ends below 1, as the CDF of a variable with non-finite site
samples does (R keeps those samples in the denominator).
"""
import numpy as np
import pytest

R_HYMAN = {
    "short13": (
        [0.01061008, 0.03448276, 0.13262599, 0.25729443, 0.3872679, 0.4933687,
         0.65782493, 0.81962865, 0.89920424, 0.9469496, 0.98143236, 0.99734748, 1.0],
        [0.010610079999999999, 0.077808526922132942, 0.25729443000000002,
         0.43799055677655169, 0.65782492999999997, 0.8678362356971786,
         0.94694959999999995, 0.99156585981095424, 1.0]),
    "flat8": (
        [0.1, 0.1, 0.1, 0.4, 0.4, 0.9, 0.9, 1.0],
        [0.10000000000000001, 0.10000000000000001, 0.10000000000000001,
         0.30507812500000009, 0.40000000000000002, 0.55820312500000002,
         0.90000000000000002, 0.90019531250000007, 1.0]),
    "knots4": (
        [0.2, 0.5, 0.6, 1.0],
        [0.20000000000000001, 0.36767578125, 0.46328124999999992, 0.51318359375,
         0.54374999999999996, 0.58134765624999996, 0.65234375,
         0.78310546875000009, 1.0000000000000002]),
    "knots3": (
        [0.3, 0.7, 1.0],
        [0.29999999999999999, 0.40937499999999999, 0.51249999999999996,
         0.609375, 0.69999999999999996, 0.78437499999999993,
         0.86249999999999993, 0.93437499999999996, 1.0]),
    "nanmass": (
        [0.05, 0.3, 0.3, 0.6, 0.8, 0.97],
        [0.050000000000000003, 0.27263881138392854, 0.29999999999999999,
         0.29999999999999999, 0.41257440476190471, 0.63515624999999998,
         0.76127232142857149, 0.8587346540178572, 0.96999999999999997]),
}


def _eval(coeffs, n, x):
    idx = min(int(np.floor(x)), n - 2)
    t = x - idx
    a, b, c, d = coeffs[idx]
    return a + t * (b + t * (c + t * d))


def _check(coeff_fn, atol):
    for name, (cdf, expected) in R_HYMAN.items():
        cdf = np.asarray(cdf, dtype=np.float64)
        n = len(cdf)
        coeffs = np.asarray(coeff_fn(cdf), dtype=np.float64)
        xs = np.linspace(0, n - 1, 9)
        got = np.array([_eval(coeffs, n, x) for x in xs])
        np.testing.assert_allclose(got, expected, rtol=0, atol=atol,
                                   err_msg=f"{name}: differs from R")


def test_numba_hyman_matches_r():
    pytest.importorskip("numba")
    from pylamap.utils import hyman_monotone_coeffs_numba
    _check(hyman_monotone_coeffs_numba, atol=1e-12)


def test_jax_hyman_matches_r():
    pytest.importorskip("jax")
    from pylamap.lamap_jax import _hyman_coefficients_np
    # coefficients are stored as float32 for the device
    _check(_hyman_coefficients_np, atol=1e-6)


# Window [obs - step, obs + step] ending exactly on the support maximum (20):
# R evaluates the spline there at CDF(max). Values from R's jdensity(partial =
# TRUE, interpolate = TRUE) on site samples {0, 5, 9, 12, 20}. A second, wider
# site pads the JAX LUT, so the last interval of the first site is followed by
# zero coefficients.
SITE_NARROW = [0.0, 5.0, 9.0, 12.0, 20.0]
SITE_WIDE = [0.0, 10.0, 25.0, 49.0]
R_MASS_AT_MAX = [(15.0, 5.0, 0.39999999999999991), (17.5, 2.5, 0.19999999999999996)]


def _two_site_pcdfs():
    from pylamap.utils_common import known_site_pcdfs_numpy
    rows = [[1, 0, 0, v] for v in SITE_NARROW] + [[2, 0, 0, v] for v in SITE_WIDE]
    return known_site_pcdfs_numpy(np.asarray(rows, dtype=np.float64))


def test_numba_window_ending_at_support_max_matches_r():
    pytest.importorskip("numba")
    from pylamap.utils import known_site_pcdfs_numba
    from pylamap.jecdf import jdensity
    rows = [[1, 0, 0, v] for v in SITE_NARROW] + [[2, 0, 0, v] for v in SITE_WIDE]
    pcdfs, _, coeffs = known_site_pcdfs_numba(np.asarray(rows, dtype=np.float64), True)
    for obs, step, expected in R_MASS_AT_MAX:
        jd = jdensity(np.array([obs]), np.array([step]), pcdfs[0], coeffs[0],
                      np.zeros(1, np.int64), 0.0, True, True)
        assert jd[0, 1] - jd[0, 0] == pytest.approx(expected, abs=1e-12)


def test_jax_window_ending_at_support_max_matches_r():
    jnp = pytest.importorskip("jax.numpy")
    from pylamap.lamap_jax import build_integer_luts, query_luts_interval_mass_spline
    luts = build_integer_luts(_two_site_pcdfs())
    assert luts.coeffs.shape[2] > len(np.arange(0, 21)) - 1   # narrow site is padded
    for obs, step, expected in R_MASS_AT_MAX:
        got = query_luts_interval_mass_spline(
            jnp.array([obs], jnp.float32), jnp.array([step], jnp.float32),
            luts.mins[:1], luts.coeffs[:1], luts.lens[:1])[0, 0]
        assert float(got) == pytest.approx(expected, abs=1e-6)
