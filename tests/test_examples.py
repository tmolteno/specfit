"""
Tests for the example/paper scripts whose correctness the review flagged:

  - examples/catalogue.py: polynomial coefficient ordering and error bars.
  - papers/piecewise_spectra/generate_fits.py: weighted polynomial fit.
"""
import importlib.util
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(path, name):
    sys.path.insert(0, ROOT)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def catalogue():
    return _load(os.path.join(ROOT, "examples", "catalogue.py"), "cat_mod")


@pytest.fixture(scope="module")
def gen_fits():
    return _load(os.path.join(ROOT, "papers", "piecewise_spectra",
                                "generate_fits.py"), "genfits_mod")


# ------------------------------------------------------- catalogue: poly_fit

def test_poly_fit_coefficients_match_polyval(catalogue):
    """poly_fit coefficients must be usable directly by np.polyval.

    np.vander returns descending-power columns, the same order np.polyval
    expects, so reversing the coefficient vector (as the plotting code did)
    evaluates the wrong polynomial.
    """
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 1.0, 20)
    true_coef = np.array([1.0, -0.5, 0.25])  # descending powers
    y = true_coef[0] + true_coef[1] * x + true_coef[2] * x ** 2
    sigma = np.full(20, 0.01)

    chi2, coef, k = catalogue.poly_fit(x, y, sigma, order=2)
    assert k == 3

    xq = np.linspace(0.1, 0.9, 50)
    expected = true_coef[0] + true_coef[1] * xq + true_coef[2] * xq ** 2
    got = np.polyval(coef, xq)
    assert np.allclose(got, expected, atol=1e-6)


def test_poly_fit_is_weighted(catalogue):
    """A point with a huge sigma must not influence the fit."""
    rng = np.random.default_rng(1)
    x = np.linspace(0.0, 1.0, 15)
    y = 2.0 * x + 1.0 + rng.normal(0, 0.01, 15)
    sigma = np.full(15, 0.01)
    sigma[7] = 1e6  # one wild point with an enormous uncertainty

    chi2_lo, coef_lo, _ = catalogue.poly_fit(x, y, sigma, order=1)
    keep = np.arange(15) != 7
    chi2_hi, coef_hi, _ = catalogue.poly_fit(x[keep], y[keep],
                                             sigma[keep], order=1)
    assert np.allclose(coef_lo, coef_hi, atol=1e-3)


# --------------------------------------------------- catalogue: plot errors

def test_fit_source_stores_linear_sigma(catalogue, tmp_path):
    """fit_source must keep the linear-space errors for plotting."""
    import pandas as pd

    data_file = os.path.join(ROOT, "examples", "2016Flux-B.dat")
    data = pd.read_csv(data_file, skiprows=6, sep=r"\s+", skipfooter=1,
                       skipinitialspace=True, quotechar="'",
                       keep_default_na=True, engine="python")
    results, best = catalogue.fit_source("J0133", data)
    r = results[best[0]]
    assert "sigma_lin" in r
    # linear errors are the relative error times the flux; the log-space
    # sigma is much smaller than the linear one for Jy-scale fluxes
    assert np.all(r["sigma_lin"] > 0)
    assert np.all(r["sigma_lin"] != r["sigma"])


# ------------------------------------------------- generate_fits: weighting

def test_evaluate_poly_is_weighted(gen_fits, catalogue):
    """evaluate_poly must use the same weighted calculation as the catalogue.

    With sigma supplied, its coefficients must match catalogue.poly_fit;
    an unweighted fit would not.
    """
    rng = np.random.default_rng(2)
    x = np.linspace(0.0, 1.0, 20)
    y = 0.5 * x ** 2 - x + 3.0 + rng.normal(0, 0.05, 20)
    sigma = np.full(20, 0.05)
    sigma[3] = 5.0  # downweight one point so weighting is detectable

    _, coef_ref, _ = catalogue.poly_fit(x, y, sigma, order=2)
    f = gen_fits.evaluate_poly(x, y, 2, sigma)
    # the weighted fit reproduces the catalogue coefficients
    xq = np.linspace(0.05, 0.95, 30)
    got = f(xq)
    expected = np.vander(xq, 3) @ coef_ref
    assert np.allclose(got, expected, atol=1e-8)

# ------------------------------------------------ catalogue: cleanup and bic

def test_cleanup_drops_nan(catalogue):
    """cleanup removes NaN entries from flux, sigma and frequency together."""
    S = np.array([1.0, np.nan, 3.0, 4.0])
    sigma = np.array([0.1, 0.1, np.nan, 0.4])
    freq = np.array([1.0, 2.0, np.nan, 4.0])
    S2, sigma2, freq2 = catalogue.cleanup(S, sigma, freq)
    assert len(S2) == 2
    assert np.all(np.isfinite(S2))
    assert np.all(np.isfinite(sigma2))
    assert np.all(np.isfinite(freq2))
    # the surviving rows keep their original pairing
    assert np.allclose(S2, [1.0, 4.0])
    assert np.allclose(freq2, [1.0, 4.0])


def test_bic_formula(catalogue):
    """bic = chi2 + k*log(n)."""
    n = 10
    assert catalogue.bic(100.0, 5, n) == pytest.approx(100.0 + 5 * np.log(n))
    assert catalogue.bic(0.0, 0, n) == pytest.approx(0.0)


def test_piecewise_fit_param_count_matches_class(catalogue):
    """piecewise_fit n_params equals the spline class n_param."""
    rng = np.random.default_rng(4)
    x = np.linspace(0.0, 1.0, 20)
    y = np.sin(3 * x)
    sigma = np.full(20, 0.05)
    for kind, K in (("pw", 1), ("pw", 3), ("nc", 1), ("nc", 2)):
        chi2, coef, knots, n_params = catalogue.piecewise_fit(x, y, sigma,
                                                             kind, K)
        spline = catalogue.sf.NaturalCubicSpline([x.min(), x.max()],
                                                n_interior_knots=K,
                                                degree=1 if kind == "pw" else 3)
        assert n_params == spline.n_param
        assert len(coef) == spline.n_coeff
