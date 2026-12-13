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