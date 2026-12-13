"""
Tests for the posterior helper utilities in specfit/posterior_helper.py:
the flux model, name cleaning, and the LaTeX table writers.
"""
import io

import numpy as np
import pytest

from specfit.posterior_helper import (
    chain_covariance,
    clean_up_names,
    flux,
    get_random_sample,
    get_stats,
    log_flux,
    matrix_2_latex,
    row_2_table,
    Tflux,
    vector_2_latex,
)

NU0 = 1.4e9


# --------------------------------------------------------------- flux model

def test_log_flux_matches_polynomial():
    """log_flux evaluates sum_i a[i] * logw**i."""
    a = np.array([1.0, 2.0, -0.5])
    logw = np.array([0.0, 1.0, -1.0])
    expected = np.array([1.0, 1.0 + 2.0 - 0.5, 1.0 - 2.0 - 0.5])
    got = log_flux(np.exp(logw), logw, a)
    assert np.allclose(got, expected)


def test_flux_roundtrips_log_flux():
    """flux(nu) = exp(log_flux) for ordinary frequencies."""
    a = np.array([2.0, -0.3, 0.1])
    nu = np.array([NU0 * np.e ** 0.5, NU0, NU0 * 2.0])
    expected = np.exp(log_flux(nu / NU0, np.log(nu / NU0), a))
    assert np.allclose(flux(nu, a, NU0), expected)


def test_flux_clamps_extreme_log():
    """A very negative log-flux is clamped at -500 instead of underflowing."""
    a = np.array([-600.0, 0.0])
    nu = np.array([NU0])
    # logw = 0 so logS = a[0] = -600 -> clamped to -500
    assert flux(nu, a, NU0) == pytest.approx(np.exp(-500.0))


def test_Tflux_matches_flux():
    """The tensor flux gives the same values as the numpy flux."""
    import pytensor as pt
    import pytensor.tensor as tt

    a_sym = tt.vector("a")
    nu_sym = tt.vector("nu")
    a_np = np.array([1.0, 0.5, -0.2])
    nu_np = np.array([NU0, NU0 * 2.0, NU0 * 0.5])

    # The symbolic a has no static length, so order is passed explicitly.
    f_t = Tflux(nu_sym, a_sym, NU0, order=len(a_np))
    fn = pt.function([nu_sym, a_sym], f_t)
    f_np = flux(nu_np, a_np, NU0)
    assert np.allclose(np.asarray(fn(nu_np, a_np)), f_np)


# ------------------------------------------------------------ name cleaning

def test_clean_up_names_subscript_to_latex():
    """a[i] becomes $a_{i}$."""
    assert clean_up_names(["a[0]", "a[1]"]) == ["$a_{0}$", "$a_{1}$"]


def test_clean_up_names_passes_through_plain():
    """Names without subscripts are just wrapped in math mode."""
    assert clean_up_names(["w"]) == ["$w$"]


# ------------------------------------------------------------- row_2_table

def test_row_2_table_formats_numbers_and_strings(tmp_path):
    """Numbers are 4-sig-fig; strings pass through; cells are & separated."""
    out = io.StringIO()
    row_2_table(out, ["name", 1.23456, 0.5])
    line = out.getvalue()
    assert line.endswith("\\\\\n")
    assert "name" in line
    assert "1.235" in line  # 1.23456 -> 4 sig figs
    assert "&" in line


def test_row_2_table_single_column_no_ampersand(tmp_path):
    out = io.StringIO()
    row_2_table(out, [2.5])
    assert "&" not in out.getvalue()


# --------------------------------------------------------- matrix_2_latex

def test_matrix_2_latex_structure(tmp_path):
    """The matrix is written as a tabular with one column per variable."""
    out = io.StringIO()
    a = np.array([[1.0, 2.0], [3.0, 4.0]])  # shape (2 vars, 2 rows)
    matrix_2_latex(out, a, ["a[0]", "a[1]"])
    text = out.getvalue()
    assert text.startswith("\\begin{tabular}{rr}")
    assert text.rstrip().endswith("\\end{tabular}")
    assert "$a_{0}$" in text and "$a_{1}$" in text
    assert "1" in text and "4" in text


# --------------------------------------------------------- vector_2_latex

def test_vector_2_latex_structure(tmp_path):
    """The vector table has a mu/sigma header and one row per variable."""
    out = io.StringIO()
    a = np.array([[1.0, 0.1], [2.0, 0.2]])
    vector_2_latex(out, a, ["a[0]", "a[1]"])
    text = out.getvalue()
    assert "\\begin{tabular}{rrr}" in text
    assert "$\\mu_x$" in text and "$\\sigma_x$" in text
    # header row + one row per variable
    assert text.count("\\\\") == 3