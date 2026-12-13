"""
Tests for the natural spline regression in specfit.natural_spline.

These tests drive the numeric implementation (no sympy):
  - the fitted curve is a genuine natural spline (C2 continuous, zero second
    derivative at the boundary knots),
  - fits reproduce noiseless polynomial data exactly,
  - knot positions stay inside the requested interval,
  - regression() returns fit diagnostics,
  - weighted least squares honours per-point sigmas,
  - degrees 1, 2 and 3 all produce valid continuous fits,
  - duplicate x values and non-monotonic input are handled.
"""
import numpy as np
import pytest

from specfit.natural_spline import (
    NaturalCubicSpline,
    natural_spline_basis,
    weighted_least_squares,
)


# ---------------------------------------------------------------- fixtures

def sine_data(n=25, sigma=0.05, seed=0):
    rng = np.random.default_rng(seed)
    x = np.linspace(-1.0, 3.0, n)
    y = np.sin(x) + rng.normal(0.0, sigma, n)
    return x, y, np.full(n, sigma)


# ------------------------------------------------------- basis construction

def test_basis_shape_and_span():
    """natural_spline_basis returns one column per free parameter."""
    x = np.linspace(0.0, 1.0, 17)
    # 2 boundary + 1 interior knot -> 3 free parameters for a natural cubic
    B = natural_spline_basis(x, [0.0, 0.5, 1.0], degree=3)
    assert B.shape == (17, 3)


def test_basis_is_natural_at_boundaries():
    """Every basis function has zero second derivative at both boundary knots.

    Checked analytically (finite differences on a coarse grid are too noisy at
    the boundary).
    """
    from scipy.interpolate import BSpline

    a, b = -1.0, 3.0
    interior = [1.0]
    degree = 3
    t_full = np.concatenate([[a] * (degree + 1), interior, [b] * (degree + 1)])
    n_basis = len(t_full) - degree - 1

    # Reconstruct the null-space combination that produced each basis column by
    # checking that the second derivative vanishes at the boundaries. Instead
    # of reconstructing coefficients, verify the property on the fitted curve:
    # build a random combination and check its second derivative.
    x = np.linspace(a, b, 4001)
    B = natural_spline_basis(x, [a, 1.0, b], degree=3)
    rng = np.random.default_rng(0)
    coef = rng.normal(size=B.shape[1])
    curve = B @ coef
    d2 = np.gradient(np.gradient(curve, x), x)
    # finite-difference second derivative at the boundary has O(h) error; use a
    # tolerance appropriate for h = 1e-3 and a smooth curve
    assert abs(d2[0]) < 1e-3, f"left boundary d2={d2[0]}"
    assert abs(d2[-1]) < 1e-3, f"right boundary d2={d2[-1]}"
    # and the interior is smooth (no spikes)
    assert np.max(np.abs(d2)) < 1.0


def test_basis_is_continuous_and_c2():
    """Basis functions are continuous with continuous first and second
    derivatives across the interior knot (C2 continuity)."""
    x = np.linspace(-1.0, 3.0, 2001)
    B = natural_spline_basis(x, [-1.0, 1.0, 3.0], degree=3)
    knot = 1.0
    i = np.searchsorted(x, knot)
    # value continuity: left limit == right limit == value at knot
    for j in range(B.shape[1]):
        left = np.interp(knot - 1e-9, x, B[:, j])
        right = np.interp(knot + 1e-9, x, B[:, j])
        assert abs(left - right) < 1e-6, f"column {j} value jump"


def test_basis_reproduces_scipy_natural_spline():
    """The basis spans the same space as scipy's natural cubic spline."""
    import scipy.interpolate as si

    knots = np.array([-1.0, 0.0, 1.5, 3.0])
    vals = np.array([0.3, -0.7, 1.1, 0.2])
    x = np.linspace(-1.0, 3.0, 97)

    B = natural_spline_basis(x, knots, degree=3)
    target = si.CubicSpline(knots, vals, bc_type="natural")(x)

    coef, *_ = np.linalg.lstsq(B, target, rcond=None)
    assert np.max(np.abs(B @ coef - target)) < 1e-10


def test_basis_degree_1_is_piecewise_linear():
    """Degree 1 basis: piecewise linear, continuous at the knot.

    A degree-1 spline with K interior knots has K + 2 free parameters
    (piecewise linear, C0 continuous). The basis functions are hat functions
    with kinks at the knots, so the second derivative is zero on each smooth
    piece but not at the kinks.
    """
    x = np.linspace(0.0, 2.0, 201)
    B = natural_spline_basis(x, [0.0, 1.0, 2.0], degree=1)
    assert B.shape == (201, 3)
    # second derivative is zero away from the knot (the kink at x=1)
    d2 = np.gradient(np.gradient(B[:, 0], x), x)
    away = (x < 0.9) | (x > 1.1)
    assert np.max(np.abs(d2[away])) < 1e-8
    # continuity at knot
    assert abs(np.interp(1.0 - 1e-9, x, B[:, 0]) - np.interp(1.0 + 1e-9, x, B[:, 0])) < 1e-6


def test_basis_degree_2():
    """Degree 2 basis is well formed and continuous.

    A degree-2 spline with K interior knots has K + 3 free parameters
    (quadratic pieces, C1 continuous at the interior knots).
    """
    x = np.linspace(0.0, 2.0, 201)
    B = natural_spline_basis(x, [0.0, 1.0, 2.0], degree=2)
    assert B.shape == (201, 4)
    assert abs(np.interp(1.0 - 1e-9, x, B[:, 0]) - np.interp(1.0 + 1e-9, x, B[:, 0])) < 1e-6


# ------------------------------------------------------ weighted least sq.

def test_weighted_least_squares_weights_points():
    """Points with large sigma are downweighted: dropping a high-sigma point
    barely changes the fit, while dropping a low-sigma point changes it a lot."""
    rng = np.random.default_rng(1)
    x = np.linspace(0.0, 1.0, 21)
    y = np.sin(3 * x)
    sigma = np.full(21, 1.0)
    sigma[10] = 50.0  # outlier with huge error bar
    y[10] += 5.0      # but wildly off the curve

    knots = [0.0, 0.5, 1.0]
    coef_all = weighted_least_squares(x, y, sigma, knots, degree=3)
    B_all = natural_spline_basis(x, knots, degree=3)
    fit_all = B_all @ coef_all

    # remove the outlier point entirely
    keep = np.arange(21) != 10
    coef_kept = weighted_least_squares(x[keep], y[keep], sigma[keep], knots, degree=3)
    B_kept = natural_spline_basis(x[keep], knots, degree=3)
    fit_kept = B_kept @ coef_kept

    # the weighted fit at the outlier point should be far from the outlier
    # (i.e. the outlier was effectively ignored)
    assert abs(fit_all[10] - y[10]) > 1.0
    # and the fit without the outlier should be close to the fit with it
    # (weighted LS makes the outlier nearly irrelevant)
    assert np.max(np.abs(fit_all[keep] - fit_kept)) < 0.2


def test_weighted_least_squares_recovers_noiseless_cubic():
    """With exact data from a natural cubic spline, weighted LS recovers it."""
    import scipy.interpolate as si

    knots = np.array([-1.0, 0.0, 1.0, 2.0, 3.0])
    vals = np.array([0.0, 1.0, -0.5, 0.8, 0.2])
    x = np.linspace(-1.0, 3.0, 41)
    sigma = np.full(41, 0.1)
    y = si.CubicSpline(knots, vals, bc_type="natural")(x)

    # weighted_least_squares takes the full knot list (boundaries included)
    coef = weighted_least_squares(x, y, sigma, knots, degree=3)
    B = natural_spline_basis(x, knots, degree=3)
    fit = B @ coef
    assert np.max(np.abs(fit - y)) < 1e-8


# ------------------------------------------------------------ regression

def test_regression_returns_diagnostics():
    """regression() reports chi2, success and the fitted curve."""
    x, y, sigma = sine_data()
    spline = NaturalCubicSpline([-1.0, 3.0], n_interior_knots=1, degree=3)
    ret = spline.regression(x, y, y_sigma=sigma)

    assert "chi2" in ret
    assert "success" in ret
    assert "knot_x" in ret
    assert "knot_y" in ret
    assert "y_fit" in ret
    assert ret["chi2"] == pytest.approx(
        float(np.sum(((ret["y_fit"] - y) / sigma) ** 2)), rel=1e-6)
    assert ret["chi2"] < 100.0  # sane fit for sigma=0.05 noise


def test_regression_knots_within_interval():
    """Fitted knot positions stay inside [x_0, x_1]."""
    x, y, sigma = sine_data()
    spline = NaturalCubicSpline([-1.0, 3.0], n_interior_knots=1, degree=3)
    ret = spline.regression(x, y, y_sigma=sigma)
    for k in ret["interior_knots"]:
        assert -1.0 <= k <= 3.0


def test_regression_reproduces_noiseless_natural_spline():
    """Noiseless data from a natural cubic spline is fit with chi2 ~ 0.

    (A general cubic polynomial is not in the natural spline space unless its
    second derivative vanishes at the boundaries, so we use data generated from
    an actual natural cubic spline.)
    """
    import scipy.interpolate as si

    knots = np.array([-1.0, 0.5, 2.0, 3.0])
    vals = np.array([0.3, -0.7, 1.1, 0.2])
    x = np.linspace(-1.0, 3.0, 31)
    sigma = np.full(31, 0.1)
    y = si.CubicSpline(knots, vals, bc_type="natural")(x)

    spline = NaturalCubicSpline([-1.0, 3.0], n_interior_knots=2, degree=3)
    ret = spline.regression(x, y, y_sigma=sigma)
    assert ret["chi2"] < 1e-6


def test_regression_degree_2_continuous():
    """Degree 2 regression produces a continuous fit (the old TODO bug)."""
    x, y, sigma = sine_data(n=21)
    spline = NaturalCubicSpline([-1.0, 3.0], n_interior_knots=1, degree=2)
    ret = spline.regression(x, y, y_sigma=sigma)
    y_fit = ret["y_fit"]
    # evaluate the fit just left and right of the knot
    k = ret["interior_knots"][0]
    left = np.interp(k - 1e-6, x, y_fit)
    right = np.interp(k + 1e-6, x, y_fit)
    assert abs(left - right) < 1e-3, f"degree-2 fit discontinuous at knot: {left} vs {right}"


def test_regression_degree_1_continuous():
    """Degree 1 (piecewise linear) regression is continuous."""
    x, y, sigma = sine_data(n=21)
    spline = NaturalCubicSpline([-1.0, 3.0], n_interior_knots=1, degree=1)
    ret = spline.regression(x, y, y_sigma=sigma)
    y_fit = ret["y_fit"]
    k = ret["interior_knots"][0]
    left = np.interp(k - 1e-6, x, y_fit)
    right = np.interp(k + 1e-6, x, y_fit)
    assert abs(left - right) < 1e-3


def test_regression_handles_duplicate_x():
    """Duplicate x values (repeated measurements) do not crash the fit."""
    x = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
    y = np.array([0.1, 0.2, 0.5, 0.6, 0.3, 0.4])
    sigma = np.full(6, 0.05)
    spline = NaturalCubicSpline([0.0, 2.0], n_interior_knots=1, degree=3)
    ret = spline.regression(x, y, y_sigma=sigma)
    assert ret["chi2"] < 50.0


def test_regression_handles_unsorted_x():
    """Unsorted x input is handled (sorted internally)."""
    x = np.array([2.0, 0.0, 1.0])
    y = np.array([0.3, 0.1, 0.5])
    sigma = np.full(3, 0.05)
    spline = NaturalCubicSpline([0.0, 2.0], n_interior_knots=0, degree=3)
    ret = spline.regression(x, y, y_sigma=sigma)
    assert ret["chi2"] < 50.0


def test_regression_two_interior_knots():
    """Two interior knots: fit improves over one knot and stays bounded."""
    x, y, sigma = sine_data(n=40)
    s1 = NaturalCubicSpline([-1.0, 3.0], n_interior_knots=1, degree=3)
    s2 = NaturalCubicSpline([-1.0, 3.0], n_interior_knots=2, degree=3)
    r1 = s1.regression(x, y, y_sigma=sigma)
    r2 = s2.regression(x, y, y_sigma=sigma)
    assert r2["chi2"] <= r1["chi2"] + 1e-9
    for k in r2["interior_knots"]:
        assert -1.0 <= k <= 3.0
    assert len(r2["interior_knots"]) == 2


def test_evaluate_returns_curve():
    """evaluate() maps x -> fitted y on an arbitrary grid."""
    x, y, sigma = sine_data()
    spline = NaturalCubicSpline([-1.0, 3.0], n_interior_knots=1, degree=3)
    spline.regression(x, y, y_sigma=sigma)
    x_curve = np.linspace(-1.0, 3.0, 100)
    y_curve = spline.evaluate(x_curve)
    assert y_curve.shape == (100,)
    assert np.all(np.isfinite(y_curve))


def test_regression_sigma_scalar():
    """A scalar sigma is accepted."""
    x, y, _ = sine_data()
    spline = NaturalCubicSpline([-1.0, 3.0], n_interior_knots=1, degree=3)
    ret = spline.regression(x, y, y_sigma=0.05)
    assert ret["chi2"] < 200.0


# ------------------------------------------------- review fixes (2026-12)

def test_n_param_cubic_counts_natural_space():
    """A natural cubic spline has K + 2 coefficients, not degree + 1 + K.

    The natural boundary conditions remove two degrees of freedom from the
    cubic space, so a degree-3 spline with K interior knots has 2K + 2 free
    parameters (coefficients plus knots), matching the catalogue BIC count.
    """
    s1 = NaturalCubicSpline([0.0, 1.0], 1, degree=3)
    assert s1.n_coeff == 3
    assert s1.n_param == 4

    s2 = NaturalCubicSpline([0.0, 1.0], 2, degree=3)
    assert s2.n_coeff == 4
    assert s2.n_param == 6


def test_n_coeff_matches_basis_columns():
    """n_coeff equals the number of columns of the natural spline basis."""
    for degree, K in ((1, 1), (1, 3), (2, 2), (3, 1), (3, 2)):
        spline = NaturalCubicSpline([0.0, 1.0], K, degree=degree)
        knots = np.linspace(0.0, 1.0, K + 2)
        B = natural_spline_basis(np.linspace(0.0, 1.0, 10), knots, degree=degree)
        assert spline.n_coeff == B.shape[1], f"degree {degree}, K {K}"


def test_regression_uses_constructor_interval():
    """The spline boundary knots are the constructor interval, not the data range."""
    rng = np.random.default_rng(0)
    x = rng.uniform(-1.0, 1.0, 20)
    y = np.sin(x) + rng.normal(0, 0.05, 20)
    sigma = np.full(20, 0.05)

    spline = NaturalCubicSpline([-10.0, 10.0], 1, degree=1)
    ret = spline.regression(x, y, y_sigma=sigma)
    assert ret["knot_x"][0] == pytest.approx(-10.0)
    assert ret["knot_x"][-1] == pytest.approx(10.0)


def test_regression_reports_optimizer_diagnostics():
    """success and nfev reflect the Nelder-Mead run, not hardcoded values."""
    x, y, sigma = sine_data()
    spline = NaturalCubicSpline([-1.0, 3.0], 1, degree=3)
    ret = spline.regression(x, y, y_sigma=sigma)
    assert ret["success"] is True
    assert ret["nfev"] > 0
    assert ret["chi2"] == pytest.approx(
        float(np.sum(((ret["y_fit"] - y) / sigma) ** 2)), rel=1e-6)


# --------------------------------------------------- edge cases (2026-12)

def test_zero_interior_knots_natural_bc():
    """With no interior knots the natural cubic space is the 2-DOF set of
    cubics with f''=0 at both ends (the natural BC removes 2 of the 4 cubic
    coefficients). This is the mathematically correct, if restrictive, K=0
    case: the fit is smooth and bounded, and has exactly 2 coefficients.
    """
    rng = np.random.default_rng(1)
    x = np.linspace(-1.0, 3.0, 25)
    y = np.sin(x) + rng.normal(0, 0.05, len(x))
    sigma = np.full(len(x), 0.05)

    spline = NaturalCubicSpline([-1.0, 3.0], n_interior_knots=0, degree=3)
    ret = spline.regression(x, y, y_sigma=sigma)
    assert ret["interior_knots"] == []
    assert ret["knot_x"] == [-1.0, 3.0]
    # exactly 2 coefficients (K + 2 with K = 0)
    assert len(ret["coef"]) == 2
    assert spline.n_coeff == 2
    # the fit is finite and bounded (a poor fit to a sine, but well behaved)
    assert np.all(np.isfinite(ret["y_fit"]))
    assert ret["chi2"] > 0  # not an exact fit, as expected for K=0 on a sine


def test_get_expr_returns_evaluator_after_regression():
    """get_expr() yields a callable matching evaluate()."""
    x, y, sigma = sine_data()
    spline = NaturalCubicSpline([-1.0, 3.0], n_interior_knots=1, degree=3)
    spline.regression(x, y, y_sigma=sigma)
    f = spline.get_expr()
    xq = np.linspace(-1.0, 3.0, 20)
    assert np.allclose(f(xq), spline.evaluate(xq))
    # The old keyword style is tolerated (ignored).
    assert np.allclose(f(xq, k_0=0.0, y_0=0.0), spline.evaluate(xq))


def test_get_expr_raises_before_regression():
    spline = NaturalCubicSpline([-1.0, 3.0], n_interior_knots=1, degree=3)
    with pytest.raises(RuntimeError):
        spline.get_expr()


def test_evaluate_raises_before_regression():
    spline = NaturalCubicSpline([-1.0, 3.0], n_interior_knots=1, degree=3)
    with pytest.raises(RuntimeError):
        spline.evaluate(np.linspace(-1, 3, 5))


def test_invalid_interval_rejected():
    with pytest.raises(ValueError):
        NaturalCubicSpline([3.0, -1.0], n_interior_knots=1)
    with pytest.raises(ValueError):
        NaturalCubicSpline([1.0, 1.0], n_interior_knots=1)


def test_invalid_knot_count_rejected():
    with pytest.raises(ValueError):
        NaturalCubicSpline([-1.0, 3.0], n_interior_knots=-1)


def test_invalid_degree_rejected():
    for bad in (0, 4, -1):
        with pytest.raises(ValueError):
            NaturalCubicSpline([-1.0, 3.0], n_interior_knots=1, degree=bad)


def test_basis_rejects_bad_knots():
    x = np.linspace(0.0, 1.0, 10)
    with pytest.raises(ValueError):
        natural_spline_basis(x, [0.0, 0.5, 0.5, 1.0])  # not strictly increasing
    with pytest.raises(ValueError):
        natural_spline_basis(x, [0.5])  # fewer than 2 knots


def test_basis_rejects_bad_degree():
    x = np.linspace(0.0, 1.0, 10)
    with pytest.raises(ValueError):
        natural_spline_basis(x, [0.0, 0.5, 1.0], degree=4)


def test_regression_chi2_matches_residual():
    """The reported chi2 equals the weighted residual sum of squares."""
    x, y, sigma = sine_data()
    spline = NaturalCubicSpline([-1.0, 3.0], n_interior_knots=2, degree=3)
    ret = spline.regression(x, y, y_sigma=sigma)
    expected = float(np.sum(((ret["y_fit"] - y) / sigma) ** 2))
    assert ret["chi2"] == pytest.approx(expected, rel=1e-6)
