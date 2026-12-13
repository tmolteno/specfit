"""
Tests for the Bayesian spline model in specfit.splines.

These tests drive the numeric implementation:
  - get_knots produces real interior knots (not a single boundary point),
  - get_spline_design builds a design matrix without patsy,
  - the model samples and the posterior has the expected variables,
  - posterior statistics use all chains,
  - the likelihood honours the data sigma convention,
  - a smoothness prior is available on the coefficients.
"""
import numpy as np
import pytest

import specfit as sf


# ---------------------------------------------------------------- fixtures

def j1939_data():
    """The J1939-6342 calibrator data used throughout the examples."""
    original_data = np.array(
        [[0.408,  6.24, 0.312 ],
         [0.843, 13.65, 0.6825],
         [1.38 , 14.96, 0.748 ],
         [1.413, 14.87, 0.7435],
         [1.612, 14.47, 0.7235],
         [1.66 , 14.06, 0.703 ],
         [1.665, 14.21, 0.7105],
         [2.295, 11.95, 0.5975],
         [2.378, 11.75, 0.5875],
         [4.8  ,  5.81, 0.2905],
         [4.8  ,  5.76, 0.288 ],
         [4.835,  5.72, 0.286 ],
         [4.85 ,  5.74, 0.287 ],
         [8.415,  2.99, 0.1495],
         [8.42 ,  2.97, 0.1485],
         [8.64 ,  2.81, 0.1405]])
    freq_ghz, S, delta_S = original_data.T
    return freq_ghz * 1e9, S, delta_S


# --------------------------------------------------------------- knot logic

def test_get_knots_returns_interior_knots():
    """get_knots must return interior knots, not a single boundary point."""
    x = np.linspace(0.0, 1.0, 20)
    knots = sf.get_knots(x, n_knots=2)
    assert len(knots) == 2
    # interior knots must lie strictly inside the data range
    assert np.all(knots > x[0])
    assert np.all(knots < x[-1])
    assert np.all(np.diff(knots) > 0)


def test_get_knots_default_count():
    """Default knot count is positive."""
    x = np.linspace(-1.0, 1.0, 10)
    knots = sf.get_knots(x)
    assert len(knots) >= 1


# ----------------------------------------------------------- design matrix

def test_get_spline_design_shape():
    """The design matrix has one column per spline coefficient."""
    x = np.linspace(0.0, 1.0, 30)
    y = np.sin(x)
    knots = np.array([0.3, 0.7])
    B = sf.get_spline_design(x, y, knots)
    # clamped cubic B-spline with K interior knots has K + degree + 1 columns
    assert B.shape == (30, 6)
    assert np.all(np.isfinite(B))


def test_get_spline_design_no_patsy():
    """get_spline_design works without patsy installed."""
    import specfit.splines as splines_mod
    src = open(splines_mod.__file__).read()
    assert "dmatrix" not in src


def test_get_spline_design_spans_natural_space():
    """The design matrix spans the same space as a natural cubic spline."""
    import scipy.interpolate as si

    x = np.linspace(-1.0, 3.0, 50)
    y = np.sin(x)
    knots = np.array([0.0, 1.5])
    B = sf.get_spline_design(x, y, knots)

    # a natural cubic spline through the knot values
    knot_full = np.concatenate([[-1.0], knots, [3.0]])
    vals = np.array([0.1, -0.4, 0.9, 0.2])
    target = si.CubicSpline(knot_full, vals, bc_type="natural")(x)

    coef, *_ = np.linalg.lstsq(B, target, rcond=None)
    assert np.max(np.abs(B @ coef - target)) < 1e-8


# ------------------------------------------------------------------ model

def test_get_spline_model_builds():
    """get_spline_model returns a model and a knot list."""
    freq, S, sigma = j1939_data()
    nu0 = 1.0e9
    model, knots = sf.get_spline_model("test", freq, S, sigma, nu0)
    assert len(knots) >= 1
    # the model has a 'w' variable
    names = [v.name for v in model.named_vars.values()]
    assert "w" in names


def test_spline_inference_runs():
    """spline_inference runs end to end and returns the documented tuple."""
    freq, S, sigma = j1939_data()
    nu0 = 1.0e9
    result = sf.spline_inference("test-j1939", freq, S, sigma, nu0,
                                 n_samples=50, n_chains=2)
    names, stats, a_cov, a_corr, idata, model, knots = result
    assert len(names) > 0
    assert idata.posterior["w"].shape[0] == 2  # 2 chains
    # posterior statistics use all chains, not just chain 0
    w_all = idata.posterior["w"].values  # (chain, draw, spline)
    assert a_cov.shape == (w_all.shape[2], w_all.shape[2])


def test_spline_inference_uses_all_chains():
    """The covariance is computed over all chains pooled."""
    freq, S, sigma = j1939_data()
    nu0 = 1.0e9
    names, stats, a_cov, a_corr, idata, model, knots = \
        sf.spline_inference("test-chains", freq, S, sigma, nu0,
                            n_samples=40, n_chains=3)
    w = idata.posterior["w"].values  # (chain, draw, spline)
    n_chains, n_draws, n_splines = w.shape
    # pooled over chains and draws
    pooled = w.reshape(n_chains * n_draws, n_splines)
    expected_cov = np.cov(pooled, rowvar=False)
    assert np.allclose(a_cov, expected_cov, rtol=1e-6)


def test_smoothness_prior_option():
    """get_spline_model accepts a smoothness prior scale."""
    freq, S, sigma = j1939_data()
    nu0 = 1.0e9
    model, knots = sf.get_spline_model("test-smooth", freq, S, sigma, nu0,
                                       smoothness_sigma=0.5)
    # the model should still have 'w'
    names = [v.name for v in model.named_vars.values()]
    assert "w" in names


# ------------------------------------------------- review fixes (2026-12)

def test_spline_design_norms_are_trainable():
    """spline_design_norms gives the column norms used for unit scaling."""
    x = np.linspace(0.0, 1.0, 30)
    knots = np.array([0.3, 0.7])
    B = sf.get_spline_design(x, None, knots)
    norms = sf.spline_design_norms(x, knots)
    assert norms.shape == (B.shape[1],)
    # columns of B are unit norm after scaling
    assert np.allclose(np.linalg.norm(B, axis=0), 1.0)
    # and the raw basis has the reported norms
    x_min, x_max = x.min(), x.max()
    import scipy.interpolate as si
    t = np.concatenate([[x_min] * 4, knots, [x_max] * 4])
    n_basis = len(t) - 3 - 1
    cols = []
    for j in range(n_basis):
        c = np.zeros(n_basis)
        c[j] = 1.0
        cols.append(si.BSpline(t, c, 3, extrapolate=True)(x))
    B_raw = np.column_stack(cols)
    assert np.allclose(norms, np.linalg.norm(B_raw, axis=0))


def test_evaluate_spline_design_keeps_training_norms():
    """evaluate_spline_design must use the supplied training norms.

    The Bayesian spline fits coefficients w against a unit-norm-normalised
    design matrix built on the training grid. Evaluating the fitted curve on
    a plotting grid must apply the SAME training norms; recomputing norms on
    the plotting grid changes the basis and corrupts the curve.
    """
    import specfit.splines as spl_mod

    freq, S, sigma = j1939_data()
    nu0 = 1.0e9
    x_train = np.log(freq / nu0)
    knots = sf.get_knots(x_train, n_knots=2)

    # training design (normalised on the training grid)
    B_train = spl_mod.get_spline_design(x_train, None, knots)
    norms = np.linalg.norm(
        spl_mod._raw_spline_design(x_train, knots), axis=0)
    assert np.allclose(norms, spl_mod.spline_design_norms(x_train, knots))

    # posterior weights
    rng = np.random.default_rng(0)
    w = rng.normal(0, 1, B_train.shape[1])

    # plotting grid deliberately different from the training grid
    x_plot = np.linspace(x_train.min(), x_train.max(), 100)
    curve = spl_mod.evaluate_spline_design(x_plot, knots, w, norms)

    # The curve must equal the raw plotting-grid basis rescaled by the
    # TRAINING norms:
    B_raw_plot = spl_mod._raw_spline_design(x_plot, knots)
    expected = (B_raw_plot / norms) @ w
    assert np.allclose(curve, expected)

    # And it must NOT equal the curve from re-normalising on the plot grid
    # (the bug), which would differ because the norms differ between grids:
    B_plot_renormalised = spl_mod.get_spline_design(x_plot, None, knots)
    buggy = B_plot_renormalised @ w
    assert not np.allclose(curve, buggy)


def test_plot_spline_reuses_training_norms(monkeypatch):
    """plot_spline evaluates the curve through evaluate_spline_design."""
    import types

    import xarray as xr

    import specfit.splines as spl_mod

    freq, S, sigma = j1939_data()
    nu0 = 1.0e9
    x_train = np.log(freq / nu0)
    knots = sf.get_knots(x_train, n_knots=2)
    B_train = spl_mod.get_spline_design(x_train, None, knots)
    w = np.linspace(-1.0, 1.0, B_train.shape[1])

    w_data = np.tile(w, (1, 3, 1))  # (chain, draw, spline)
    w_da = xr.DataArray(w_data,
                        coords={"chain": [0], "draw": np.arange(3),
                                "spline": np.arange(len(w))},
                        dims=["chain", "draw", "spline"])
    idata = types.SimpleNamespace(posterior=xr.Dataset({"w": w_da}))

    captured = {}

    real_evaluate = spl_mod.evaluate_spline_design

    def spy_evaluate(x_plot, knot_list, w_vec, norms):
        captured["args"] = (x_plot, np.asarray(w_vec), np.asarray(norms))
        return real_evaluate(x_plot, knot_list, w_vec, norms)

    monkeypatch.setattr(spl_mod, "evaluate_spline_design", spy_evaluate)
    # Avoid the interactive show
    monkeypatch.setattr(spl_mod.plt, "show", lambda *a, **k: None)

    spl_mod.plot_spline(idata, freq, S, nu0, knots)

    x_plot, w_vec, norms = captured["args"]
    # The norms passed to evaluation must be the training-grid norms
    assert np.allclose(norms, spl_mod.spline_design_norms(x_train, knots))
    # The plotting grid differs from the training grid
    assert len(x_plot) != len(x_train)


# --------------------------------------------------- edge cases (2026-12)

def test_get_knots_nudges_duplicates_apart():
    """Coincident quantile knots are nudged to stay strictly increasing."""
    # Data with a huge tie at one quantile would produce duplicate knots.
    x = np.array([0.0] * 10 + [1.0] * 10)
    knots = sf.get_knots(x, n_knots=3)
    assert np.all(np.diff(knots) > 0)


def test_get_knots_single_knot():
    x = np.linspace(0.0, 1.0, 20)
    knots = sf.get_knots(x, n_knots=1)
    assert len(knots) == 1
    assert 0.0 < knots[0] < 1.0


def test_spline_design_norms_positive_and_finite():
    x = np.linspace(0.0, 1.0, 30)
    knots = np.array([0.3, 0.7])
    norms = sf.spline_design_norms(x, knots)
    assert np.all(np.isfinite(norms))
    assert np.all(norms > 0)


def test_evaluate_spline_design_matches_get_spline_design_on_train_grid():
    """On the training grid, evaluate_spline_design reproduces the design."""
    x = np.linspace(0.0, 1.0, 30)
    knots = np.array([0.3, 0.7])
    norms = sf.spline_design_norms(x, knots)
    w = np.arange(len(knots) + 4, dtype=float)
    curve = sf.evaluate_spline_design(x, knots, w, norms)
    # get_spline_design normalises columns to unit norm; evaluating with the
    # same norms and weights must equal B @ w.
    B = sf.get_spline_design(x, None, knots)
    assert np.allclose(curve, B @ w)


def test_second_difference_matrix_shape_and_values():
    from specfit.splines import _second_difference_matrix
    D = _second_difference_matrix(5)
    assert D.shape == (3, 5)
    assert np.allclose(D[0], [1.0, -2.0, 1.0, 0.0, 0.0])
    assert np.allclose(D[2], [0.0, 0.0, 1.0, -2.0, 1.0])


def test_second_difference_matrix_small_n():
    from specfit.splines import _second_difference_matrix
    assert _second_difference_matrix(2).shape == (0, 2)
    assert _second_difference_matrix(0).shape == (0, 0)
