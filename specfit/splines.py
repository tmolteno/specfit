from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as tt
import scipy.interpolate as si

from .posterior_helper import get_stats, chain_covariance,  spline_run_or_load

RANDOM_SEED = 8927

# Default number of interior knots for the Bayesian spline model.
DEFAULT_N_KNOTS = 3


def get_knots(x_values, n_knots=DEFAULT_N_KNOTS):
    """
    Interior knot positions for a spline fit on x_values.

    Knots are placed at quantiles of the data so that they follow the data
    density rather than being spread uniformly (the previous implementation
    returned a single boundary point, which produced a design matrix with no
    interior knots at all).

    Parameters
    ----------
    x_values : array-like
        The independent variable (e.g. log frequency), sorted or not.
    n_knots : int
        Number of interior knots.

    Returns
    -------
    knot_list : ndarray
        Strictly increasing interior knot positions.
    """
    x_values = np.asarray(x_values, dtype=float)
    x_values = np.sort(x_values)
    n_knots = max(1, int(n_knots))

    # quantile positions strictly inside the data range
    qs = np.linspace(0.0, 1.0, n_knots + 2)[1:-1]
    knot_list = np.quantile(x_values, qs)

    # nudge any duplicates apart so the knots are strictly increasing
    knot_list = np.asarray(knot_list, dtype=float)
    for i in range(1, len(knot_list)):
        if knot_list[i] <= knot_list[i - 1]:
            knot_list[i] = knot_list[i - 1] + 1e-9
    return knot_list


def _raw_spline_design(x_values, knot_list, degree=3):
    """Unnormalised clamped B-spline design matrix on [x_min, x_max].

    The knot vector is the boundary knots repeated `degree + 1` times with the
    interior knots in between. Returns the raw basis with no column scaling.
    """
    x_values = np.asarray(x_values, dtype=float)
    knot_list = np.asarray(knot_list, dtype=float)

    x_min, x_max = x_values.min(), x_values.max()
    # boundary knots repeated degree+1 times (Clamped B-spline)
    t = np.concatenate([[x_min] * (degree + 1), knot_list, [x_max] * (degree + 1)])
    n_basis = len(t) - degree - 1

    cols = []
    for j in range(n_basis):
        c = np.zeros(n_basis)
        c[j] = 1.0
        cols.append(si.BSpline(t, c, degree, extrapolate=True)(x_values))
    return np.column_stack(cols)


def spline_design_norms(x_values, knot_list, degree=3):
    """Column norms of the raw spline design matrix on the training grid.

    These are the norms used to normalise the design matrix to unit columns.
    They must be computed on the SAME grid the model was fitted on and reused
    when evaluating the fitted curve on a different (e.g. plotting) grid;
    recomputing them on the new grid changes the basis and corrupts the curve.
    """
    B_raw = _raw_spline_design(x_values, knot_list, degree=degree)
    norms = np.linalg.norm(B_raw, axis=0)
    norms[norms == 0] = 1.0
    return norms


def evaluate_spline_design(x_values, knot_list, w, norms, degree=3):
    """Evaluate a fitted spline curve on a grid using the training norms.

    Parameters
    ----------
    x_values : array-like
        Evaluation points (e.g. a plotting grid).
    knot_list : array-like
        Interior knot positions used for the fit.
    w : array-like
        Fitted coefficients (one per spline column).
    norms : array-like
        The training-grid column norms from spline_design_norms.
    degree : int
        Spline degree (default 3).

    Returns
    -------
    curve : ndarray
        The spline evaluated at x_values.
    """
    B_raw = _raw_spline_design(x_values, knot_list, degree=degree)
    return (B_raw / np.asarray(norms, dtype=float)) @ np.asarray(w, dtype=float)


def get_spline_design(x_values, y_values, knot_list, degree=3):
    """
    Design matrix for a cubic B-spline basis on [x_min, x_max] with the given
    interior knots, normalised to unit columns.

    The basis is built numerically with scipy (no patsy dependency): the knot
    vector is the boundary knots repeated `degree + 1` times with the interior
    knots in between, and the design matrix is the B-spline basis evaluated at
    x_values. The first column is the constant term.

    Parameters
    ----------
    x_values : array-like
        Evaluation points.
    y_values : array-like
        The dependent variable (unused; kept for backwards compatibility).
    knot_list : array-like
        Interior knot positions (strictly increasing, inside the data range).
    degree : int
        Spline degree (default 3).

    Returns
    -------
    B : ndarray, shape (len(x_values), degree + len(knot_list))
        Design matrix, scaled to unit column norm.

    Notes
    -----
    The unit-norm scaling is applied to the TRAINING grid. When evaluating a
    fitted curve on a different grid, use evaluate_spline_design with the
    training-grid norms (spline_design_norms) rather than calling this function
    on the new grid, which would recompute different norms.
    """
    B = _raw_spline_design(x_values, knot_list, degree=degree)
    norms = np.linalg.norm(B, axis=0)
    norms[norms == 0] = 1.0
    return B / norms


def get_spline_model(name, freq, mu, sigma, nu0, n_knots=DEFAULT_N_KNOTS,
                     smoothness_sigma=None):
    """
    Build the Bayesian spline model for a spectral data set.

    The model fits log(flux) as a cubic B-spline in log(frequency / nu0) with
    a normal likelihood. Optionally a smoothness prior is placed on the second
    differences of the coefficients (see the README TODO: "Use smoothness as a
    prior"), which regularises the fit and removes the need to choose the model
    order by hand.

    Parameters
    ----------
    name : str
        A unique key to identify this model.
    freq : array-like
        Measurement frequencies (Hz).
    mu : array-like
        Measured intensities (Jy).
    sigma : array-like
        Standard deviation of each measurement (same units as mu).
    nu0 : float
        Reference frequency (Hz).
    n_knots : int
        Number of interior knots.
    smoothness_sigma : float or None
        If not None, a smoothness prior with this standard deviation is placed
        on the second differences of the spline coefficients.

    Returns
    -------
    model : pm.Model
    knot_list : ndarray
        The interior knot positions used.
    """
    x_data = np.log(np.asarray(freq, dtype=float) / nu0)
    y_data = np.log(np.asarray(mu, dtype=float))
    y_err = np.asarray(sigma, dtype=float)

    # sigma is an absolute measurement error; in log space the relative error
    # propagates as sigma / mu.
    y_err_log = y_err / np.asarray(mu, dtype=float)

    knot_list = get_knots(x_data, n_knots=n_knots)

    B = get_spline_design(x_data, y_data, knot_list)

    COORDS = {
        "splines": np.arange(B.shape[1]),
        "obs": range(len(y_data)),
    }
    with pm.Model(coords=COORDS) as _model:
        w = pm.Normal("w", mu=0, sigma=2, size=B.shape[1], dims="splines")

        if smoothness_sigma is not None and B.shape[1] >= 3:
            # Smoothness prior on the second differences of the coefficients:
            # each second difference is penalised as if drawn from
            # N(0, smoothness_sigma). Implemented as a potential because the
            # quantity depends on w and so cannot be an observed random
            # variable. A smaller smoothness_sigma forces a smoother fit.
            D = _second_difference_matrix(B.shape[1])
            sd = tt.dot(D, w)
            logp = (-0.5 * (sd / smoothness_sigma) ** 2
                    - tt.log(smoothness_sigma * np.sqrt(2 * np.pi)))
            pm.Potential("smoothness", tt.sum(logp))

        mu_model = pm.Deterministic("mu", pm.math.dot(B, w))
        D = pm.Normal("likelihood", mu=mu_model, sigma=y_err_log,
                      observed=y_data, dims="obs")

    return _model, knot_list


def _second_difference_matrix(n):
    """Matrix D with D[i, i:i+3] = [1, -2, 1], shape (n-2, n)."""
    D = np.zeros((max(0, n - 2), n))
    for i in range(n - 2):
        D[i, i] = 1.0
        D[i, i + 1] = -2.0
        D[i, i + 2] = 1.0
    return D


def spline_inference(name, freq, mu, sigma, nu0,
                     n_samples=1000, n_chains=4, n_knots=DEFAULT_N_KNOTS,
                     smoothness_sigma=None):
    """Infer a spectral spline from original measurements.

    Use Bayesian inference to infer the coefficients of a spline model for the
    spectral data.

    Parameters
    ----------
    name : str
        A unique key to identify this model. This is used to cache results
        of the inference.
    freq : array-like
        The frequencies at which the measurements are made (Hz).
    mu : array-like
        The intensities (in Jy) for each measurement.
    sigma : array-like
        The estimate of the standard deviation of each measurement.
    nu0 : float
        The reference frequency (Hz).
    n_samples : int
        Number of posterior samples per chain.
    n_chains : int
        Number of sampling chains.
    n_knots : int
        Number of interior knots.
    smoothness_sigma : float or None
        Smoothness prior scale (see get_spline_model).

    Returns
    -------
    tuple
        (names, stats, a_cov, a_corr, idata, model, knot_list)
    """
    _model, knot_list = get_spline_model(name, freq, mu, sigma, nu0,
                                         n_knots=n_knots,
                                         smoothness_sigma=smoothness_sigma)
    _idata = spline_run_or_load(_model, fname=f"idata_{name}_{len(knot_list)}.nc",
                                n_samples=n_samples, n_tune=n_samples,
                                n_chains=n_chains,
                                cache=False)

    # Posterior statistics pooled over all chains (the previous implementation
    # used only chain 0).
    w = _idata.posterior["w"].values  # (chain, draw, spline)
    n_chains_actual, n_draws, n_splines = w.shape
    pooled = w.reshape(n_chains_actual * n_draws, n_splines)
    a_cov = np.cov(pooled, rowvar=False)
    a_corr = np.corrcoef(pooled, rowvar=False)

    stats, names = get_stats(_idata.posterior)

    return names, stats, a_cov, a_corr, _idata, _model, knot_list


def plot_spline_design(freq, mu, nu0, knot_list):
    """Plot the individual spline basis functions."""
    x_data = np.log(np.asarray(freq, dtype=float) / nu0)
    y_data = np.log(np.asarray(mu, dtype=float))

    test_freq = np.linspace(x_data[0], x_data[-1], 100)
    # The model is fitted on the data grid, so the basis is normalised there;
    # use the training-grid norms to draw the same basis on the plot grid.
    norms = spline_design_norms(x_data, knot_list)
    B = _raw_spline_design(test_freq, knot_list) / norms
    spline_df = (
        pd.DataFrame(B)
        .assign(freq=test_freq)
        .melt("freq", var_name="spline_i", value_name="value")
    )

    color = plt.cm.magma(np.linspace(0, 0.80, len(spline_df.spline_i.unique())))

    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1)

    for i, c in enumerate(color):
        subset = spline_df.query(f"spline_i == {i}")
        subset.plot("freq", "value", c=c, ax=ax, label=i)
    ax.legend(title="Spline Index", loc="upper center", fontsize=8, ncol=6);
    plt.show()


def plot_spline(idata, freq, mu, nu0, knot_list):
    """Plot the posterior mean spline fit over the data."""
    x_data = np.log(np.asarray(freq, dtype=float) / nu0)
    y_data = np.log(np.asarray(mu, dtype=float))

    test_freq = np.linspace(x_data[0], x_data[-1], 100)

    wp = idata.posterior["w"].mean(("chain", "draw")).values

    # The coefficients w were fitted against a design matrix normalised on the
    # DATA grid, so evaluate the curve on the plot grid using the SAME
    # training-grid norms (not norms recomputed on test_freq).
    norms = spline_design_norms(x_data, knot_list)
    B = evaluate_spline_design(test_freq, knot_list, wp, norms)

    # Individual weighted basis functions: the normalised plotting-grid basis
    # scaled column-wise by the posterior mean coefficients.
    B_weighted = _raw_spline_design(test_freq, knot_list) / norms
    B_weighted = B_weighted * wp

    spline_df = (
        pd.DataFrame(B_weighted)
        .assign(freq=test_freq)
        .melt("freq", var_name="spline_i", value_name="value")
    )

    spline_df_merged = (
        pd.DataFrame(B)
        .assign(freq=test_freq)
        .melt("freq", var_name="spline_i", value_name="value")
    )

    color = plt.cm.rainbow(np.linspace(0, 1, len(spline_df.spline_i.unique())))

    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1)

    for i, c in enumerate(color):
        subset = spline_df.query(f"spline_i == {i}")
        subset.plot("freq", "value", c=c, ax=ax, label=i)

    spline_df_merged.plot("freq", "value", c="black", lw=2, ax=ax)

    ax.plot(x_data, y_data, "o")
    for knot in knot_list:
        ax.axvline(knot, color="grey", alpha=0.4);
    plt.show()
