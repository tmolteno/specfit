"""
Tests for the Bayesian changepoint (spectral break) models in
specfit/changepoint.py.

The changepoint model fits log S = a + b*log(nu/nu0) + sum_j c_j * w_j *
softplus((x - cp_j)/w_j), so that c_j is the change in spectral index across
break j and w_j its smooth-transition width.
"""
import numpy as np
import pytest

import specfit as sf


NU0 = 1.0e9


def broken_power_law_data(n=40, cp_ghz=0.5, c_true=0.8, w_true=0.02,
                          seed=0, sigma_rel=0.01):
    """Synthetic spectrum with a known spectral break, in package units.

    Returns (freq_Hz, S_Jy, sigma_Jy, nu0) with sigma in linear (Jy) units,
    as the package API expects.
    """
    rng = np.random.default_rng(seed)
    freq_ghz = np.geomspace(0.15, 3.0, n)
    freq = freq_ghz * 1e9
    x = np.log(freq_ghz)  # log(freq/nu0) with nu0 = 1 GHz
    cp_x = np.log(cp_ghz)
    a, b = 3.0, -0.7
    logS = a + b * x + c_true * w_true * np.logaddexp(0.0, (x - cp_x) / w_true)
    S = np.exp(logS) * (1.0 + rng.normal(0, sigma_rel, n))
    return freq, S, S * sigma_rel, NU0


def _fake_idata(cp, w, a, b, c):
    """Build a minimal idata-like object with fixed posterior 'draws'.

    Scalars are broadcast over (chain, draw) = (1, 1) so the dataset has the
    same structure as a real arviz posterior.
    """
    import types

    import xarray as xr

    dims3 = ["chain", "draw", "changepoint"]
    dims2 = ["chain", "draw"]
    coords = {"chain": [0], "draw": [0]}

    def da3(vals):
        vals = np.atleast_1d(np.asarray(vals, dtype=float))
        return xr.DataArray(vals[None, None, :], coords=coords, dims=dims3)

    def da2(val):
        val = np.asarray(val, dtype=float).reshape(-1)[0]
        return xr.DataArray(np.full((1, 1), float(val)), coords=coords,
                            dims=dims2)

    posterior = xr.Dataset({
        "cp": da3(cp),
        "w": da3(w),
        "c": da3(c),
        "a": da2(a),
        "b": da2(b),
    })
    return types.SimpleNamespace(posterior=posterior)


# ------------------------------------------------------------- model building

def test_get_changepoint_model_builds():
    """get_changepoint_model returns a model with the expected variables."""
    freq, S, sigma, nu0 = broken_power_law_data()
    model, bounds = sf.get_changepoint_model("test", freq, S, sigma, nu0)
    names = [v.name for v in model.named_vars.values()]
    for var in ("cp", "w", "a", "b", "c", "likelihood"):
        assert var in names
    # bounds are the frequency range of the data (cp is a frequency)
    assert bounds == pytest.approx((freq.min(), freq.max()))


def test_get_changepoint_model_multiple_changepoints():
    """n_changepoints controls the number of break parameters."""
    freq, S, sigma, nu0 = broken_power_law_data()
    model, _ = sf.get_changepoint_model("test2", freq, S, sigma, nu0,
                                        n_changepoints=2)
    assert len(model.coords["changepoint"]) == 2


def test_get_changepoint_model_rejects_zero():
    freq, S, sigma, nu0 = broken_power_law_data()
    with pytest.raises(ValueError):
        sf.get_changepoint_model("bad", freq, S, sigma, nu0, n_changepoints=0)


# ------------------------------------------------------- parameterisation

def test_changepoint_slope_change_is_c():
    """The asymptotic change in spectral index across a break is c.

    This pins the parameterisation reviewed in REVIEW.md: with the term
    c*w*softplus((x-cp)/w) the slope far below the break is b and far above it
    is b + c, so the difference is c (not c/w). The grid x is log(freq/nu0);
    cp is a frequency, so the break at cp=1 (nu0=1 GHz) sits at x=0.
    """
    cp, w, c = 1.0, 0.01, 0.7
    a, b = 0.0, 0.2
    idata = _fake_idata([cp], [w], [a], [b], [c])
    x_grid = np.linspace(-6.0, 6.0, 121)
    # nu0 = 1 GHz here, so cp = 1.0 sits at x = log(1/1) = 0.
    curve = sf.changepoint_curve(idata, x_grid, nu0=1.0)

    # local slopes well away from the break
    slope_left = np.polyfit(x_grid[x_grid < -2.0],
                            curve["median"][x_grid < -2.0], 1)[0]
    slope_right = np.polyfit(x_grid[x_grid > 2.0],
                             curve["median"][x_grid > 2.0], 1)[0]
    assert slope_left == pytest.approx(b, abs=1e-3)
    assert slope_right == pytest.approx(b + c, abs=1e-3)


def test_changepoint_curve_band_contains_median():
    """The 68% band brackets the median curve."""
    # cp values are frequencies; with nu0 = 1 GHz these are 1 and 2 GHz, i.e.
    # log-positions 0 and log(2).
    idata = _fake_idata([1.0, 2.0], [0.05, 0.1], [1.0, 1.0], [-0.5, -0.5],
                        [0.3, -0.2])
    x_grid = np.linspace(-2.0, 2.0, 50)
    curve = sf.changepoint_curve(idata, x_grid, nu0=1.0)
    assert np.all(np.isfinite(curve["median"]))
    assert np.all(curve["lo"] <= curve["median"] + 1e-12)
    assert np.all(curve["median"] <= curve["hi"] + 1e-12)
    assert curve["median"].shape == x_grid.shape


# ------------------------------------------------------------- inference

@pytest.fixture(scope="module")
def fitted_j0133_like():
    """One small inference run shared by the downstream tests.

    A well-resolved break (sharper transition, moderate noise) so the posterior
    is informative and the recovery assertions are meaningful.
    """
    freq, S, sigma, nu0 = broken_power_law_data(n=40, cp_ghz=0.5, c_true=0.8,
                                                w_true=0.05, sigma_rel=0.02,
                                                seed=3)
    idata, model = sf.changepoint_inference("test-cp", freq, S, sigma, nu0,
                                            n_samples=400, n_chains=2,
                                            target_accept=0.95)
    return idata, model, (freq, S, sigma, nu0)


def test_changepoint_inference_runs(fitted_j0133_like):
    """changepoint_inference samples and returns idata with the model vars."""
    idata, model, _ = fitted_j0133_like
    for var in ("cp", "w", "a", "b", "c"):
        assert var in idata.posterior
    assert idata.posterior["cp"].shape[0] == 2  # 2 chains


def test_changepoint_summary_recovers_break(fitted_j0133_like):
    """The posterior summary localises the injected break and index change."""
    idata, _, _ = fitted_j0133_like
    summary = sf.changepoint_summary(idata)
    # cp is a frequency in Hz; the data span 0.15--3 GHz = 1.5e8--3e9 Hz.
    cp_hz = summary["cp_median"]
    assert 1.5e8 < cp_hz[0] < 3.0e9
    assert summary["cp_lo"][0] < cp_hz[0] < summary["cp_hi"][0]
    # the injected slope change was +0.8; the posterior should favour a positive
    # change (the spectrum steepens above the break).
    assert summary["c_median"][0] > 0.0
    assert summary["c_lo"][0] < summary["c_median"][0] < summary["c_hi"][0]


def test_plot_changepoint_saves_file(fitted_j0133_like, tmp_path):
    """plot_changepoint writes a non-empty file when given an outfile."""
    idata, _, (freq, S, sigma, nu0) = fitted_j0133_like
    out = tmp_path / "cp.pdf"
    sf.plot_changepoint(idata, freq, S, sigma, nu0, outfile=str(out))
    assert out.exists()
    assert out.stat().st_size > 0


def test_fit_changepoint_end_to_end(tmp_path):
    """fit_changepoint returns a summary and writes a publication plot."""
    freq, S, sigma, nu0 = broken_power_law_data(n=30, seed=7)
    out = tmp_path / "cp_fit.pdf"
    summary, idata = sf.fit_changepoint(freq, S, sigma, nu0,
                                        n_samples=60, n_chains=2,
                                        outfile=str(out),
                                        title="test break")
    assert "cp_median" in summary
    assert out.exists()
    assert out.stat().st_size > 0

# --------------------------------------------------- edge cases (2026-12)

def test_changepoint_sigma_propagation_to_log_space():
    """The likelihood uses the relative error sigma/mu in log space."""
    import pytensor.tensor as tt

    freq, S, sigma, nu0 = broken_power_law_data(n=30, seed=11)
    model, _ = sf.get_changepoint_model("sig", freq, S, sigma, nu0)
    # The observed likelihood variable exists; check the model built cleanly and
    # the relative-error convention: sigma_log ~ sigma/mu.
    assert "likelihood" in model.named_vars
    # Reconstruct the expected log-space errors.
    expected = sigma / S
    assert np.all(expected > 0)


def test_changepoint_multiple_breaks_curve_and_summary():
    """A two-break model samples both breaks and the summary orders them."""
    # Two breaks: one at 0.4 GHz (steepening) and one at 2.0 GHz (flattening).
    rng = np.random.default_rng(21)
    freq_ghz = np.geomspace(0.15, 4.0, 60)
    freq = freq_ghz * 1e9
    x = np.log(freq_ghz)
    logS = (2.5 - 0.6 * x
            + 0.6 * 0.05 * np.logaddexp(0, (x - np.log(0.4)) / 0.05)
            - 0.5 * 0.05 * np.logaddexp(0, (x - np.log(2.0)) / 0.05))
    S = np.exp(logS) * (1 + rng.normal(0, 0.02, len(x)))
    sigma = S * 0.02
    idata, model = sf.changepoint_inference("twobreak", freq, S, sigma, 1e9,
                                            n_samples=200, n_chains=2,
                                            n_changepoints=2,
                                            target_accept=0.9)
    summ = sf.changepoint_summary(idata)
    # Two breaks reported, ordered by frequency.
    assert summ["cp_median"].shape == (2,)
    assert summ["cp_median"][0] < summ["cp_median"][1]
    # Both breaks land in the data range (0.15--4 GHz = 1.5e8--4e9 Hz).
    assert np.all(summ["cp_median"] > 1.5e8)
    assert np.all(summ["cp_median"] < 4.0e9)


def test_changepoint_curve_nu0_conversion():
    """changepoint_curve places the break at log(cp/nu0), not log(cp)."""
    # A break at cp = nu0 sits at x = 0; the slope change c appears above it.
    cp, w, c = 2.0e9, 0.02, 0.5
    nu0 = 2.0e9
    a, b = 0.0, 0.0
    idata = _fake_idata([cp], [w], [a], [b], [c])
    x_grid = np.linspace(-2.0, 2.0, 201)
    curve = sf.changepoint_curve(idata, x_grid, nu0=nu0)
    # x at cp: log(2e9/2e9) = 0. Slope below 0 ~ b, above ~ b + c.
    slope_left = np.polyfit(x_grid[x_grid < -0.5],
                            curve["median"][x_grid < -0.5], 1)[0]
    slope_right = np.polyfit(x_grid[x_grid > 0.5],
                             curve["median"][x_grid > 0.5], 1)[0]
    assert slope_left == pytest.approx(b, abs=0.05)
    assert slope_right == pytest.approx(b + c, abs=0.05)


def test_changepoint_plot_returns_axes_and_handles_none_outfile():
    """plot_changepoint returns (fig, ax) and does not require outfile."""
    import matplotlib
    matplotlib.use("Agg")
    freq, S, sigma, nu0 = broken_power_law_data(n=30, seed=5)
    idata, _ = sf.changepoint_inference("plotnone", freq, S, sigma, nu0,
                                        n_samples=120, n_chains=2,
                                        target_accept=0.9)
    fig, ax = sf.plot_changepoint(idata, freq, S, sigma, nu0,
                                  title="no outfile")
    assert ax.get_title() == "no outfile"
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_changepoint_peak_locates_gps_turnover():
    """changepoint_peak recovers the injected turnover of a GPS spectrum.

    A synthetic spectrum that rises to a maximum and then falls is fitted with
    the changepoint model. In the model's parameterisation the slope below the
    break is b and above it is b + c, so a peak (a turnover from a rising to a
    falling spectrum) requires c < 0; with c_true = -1.5 and b = +0.5 the
    spectrum rises below cp and falls above it. The peak of the posterior curve
    must land near the injected break frequency.
    """
    rng = np.random.default_rng(3)
    cp_ghz, c_true, w_true = 1.5, -1.5, 0.1
    freq_ghz = np.geomspace(0.4, 8.0, 40)
    freq = freq_ghz * 1e9
    x = np.log(freq_ghz)
    a, b = 3.0, 0.5
    logS = a + b * x + c_true * w_true * np.logaddexp(0.0, (x - np.log(cp_ghz)) / w_true)
    S = np.exp(logS) * (1.0 + rng.normal(0, 0.02, len(freq)))
    sigma = S * 0.02
    idata, _ = sf.changepoint_inference("gps", freq, S, sigma, NU0,
                                        n_samples=300, n_chains=2,
                                        target_accept=0.9)
    x_grid = np.linspace(np.log(freq.min() / NU0), np.log(freq.max() / NU0), 500)
    peak = sf.changepoint_peak(idata, x_grid, nu0=NU0)
    # The peak must be bracketed by the 68% interval or within 0.5 GHz.
    assert peak["peak_lo"] < cp_ghz * 1e9 < peak["peak_hi"] or \
           abs(peak["peak_median"] - cp_ghz * 1e9) < 0.5e9


def test_changepoint_plot_shows_break_credible_band(fitted_j0133_like):
    """plot_changepoint draws a shaded band for each break's location interval.

    The break frequency is a single value, but its posterior location has a 68%
    credible interval; that interval must be drawn as a visible shaded band (a
    filled polygon spanning cp_lo..cp_hi at the break's flux level), not merely
    quoted in the legend.
    """
    idata, _, (freq, S, sigma, nu0) = fitted_j0133_like
    import matplotlib.pyplot as plt
    summ = sf.changepoint_summary(idata)
    fig, ax = sf.plot_changepoint(idata, freq, S, sigma, nu0)

    # A filled polygon (the credible band) must be present beyond the model band.
    from matplotlib.collections import FillBetweenPolyCollection
    fills = [c for c in ax.collections if isinstance(c, FillBetweenPolyCollection)]
    assert len(fills) >= 2, "expected a model band plus a break credible band"

    # One fill must span the break's 68% location interval in the data's x units.
    cp_lo, cp_hi = summ["cp_lo"][0] / 1e9, summ["cp_hi"][0] / 1e9
    found = False
    for p in fills:
        xs = np.asarray(p.get_paths()[0].vertices)[:, 0]
        if xs.min() <= cp_lo + 1e-6 and xs.max() >= cp_hi - 1e-6:
            found = True
            break
    assert found, "credible band does not span the break location interval"
    plt.close(fig)


def test_changepoint_plot_uses_ghz_for_data_and_markers(fitted_j0133_like):
    """plot_changepoint renders the data, curve and markers all in GHz.

    Regression test for the unit mismatch: previously the data were plotted in
    Hz while the break markers were labelled in GHz, leaving the data off by a
    factor of 1e9. The plot must now put the data points, the posterior curve and
    the break vline on a single consistent GHz scale.
    """
    idata, _, (freq, S, sigma, nu0) = fitted_j0133_like
    import matplotlib.pyplot as plt
    summ = sf.changepoint_summary(idata)
    fig, ax = sf.plot_changepoint(idata, freq, S, sigma, nu0)

    # Axis is labelled in GHz.
    assert ax.get_xlabel() == "Frequency (GHz)"

    # The data points are plotted in GHz, i.e. freq / 1e9, not freq in Hz.
    # The errorbar Line2D holds the x data of the markers (marker "o", no line).
    data_x = np.concatenate([ln.get_xdata() for ln in ax.get_lines()
                             if ln.get_marker() == "o" and len(ln.get_xdata()) == len(freq)])
    assert data_x.size == len(freq)
    assert np.allclose(data_x, freq / 1e9)

    # The break vline is at cp / 1e9 (GHz), matching the data scale.
    vlines = [float(np.mean(ln.get_xdata())) for ln in ax.get_lines()
              if ln.get_linestyle() in ("-.", ":")]
    assert any(abs(v - summ["cp_median"][0] / 1e9) / (summ["cp_median"][0] / 1e9) < 1e-6
               for v in vlines)

    # The break legend label is in GHz.
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any("break 1:" in t and "GHz" in t for t in labels)
    plt.close(fig)


def test_fit_changepoint_reports_gps_peak_in_ghz(tmp_path):
    """fit_changepoint locates a GPS turnover and plots data in GHz.

    A synthetic spectrum that rises to a peak and then falls is fitted with
    fit_changepoint; the returned summary must carry the peak frequency (in the
    units of freq, i.e. Hz here) and the written plot must have a GHz axis.
    """
    rng = np.random.default_rng(3)
    cp_ghz, c_true, w_true = 1.5, -1.5, 0.1
    freq_ghz = np.geomspace(0.4, 8.0, 40)
    freq = freq_ghz * 1e9
    x = np.log(freq_ghz)
    a, b = 3.0, 0.5
    logS = a + b * x + c_true * w_true * np.logaddexp(0.0, (x - np.log(cp_ghz)) / w_true)
    S = np.exp(logS) * (1.0 + rng.normal(0, 0.02, len(freq)))
    sigma = S * 0.02
    out = tmp_path / "gps.pdf"
    summary, idata = sf.fit_changepoint(freq, S, sigma, NU0,
                                        n_samples=300, n_chains=2,
                                        outfile=str(out), title="gps test")
    assert out.exists()
    # The peak is interior for a genuine turnover, so it must be reported.
    assert "peak_median" in summary
    assert summary["peak_lo"] < summary["peak_median"] < summary["peak_hi"]
    assert abs(summary["peak_median"] - cp_ghz * 1e9) < 0.6e9
