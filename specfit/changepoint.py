"""
Bayesian changepoint models for radio spectra.

A *spectral break* is a frequency at which the spectral index (the local slope
of log S against log nu) changes. Astrophysically, such breaks arise from
synchrotron self-absorption at low frequencies, from the transition to the
optically-thin regime in compact (CSS/GPS) sources, and from radiative ageing
of the relativistic electron population at high frequencies. The piecewise
models of natural_spline.py localise these breaks, but the changepoint model
here puts a prior on them and returns a full posterior, including an estimate
of the break frequency and of the spectral-index change across it.

The model is a smooth broken power law in log space. For one changepoint,

    log S = a + b*log(nu/nu0) + c * w * softplus((log(nu/nu0) - log(cp))/w),

where:
    - a is the log-flux intercept,
    - b is the spectral index below the break,
    - cp is the break frequency (same units as freq),
    - w is the smooth-transition width (in log-frequency units),
    - c is the change in spectral index across the break.

The factor w in front of the softplus term makes the asymptotic change in
spectral index across the break equal to c (rather than c/w). As
x = log(nu/nu0) grows large, the derivative of w*softplus((x-log cp)/w) tends
to 1, so the slope tends to b + c; far below the break it tends to b.

Multiple changepoints are supported by adding one (c_j, w_j, cp_j) triple per
break; the terms are summed.

Example
-------
    import specfit as sf
    summary, idata = sf.fit_changepoint(freq, S, sigma, nu0,
                                        outfile="break.pdf")
    print(summary["cp_median"], summary["c_median"])
"""
import numpy as np
import pymc as pm
import pytensor.tensor as tt

from .posterior_helper import get_stats, spline_run_or_load

RANDOM_SEED = 8927


def get_changepoint_model(name, freq, mu, sigma, nu0, n_changepoints=1,
                          w_sigma=0.1):
    """Build the Bayesian smooth-broken-power-law model.

    Parameters
    ----------
    name : str
        Model key (used for caching / identification).
    freq : array-like
        Measurement frequencies (any consistent unit; nu0 sets the reference).
    mu : array-like
        Measured flux densities (same units as sigma).
    sigma : array-like
        Standard deviation of each measurement (same units as mu).
    nu0 : float
        Reference frequency (the fit is in log(freq/nu0)).
    n_changepoints : int
        Number of spectral breaks to infer (>= 1).
    w_sigma : float
        Prior scale (HalfNormal) for each transition width w_j.

    Returns
    -------
    model : pm.Model
    bounds : (x_min, x_max)
        The log-frequency range of the data, used as the changepoint prior
        support.

    Notes
    -----
    The changepoints are ordered by construction: cp_j is drawn from Uniform
    over the data range and the breaks are sorted in post-processing, so the
    model is exchangeable in the breaks but the summary orders them.
    """
    freq = np.asarray(freq, dtype=float)
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if n_changepoints < 1:
        raise ValueError("n_changepoints must be >= 1")

    x = np.log(freq / nu0)
    y = np.log(mu)
    # sigma is an absolute measurement error; in log space it propagates as
    # sigma / mu (the relative error).
    y_err = sigma / mu

    # The changepoint cp is a frequency (in the same units as freq); its prior
    # support is the data range. log(cp) is used inside the model.
    bounds = (float(freq.min()), float(freq.max()))
    K = int(n_changepoints)

    COORDS = {"changepoint": np.arange(K), "obs": range(len(y))}
    with pm.Model(coords=COORDS) as _model:
        a = pm.Normal("a", 0.0, 5.0)
        b = pm.Normal("b", 0.0, 1.0)
        cp = pm.Uniform("cp", lower=bounds[0], upper=bounds[1],
                        shape=K, dims="changepoint")
        w = pm.HalfNormal("w", sigma=w_sigma, dims="changepoint")
        c = pm.Normal("c", 0.0, 1.0, shape=K, dims="changepoint")

        # x is log(freq/nu0), so the break must be compared on the same
        # dimensionless scale: log(cp/nu0), not log(cp). (cp is a frequency;
        # using log(cp) directly would be off by log(nu0) and the break would
        # never be seen by the likelihood.)
        log_cp = tt.log(cp / nu0)
        logS = a + b * x
        for j in range(K):
            # w * softplus((x - log cp_j)/w): asymptotic slope change c_j.
            logS = logS + c[j] * w[j] * tt.softplus((x - log_cp[j]) / w[j])

        pm.Normal("likelihood", mu=logS, sigma=y_err, observed=y, dims="obs")

    return _model, bounds


def changepoint_inference(name, freq, mu, sigma, nu0, n_samples=2000,
                          n_chains=4, n_changepoints=1, w_sigma=0.1,
                          target_accept=0.95, cache=False):
    """Infer the spectral breaks of a source with the changepoint model.

    Returns
    -------
    idata : az.InferenceData
        Posterior samples (variables a, b, cp, w, c).
    model : pm.Model
    """
    _model, _ = get_changepoint_model(name, freq, mu, sigma, nu0,
                                      n_changepoints=n_changepoints,
                                      w_sigma=w_sigma)
    idata = spline_run_or_load(_model, fname=f"idata_cp_{name}_{n_changepoints}.nc",
                               n_samples=n_samples, n_tune=n_samples,
                               n_chains=n_chains, cache=cache,
                               target_accept=target_accept)
    return idata, _model


def changepoint_curve(idata, x, nu0=1.0e9, n_changepoints=None):
    """Evaluate the posterior-predictive curve on a log-frequency grid.

    Parameters
    ----------
    idata : az.InferenceData
        Posterior from changepoint_inference.
    x : array-like
        Grid of log(freq/nu0) values.
    nu0 : float
        Reference frequency used in the fit (converts cp to the x scale).
    n_changepoints : int, optional
        Number of breaks; inferred from the posterior shape if not given.

    Returns
    -------
    dict with keys:
        median : ndarray (len(x),) posterior median log-flux
        lo, hi : ndarray (len(x),) 16th and 84th percentiles
        samples : ndarray (n_draws, len(x)) full posterior samples
    """
    x = np.asarray(x, dtype=float)
    post = idata.posterior
    a = post["a"].values.reshape(-1)          # (n_draws,)
    b = post["b"].values.reshape(-1)          # (n_draws,)
    cp = post["cp"].values                    # (chain, draw, K) -> (n_draws, K)
    w = post["w"].values
    c = post["c"].values
    cp = cp.reshape(-1, cp.shape[-1])
    w = w.reshape(-1, w.shape[-1])
    c = c.reshape(-1, c.shape[-1])
    if n_changepoints is not None and cp.shape[1] != n_changepoints:
        raise ValueError("n_changepoints does not match the posterior")

    # Clip w away from zero: the HalfNormal posterior can contain tiny values,
    # which would make arg -> inf and softplus -> inf. Physically the break
    # location is what matters; w below ~1e-3 (in log-frequency units) is
    # numerically a hard kink, so floor it there.
    w = np.maximum(w, 1e-3)
    # cp is a frequency; x is log(freq/nu0), so compare on log(cp/nu0).
    log_cp = np.log(cp / nu0)                 # (n_draws, K)
    # smooth term for each break: w * softplus((x - log cp)/w)
    # shape (n_draws, K, len(x))
    arg = (x[None, None, :] - log_cp[:, :, None]) / w[:, :, None]
    smooth = w[:, :, None] * np.logaddexp(0.0, arg)
    # power-law part: (n_draws, len(x))
    logS = a[:, None] + b[:, None] * x[None, :]
    # add the break contributions, summed over the K breaks:
    # (c[:, :, None] * smooth) has shape (n_draws, K, len(x)); summing over
    # the break axis gives (n_draws, len(x)).
    logS = logS + (c[:, :, None] * smooth).sum(axis=1)

    samples = logS
    median = np.median(samples, axis=0)
    lo, hi = np.percentile(samples, [16, 84], axis=0)
    return {"median": median, "lo": lo, "hi": hi, "samples": samples}


def changepoint_peak(idata, x, nu0=1.0e9):
    """Locate the peak (turnover) of the posterior-predictive spectrum.

    For a gigahertz-peaked-spectrum (GPS) source the spectrum rises to a
    maximum and then falls; the break frequency of the changepoint model is
    the turnover. This evaluates the posterior on a grid of log(freq/nu0) and
    returns the frequency of the maximum of the posterior-median spectrum,
    together with a 68% credible interval obtained by taking the argmax of
    each posterior draw.

    Parameters
    ----------
    idata : az.InferenceData
        Posterior from changepoint_inference.
    x : array-like
        Grid of log(freq/nu0) values spanning the data range.
    nu0 : float
        Reference frequency used in the fit (converts the grid back to Hz).

    Returns
    -------
    dict with keys:
        peak_median : float
            Frequency (same units as exp(x)*nu0) of the maximum of the
            posterior-median spectrum.
        peak_lo, peak_hi : float
            16th and 84th percentiles of the per-draw peak frequency.
        peak_flux_median : float
            Posterior-median flux density at the peak.
        nu : ndarray
            The frequency grid (exp(x)*nu0), for plotting.
        median, lo, hi : ndarray
            Posterior-median spectrum and its 68% band on that grid
            (as from changepoint_curve).
    """
    x = np.asarray(x, dtype=float)
    curve = changepoint_curve(idata, x, nu0=nu0)
    nu = np.exp(x) * nu0

    # Per-draw peak frequency: argmax over the grid of each posterior draw.
    # The curve is in log space (log S), so the argmax is unaffected by the
    # transform; the peak frequency is the same in either space.
    peak_idx = np.argmax(curve["samples"], axis=1)
    peak_nu = nu[peak_idx]
    peak_median = float(np.median(peak_nu))

    # Flux at the peak: the posterior-median spectrum (in linear Jy) evaluated
    # at the peak frequency. curve["median"] is log S, so exponentiate it.
    peak_flux = float(np.exp(np.interp(np.log(peak_median / nu0), x,
                                       curve["median"])))

    return {
        "peak_median": peak_median,
        "peak_lo": float(np.percentile(peak_nu, 16)),
        "peak_hi": float(np.percentile(peak_nu, 84)),
        "peak_flux_median": peak_flux,
        "nu": nu,
        "median": curve["median"],
        "lo": curve["lo"],
        "hi": curve["hi"],
    }


def changepoint_summary(idata):
    """Summarise the posterior break frequencies and index changes.

    Returns a dict of 1-D arrays, one entry per changepoint (ordered by the
    posterior median break frequency), with keys:
        cp_median, cp_lo, cp_hi : break frequency (freq units) 16/50/84 pct
        c_median, c_lo, c_hi : spectral-index change across each break
        w_median : transition width (log-frequency units)
    """
    post = idata.posterior
    # cp is a frequency (see get_changepoint_model); no transform needed.
    cp = post["cp"].values.reshape(-1, post["cp"].shape[-1])
    c = post["c"].values.reshape(-1, post["c"].shape[-1])
    w = post["w"].values.reshape(-1, post["w"].shape[-1])

    # Order the breaks by their median position.
    order = np.argsort(np.median(cp, axis=0))
    cp, c, w = cp[:, order], c[:, order], w[:, order]

    return {
        "cp_median": np.median(cp, axis=0),
        "cp_lo": np.percentile(cp, 16, axis=0),
        "cp_hi": np.percentile(cp, 84, axis=0),
        "c_median": np.median(c, axis=0),
        "c_lo": np.percentile(c, 16, axis=0),
        "c_hi": np.percentile(c, 84, axis=0),
        "w_median": np.median(w, axis=0),
    }


def plot_changepoint(idata, freq, mu, sigma, nu0, outfile=None,
                     title=None, n_points=400, summary=None,
                     peak=None, x_ghz=True):
    """Publication-ready plot of a fitted changepoint model.

    Draws the data with error bars, the posterior median spectrum with its 68%
    credible band, marks the inferred break frequency (and its 68% credible
    interval), and optionally the GPS peak frequency.

    The frequency axis is always rendered in GHz: the data, the model curve and
    the break/peak markers are all divided by 1e9 so they share a single
    consistent scale. This avoids the previous behaviour in which the data were
    plotted in Hz while the summary values were in GHz, which left the data off
    by a factor of 1e9.

    Parameters
    ----------
    idata : az.InferenceData
        Posterior from changepoint_inference.
    freq, mu, sigma, nu0 : array-like, float
        The data the model was fitted to. freq and sigma are in the same units
        (Hz or GHz); they are converted to GHz for plotting.
    outfile : str, optional
        If given, save the figure to this path (e.g. "break.pdf").
    title : str, optional
        Plot title.
    n_points : int
        Number of grid points for the posterior curve.
    summary : dict, optional
        Precomputed summary from changepoint_summary (recomputed if None).
        Its values are in the units of freq.
    peak : dict, optional
        Result of changepoint_peak (in the units of freq). If given, the GPS
        peak frequency and its 68% interval are marked on the figure.
    x_ghz : bool, optional
        Deprecated; the axis is always plotted in GHz. Kept for backward
        compatibility and ignored.

    Returns
    -------
    fig, ax : matplotlib objects
    """
    import matplotlib.pyplot as plt

    freq = np.asarray(freq, dtype=float)
    mu = np.asarray(mu, dtype=float)
    x = np.log(freq / nu0)
    x_grid = np.linspace(x.min(), x.max(), n_points)

    curve = changepoint_curve(idata, x_grid, nu0=nu0)
    if summary is None:
        summary = changepoint_summary(idata)

    # Everything is rendered in GHz so data, curve, and markers share one scale.
    # x_grid = log(freq/nu0), so exp(x_grid)*nu0 = freq in Hz; divide by 1e9 for GHz.
    freq_ghz = freq / 1e9
    x_plot_ghz = np.exp(x_grid) * nu0 / 1e9
    cp = summary["cp_median"] / 1e9
    cp_lo = summary["cp_lo"] / 1e9
    cp_hi = summary["cp_hi"] / 1e9
    c_med = summary["c_median"]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.errorbar(freq_ghz, mu, yerr=sigma, fmt="o", ms=4, color="black",
                label="data", zorder=3)
    ax.plot(x_plot_ghz, np.exp(curve["median"]), color="C1",
            label="changepoint model (median)", zorder=4)
    ax.fill_between(x_plot_ghz, np.exp(curve["lo"]), np.exp(curve["hi"]),
                    color="C1", alpha=0.25, label="68% credible band",
                    zorder=2)

    # Draw each break's location as a vertical line at its median, with the 68%
    # credible interval shown as a shaded band spanning [cp_lo, cp_hi]. The band
    # is a filled polygon at the break's flux level so it reads as an interval on
    # the frequency axis, not just a number in the legend.
    # Find a representative flux level for the band: the posterior-median curve
    # value at the break location.
    med_curve = np.exp(curve["median"])
    for j in range(cp.size):
        # Interpolate the median curve at the break frequency (in x units).
        x_at_cp = np.log(cp[j] * 1e9 / nu0)
        y_at_cp = float(np.interp(x_at_cp, x_grid, med_curve))
        # Shaded band: the 68% credible interval of the break location.
        ax.fill_between([cp_lo[j], cp_hi[j]], [y_at_cp * 0.9], [y_at_cp * 1.1],
                        color="C3", alpha=0.35, zorder=3,
                        label=(f"break {j + 1} 68% CI"))
        ax.axvline(cp[j], color="C3", ls="-.", alpha=0.8,
                   label=(f"break {j + 1}: {cp[j]:.2f} GHz "
                          f"[{cp_lo[j]:.2f}, {cp_hi[j]:.2f}], "
                          f"$\\Delta\\alpha$={c_med[j]:+.2f}"))

    if peak is not None:
        pk = peak["peak_median"] / 1e9
        pk_lo = peak["peak_lo"] / 1e9
        pk_hi = peak["peak_hi"] / 1e9
        pk_flux = peak["peak_flux_median"]
        ax.plot(pk, pk_flux, "k*", ms=14, zorder=6,
                label=f"peak {pk:.2f} GHz")
        ax.errorbar([pk], [pk_flux],
                    xerr=[[pk - pk_lo], [pk_hi - pk]],
                    fmt="none", ecolor="k", capsize=3, zorder=5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Flux density")
    if title:
        ax.set_title(title)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()

    if outfile:
        fig.savefig(outfile)
    return fig, ax


def fit_changepoint(freq, mu, sigma, nu0, n_samples=2000, n_chains=4,
                    n_changepoints=1, w_sigma=0.1, target_accept=0.95,
                    outfile=None, title=None, cache=False):
    """Convenience wrapper: fit the changepoint model and plot the result.

    Parameters
    ----------
    freq, mu, sigma, nu0 : array-like, float
        The spectral data (as for changepoint_inference).
    n_samples, n_chains : int
        Sampling settings.
    n_changepoints : int
        Number of spectral breaks to infer.
    w_sigma : float
        Prior scale for the transition widths.
    outfile : str, optional
        Path to write the publication plot (e.g. "break.pdf").
    title : str, optional
        Plot title.
    cache : bool
        If True, cache the posterior to a netCDF file.

    Returns
    -------
    summary : dict
        Posterior summary (see changepoint_summary). Keys include the break
        frequencies and, when a peak is detected, "peak_median", "peak_lo",
        "peak_hi", "peak_flux_median" (in the units of freq).
    idata : az.InferenceData
        Full posterior samples.
    """
    name = title if title else "source"
    freq = np.asarray(freq, dtype=float)
    idata, _ = changepoint_inference(name, freq, mu, sigma, nu0,
                                     n_samples=n_samples, n_chains=n_chains,
                                     n_changepoints=n_changepoints,
                                     w_sigma=w_sigma, target_accept=target_accept,
                                     cache=cache)
    summary = changepoint_summary(idata)

    # Locate the GPS peak (turnover) of the posterior spectrum on a grid
    # spanning the data. The peak is only meaningful when the spectrum actually
    # turns over (a maximum strictly inside the data range); otherwise the peak
    # sits at a grid edge and is not reported.
    x_grid = np.linspace(np.log(freq.min() / nu0), np.log(freq.max() / nu0),
                         2000)
    peak = changepoint_peak(idata, x_grid, nu0=nu0)
    peak_idx = np.argmax(np.exp(peak["median"]))
    interior = 0 < peak_idx < len(x_grid) - 1
    if interior:
        summary["peak_median"] = peak["peak_median"]
        summary["peak_lo"] = peak["peak_lo"]
        summary["peak_hi"] = peak["peak_hi"]
        summary["peak_flux_median"] = peak["peak_flux_median"]

    # Plot in GHz so the data, curve and markers share one consistent scale.
    plot_changepoint(idata, freq, mu, sigma, nu0, outfile=outfile,
                     title=title, summary=summary, peak=peak if interior else None)
    return summary, idata