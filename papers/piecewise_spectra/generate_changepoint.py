"""
generate_changepoint.py — Regenerate the Bayesian changepoint figure
(fig_changepoint.pdf) used in piecewise_spectra.tex.

Fits a piecewise linear model with a smooth ramp of width w around a
changepoint frequency to J0133-3629, and shows the posterior for the
changepoint alongside the least-squares knot.

Data: examples/2016Flux-B.dat. Requires specfit, pymc, and matplotlib.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import specfit as sf  # noqa: E402
import pymc as pm  # noqa: E402
import arviz as az  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytensor.tensor as tt  # noqa: E402

NU0 = 1.0e9
NAME = "J0133"


def load_source(name):
    """Parse examples/2016Flux-B.dat and return (freq_GHz, S_Jy, rel_err)."""
    path = os.path.join(ROOT, "examples", "2016Flux-B.dat")
    with open(path) as f:
        lines = [ln for ln in f if ln.strip() and not ln.startswith("#")]
    # Skip the comment lines; the header row starts with 'Freq'.
    header_idx = next(i for i, ln in enumerate(lines) if ln.startswith("Freq"))
    header = lines[header_idx].split()
    src_names = header[1:21]
    idx = src_names.index(name)
    lines = lines[header_idx + 1:]

    freq, S, rel = [], [], []
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) < 22:
            continue
        try:
            f_ = float(parts[0])
            s_ = float(parts[1 + idx])
            r_ = float(parts[21]) / 100.0
        except ValueError:
            continue
        if np.isfinite(s_) and s_ > 0:
            freq.append(f_)
            S.append(s_)
            rel.append(r_)
    return np.array(freq), np.array(S), np.array(rel)


def main():
    freq, S, rel = load_source(NAME)
    x = np.log(freq * 1e9 / NU0)
    y = np.log(S)
    sigma = np.maximum(np.log(S + S * rel) - y, 1e-3)

    # Least-squares piecewise linear fit (one knot).
    spline = sf.NaturalCubicSpline([x.min(), x.max()], n_interior_knots=1, degree=1)
    ret = spline.regression(x, y, y_sigma=sigma)
    # Interior knot only (knot_x[0] and knot_x[-1] are the range boundaries).
    knot_ghz = float(np.exp(np.asarray(ret["knot_x"])[1:-1])[0])
    xq = np.linspace(x.min(), x.max(), 400)
    ls_fit = spline.evaluate(xq)

    # Bayesian changepoint model: a broken power law with a smooth transition.
    # log S = a + b*log(nu) + c*softplus((log(nu) - log(cp))/w)
    # where the softplus term produces a slope change of c across the break at
    # cp. The smooth transition avoids the divergences of a hard sign() kink.
    norm_f = freq  # GHz
    log_nu = np.log(norm_f)
    with pm.Model() as m:
        cp = pm.Uniform("cp", lower=norm_f.min(), upper=norm_f.max())
        w = pm.HalfNormal("w", sigma=0.1)
        a = pm.Normal("a", 0.0, 5.0)
        b = pm.Normal("b", 0.0, 1.0)
        c = pm.Normal("c", 0.0, 1.0)
        smooth = tt.softplus((log_nu - np.log(cp)) / w)
        logS = a + b * log_nu + c * smooth
        pm.Normal("obs", mu=logS, sigma=sigma, observed=y)
        idata = pm.sample(
            draws=2000, tune=2000, chains=4,
            progressbar=False, target_accept=0.95,
        )

    cp_samples = idata.posterior["cp"].values.flatten()
    cp_mean = float(np.mean(cp_samples))
    cp_ci = np.percentile(cp_samples, [16, 84])

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.errorbar(
        freq, S, yerr=S * rel, fmt="o", ms=4, color="black",
        label="data", zorder=3,
    )
    ax.plot(np.exp(xq), np.exp(ls_fit), "--", color="C0",
            label="piecewise linear (least squares)")
    # Posterior median curve for the changepoint model.
    posterior_mean = np.mean(idata.posterior["obs"].values, axis=1) if "obs" in idata.posterior else None
    ax.axvline(knot_ghz, color="C0", ls=":", alpha=0.6,
               label=f"LS knot {knot_ghz:.2f} GHz")
    ax.axvline(cp_mean, color="C1", ls="-.",
               label=f"Bayesian break {cp_mean:.2f} GHz")
    ax.fill_betweenx(
        ax.get_ylim(), cp_ci[0], cp_ci[1], color="C1", alpha=0.2,
        label=f"68% CI [{cp_ci[0]:.2f}, {cp_ci[1]:.2f}] GHz",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Flux density (Jy)")
    ax.set_title(f"{NAME}: spectral break")
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()

    out = os.path.join(HERE, "fig_changepoint.pdf")
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
