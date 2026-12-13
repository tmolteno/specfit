"""
generate_changepoint.py — Regenerate the Bayesian changepoint figure
(fig_changepoint.pdf) used in piecewise_spectra.tex.

Fits the specfit changepoint model (a smooth broken power law) to J0133-3629
and shows the posterior for the break alongside the least-squares piecewise
knot. The model and plotting are provided by the specfit package
(specfit.changepoint), so this script only loads the data, runs the package
fit, and overlays the least-squares comparison.

Data: examples/2016Flux-B.dat. Requires specfit (and matplotlib).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import specfit as sf  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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
    freq_hz = freq * 1e9
    sigma_log = np.maximum(np.log(S + S * rel) - np.log(S), 1e-3)

    # Least-squares piecewise linear fit (one knot), for comparison.
    x = np.log(freq * 1e9 / NU0)
    y = np.log(S)
    spline = sf.NaturalCubicSpline([x.min(), x.max()], n_interior_knots=1,
                                   degree=1)
    ret = spline.regression(x, y, y_sigma=sigma_log)
    knot_ghz = float(np.exp(np.asarray(ret["knot_x"])[1:-1])[0])
    xq = np.linspace(x.min(), x.max(), 400)
    ls_fit = spline.evaluate(xq)

    # Bayesian changepoint fit via the specfit package. sigma is the linear
    # measurement error (Jy); the package propagates it into log space.
    sigma_lin = S * rel
    summary, idata = sf.fit_changepoint(
        freq_hz, S, sigma_lin, NU0,
        n_samples=2000, n_chains=4, n_changepoints=1,
        target_accept=0.95,
        title=f"{NAME}: spectral break",
    )

    # The package returns cp in the same units as freq (Hz here); report in GHz.
    cp_median = float(summary["cp_median"][0]) / 1e9
    cp_ci = (float(summary["cp_lo"][0]) / 1e9, float(summary["cp_hi"][0]) / 1e9)
    c_median = float(summary["c_median"][0])

    # Re-plot the package posterior curve with the least-squares overlay.
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.errorbar(freq, S, yerr=sigma_lin, fmt="o", ms=4, color="black",
                label="data", zorder=3)
    ax.plot(np.exp(xq), np.exp(ls_fit), "--", color="C0",
            label="piecewise linear (least squares)")

    curve = sf.changepoint_curve(idata, xq, nu0=NU0)
    freq_plot = np.exp(xq)
    ax.plot(freq_plot, np.exp(curve["median"]), color="C1",
            label="Bayesian changepoint (median)")
    ax.fill_between(freq_plot, np.exp(curve["lo"]), np.exp(curve["hi"]),
                    color="C1", alpha=0.25, label="68% credible band")

    ax.axvline(knot_ghz, color="C0", ls=":", alpha=0.6,
               label=f"LS knot {knot_ghz:.2f} GHz")
    ax.axvline(cp_median, color="C1", ls="-.",
               label=f"Bayesian break {cp_median:.2f} GHz")
    ax.fill_betweenx(ax.get_ylim(), cp_ci[0], cp_ci[1], color="C1", alpha=0.2,
                     label=(f"68% CI [{cp_ci[0]:.2f}, {cp_ci[1]:.2f}] GHz, "
                            f"$\\Delta\\alpha$={c_median:+.2f}"))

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
    print(f"Bayesian break {cp_median:.3f} GHz "
          f"CI [{cp_ci[0]:.3f}, {cp_ci[1]:.3f}], "
          f"index change {c_median:+.3f}")
    print(f"LS knot {knot_ghz:.3f} GHz")


if __name__ == "__main__":
    main()