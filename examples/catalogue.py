"""
catalogue.py — Build a full Perley–Butler calibrator catalogue using the
piecewise polynomial (spline) models from specfit, alongside the polynomial
models.

For each of the 20 calibrator sources in examples/2016Flux-B.dat this script:

  1. Fits polynomial models of orders 2--6 (weighted least squares, as in
     examples/perley_butler_process.py).
  2. Fits piecewise polynomial models: piecewise linear (degree 1) with
     K = 1--3 interior knots, and natural cubic (degree 3) with K = 1--2
     interior knots, using NaturalCubicSpline.regression().
  3. Selects the best model for each source by the Bayesian Information
     Criterion (BIC = chi2 + k*log(n), using the quoted measurement
     uncertainties directly).
  4. Writes:
       - perley_butler_catalogue.hdf5 : mean/sdev/cov/corr for polynomial
         models plus coefficients, knots, chi2 and BIC for every model
         (same group/dataset layout as calibrator_catalogue.hdf5).
       - perley_butler_catalogue.tex  : a LaTeX table of the selected model
         for each source (model type, order/knots, coefficients, chi2, BIC).
       - per-source fit plots in output/ (data + selected model).

Usage:
    python catalogue.py            # from examples/ (needs 2016Flux-B.dat)

Requires: numpy, scipy, h5py, matplotlib, and the specfit package.
"""
import os
import sys

import h5py
import numpy as np
import pandas as pd

# Make the repository root importable whether run from examples/ or papers/.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.isdir(os.path.join(ROOT, "specfit")):
    sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import specfit as sf  # noqa: E402

NU_0 = 1.0e9

STARS = [
    "J0133", "For_A", "3C48", "3C123", "J0444", "3C138", "PicA", "3C144",
    "3C147", "3C196", "3C218", "3C274", "3C286", "3C295", "3C348", "3C353",
    "3C380", "3C405", "3C444", "3C461", "J1939", "J0408",
]

FULL_NAMES = {
    'J0133': ['J0133-3629'],
    'For_A': ['J0322-3712', 'Fornax A'],
    '3C48':  ['J0137+3309', '3C48'],
    '3C123': ['J0437+2940', '3C123'],
    'J0444': ['J0444-2809'],
    '3C138': ['J0521+1638', '3C138'],
    'PicA':  ['J0519-4546', 'Pictor A'],
    '3C144': ['J0534+2200', '3C144', 'Taurus A', 'Crab'],
    '3C147': ['J0542+4951', '3C147'],
    '3C196': ['J0813+4813', '3C196'],
    '3C218': ['J0918-1205', '3C218', 'Hydra A'],
    '3C274': ['J1230+1223', '3C274', 'Virgo A', 'M87'],
    '3C286': ['J1331+3030', '3C286'],
    '3C295': ['J1411+5212', '3C295'],
    '3C348': ['J1651+0459', '3C348', 'Hercules A'],
    '3C353': ['J1720-0058', '3C353'],
    '3C380': ['J1829+4844', '3C380'],
    '3C405': ['J1959+4044', '3C405', 'Cygnus A'],
    '3C444': ['J2214-1701', '3C444'],
    '3C461': ['J2323+5848', '3C461', 'Cassiopeia A'],
    'J1939': ['J1939-6342', '1934-638'],
    'J0408': ['J0408-6545', 'PKS B0407-65', '0407-65'],
}

# Southern-hemisphere calibrators not in the Perley--Butler file. J1939-6342
# (a.k.a. 1934-638) is a primary ATCA flux calibrator whose spectrum is measured
# by Reynolds (1994, ATCA Memo 39.3/040); see examples/SourceOriginal.py. The
# measurements below are (freq_GHz, flux_Jy, percent_uncertainty). The source is
# not in 2016Flux-B.dat, so it is loaded separately by load_j1939().
J1939_MEASUREMENTS = np.array([
    [0.408, 6.24, 5.0],
    [0.843, 13.65, 5.0],
    [1.380, 14.96, 5.0],
    [1.413, 14.87, 5.0],
    [1.612, 14.47, 5.0],
    [1.660, 14.06, 5.0],
    [1.665, 14.21, 5.0],
    [2.295, 11.95, 5.0],
    [2.378, 11.75, 5.0],
    [4.800, 5.81, 5.0],
    [4.800, 5.76, 5.0],
    [4.835, 5.72, 5.0],
    [4.850, 5.74, 5.0],
    [8.415, 2.99, 5.0],
    [8.420, 2.97, 5.0],
    [8.640, 2.81, 5.0],
])

# J0408-6545 (PKS B0407-65) is the MeerKAT bandpass calibrator. Its spectrum is
# not a set of independent point measurements but the published MeerKAT/SDP
# spectral model
#     log10(S/Jy) = a + b*x + c*x^2 + d*x^3,  x = log10(nu/MHz),
#     a = -0.9790, b = 3.3662, c = -1.1216, d = 0.0861,
# used by the MeerKAT calibration pipeline. The model is validated against two
# independent anchors: 17.11 Jy at 1284 MHz (MIGHTEE quote 17.07 Jy, Heywood et
# al. 2021) and 27.5 Jy at 816 MHz (MeerKAT UHF sky model, 27.4 Jy). The
# measurement grid below samples that model at the MeerKAT L-, S- and C-band
# centres; the 22 GHz point is an extrapolation of the model and carries an
# inflated (10%) uncertainty.
J0408_MODEL_COEFFS = (-0.9790, 3.3662, -1.1216, 0.0861)


def j0408_model_flux(freq_ghz):
    """The published J0408-6545 spectral model in Jy, at frequencies in GHz."""
    a, b, c, d = J0408_MODEL_COEFFS
    x = np.log10(np.asarray(freq_ghz, dtype=float) * 1e3)  # nu in MHz
    return 10.0 ** (a + b * x + c * x ** 2 + d * x ** 3)


J0408_MEASUREMENTS = np.array([
    [0.843, 26.61, 3.0],
    [0.855, 26.24, 3.0],
    [1.284, 17.11, 3.0],
    [1.400, 15.52, 3.0],
    [1.712, 12.29, 3.0],
    [2.295, 8.59, 3.0],
    [2.378, 8.22, 3.0],
    [4.800, 3.23, 3.0],
    [8.415, 1.45, 3.0],
    [8.640, 1.39, 3.0],
    [22.00, 0.35, 10.0],
])

# Sources whose data are not in 2016Flux-B.dat: J1939 from J1939_MEASUREMENTS,
# J0408 from J0408_MEASUREMENTS.
EXTERNAL_SOURCES = {"J1939", "J0408"}

# Polynomial orders fitted for every source.
POLY_ORDERS = [2, 3, 4, 5, 6]

# Piecewise models: (kind, K) with kind "pw" (degree 1) or "nc" (degree 3).
PIECEWISE_MODELS = [("pw", 1), ("pw", 2), ("pw", 3), ("nc", 1), ("nc", 2)]


def cleanup(_S, _sigma, _freq):
    """Drop rows with any NaN in flux, sigma or frequency.

    Filtering only on S would leave rows whose sigma or frequency is NaN, which
    would propagate NaNs into the weighted fits.
    """
    S = np.array(_S, dtype=float)
    sigma = np.array(_sigma, dtype=float)
    freq = np.array(_freq, dtype=float)
    good = np.isfinite(S) & np.isfinite(sigma) & np.isfinite(freq)
    return S[good], sigma[good], freq[good]


def poly_fit(x, y, sigma, order):
    """Weighted least-squares polynomial in log space.

    Returns (chi2, coefficients, n_params).
    """
    A = np.vander(x, order + 1)
    W = 1.0 / sigma
    coef, *_ = np.linalg.lstsq(A * W[:, None], y * W, rcond=None)
    resid = (A @ coef - y) / sigma
    chi2 = float(np.sum(resid ** 2))
    return chi2, coef, order + 1


def piecewise_fit(x, y, sigma, kind, K):
    """Fit a piecewise polynomial model.

    Returns (chi2, coefficients, knots_GHz, n_params).
    """
    degree = 1 if kind == "pw" else 3
    spline = sf.NaturalCubicSpline([x.min(), x.max()],
                                   n_interior_knots=K, degree=degree)
    ret = spline.regression(x, y, y_sigma=sigma)
    chi2 = float(ret["chi2"])
    coef = np.asarray(ret["coef"])
    # Interior knot positions in GHz (knot_x includes the two boundaries).
    knots_ghz = np.exp(np.asarray(ret["knot_x"])[1:-1])
    # Number of free parameters: spline coefficients + knot positions.
    n_params = len(coef) + K
    return chi2, coef, knots_ghz, n_params


def bic(chi2, k, n):
    """Bayesian Information Criterion: BIC = chi2 + k*log(n).

    chi2 uses the quoted measurement uncertainties directly (no rescaling).
    """
    return chi2 + k * np.log(n)


def fit_source(name, data):
    """Fit polynomial and piecewise models for one Perley--Butler source.

    The measurements are read from the 2016Flux-B.dat dataframe ``data``.
    Returns a dict of model results keyed by model name, plus the data.
    """
    mu = data[name]
    err = np.array(data[r"%Err"], dtype=float)
    freq = np.array(data["Freq"], dtype=float) * 1e9
    return fit_measurements(name, mu, err, freq)


def fit_j1939(name):
    """Fit polynomial and piecewise models for J1939-6342 (Reynolds 1994).

    J1939-6342 is a southern-hemisphere primary ATCA calibrator whose spectrum
    is not in the Perley--Butler file; its measurements come from
    J1939_MEASUREMENTS (freq_GHz, flux_Jy, percent_uncertainty).
    """
    freq_ghz, mu, pct = J1939_MEASUREMENTS.T
    freq = np.asarray(freq_ghz, dtype=float) * 1e9
    return fit_measurements(name, np.asarray(mu, dtype=float),
                            np.asarray(pct, dtype=float), freq)


def fit_j0408(name):
    """Fit polynomial and piecewise models for J0408-6545 (MeerKAT SDP model).

    J0408-6545 is the MeerKAT bandpass calibrator; its spectrum comes from
    J0408_MEASUREMENTS (freq_GHz, flux_Jy, percent_uncertainty), sampled from
    the published MeerKAT/SDP spectral model.
    """
    freq_ghz, mu, pct = J0408_MEASUREMENTS.T
    freq = np.asarray(freq_ghz, dtype=float) * 1e9
    return fit_measurements(name, np.asarray(mu, dtype=float),
                            np.asarray(pct, dtype=float), freq)


EXTERNAL_FITTERS = {"J1939": fit_j1939, "J0408": fit_j0408}


def fit_measurements(name, mu, err_pct, freq):
    """Fit polynomial and piecewise models from explicit measurement arrays.

    Parameters
    ----------
    mu : array-like
        Flux densities (Jy).
    err_pct : array-like
        Relative measurement uncertainties in percent.
    freq : array-like
        Frequencies in Hz.

    Returns a dict of model results keyed by model name, plus the data.
    """
    S, sigma_lin, f = cleanup(mu, mu * (err_pct / 100.0), freq)
    x = np.log(f / NU_0)
    y = np.log(S)

    # The fits are performed in log space (x = log nu, y = log S), so the
    # measurement uncertainties must also be in log space. The catalogue
    # quotes a relative error (%Err); propagating it into log space gives
    # sigma_log = log(S + S*rel) - log(S) ~ rel for small rel. Using the
    # linear-space sigma here would understate chi2 by a factor (S*rel/sigma_log)^2.
    rel = sigma_lin / S
    sigma = np.maximum(np.log(S + S * rel) - y, 1e-3)

    results = {}

    # Polynomial models.
    for order in POLY_ORDERS:
        chi2, coef, k = poly_fit(x, y, sigma, order)
        results[f"poly{order}"] = {
            "kind": "polynomial",
            "order": order,
            "chi2": chi2,
            "coef": coef,
            "knots": None,
            "n_params": k,
        }

    # Keep the linear-space measurement errors for plotting: the log-space
    # sigma above is a log-flux uncertainty, which must not be used as a linear
    # flux error bar.
    sigma_lin = S * rel

    # Piecewise models.
    for kind, K in PIECEWISE_MODELS:
        chi2, coef, knots, k = piecewise_fit(x, y, sigma, kind, K)
        results[f"{kind}{K}"] = {
            "kind": "pw" if kind == "pw" else "nc",
            "K": K,
            "chi2": chi2,
            "coef": coef,
            "knots": knots,
            "n_params": k,
        }

    n = len(x)
    for r in results.values():
        r["BIC"] = bic(r["chi2"], r["n_params"], n)
        r["freq"] = f
        r["S"] = S
        r["sigma"] = sigma
        r["sigma_lin"] = sigma_lin
        r["x"] = x
        r["y"] = y

    # Select the best model by BIC.
    best = min(results.items(), key=lambda kv: kv[1]["BIC"])
    return results, best


def write_hdf5(h5file, name, results, best_key):
    """Write per-source model data into the catalogue HDF5 file."""
    grp = h5file.require_group(name)

    # Polynomial posterior summary (as in calibrator_catalogue.hdf5).
    for key, r in results.items():
        if r["kind"] != "polynomial":
            continue
        sub = grp.require_group(key)
        sub.require_dataset("coef", shape=r["coef"].shape,
                            dtype=r["coef"].dtype, data=r["coef"])
        sub.attrs["chi2"] = r["chi2"]
        sub.attrs["BIC"] = r["BIC"]

    # Piecewise models: coefficients + knots.
    for key, r in results.items():
        if r["kind"] == "polynomial":
            continue
        sub = grp.require_group(key)
        sub.require_dataset("coef", shape=r["coef"].shape,
                            dtype=r["coef"].dtype, data=r["coef"])
        if r["knots"] is not None and len(r["knots"]):
            sub.require_dataset("knots", shape=r["knots"].shape,
                                dtype=r["knots"].dtype, data=r["knots"])
        sub.attrs["chi2"] = r["chi2"]
        sub.attrs["BIC"] = r["BIC"]
        sub.attrs["K"] = r["K"]

    grp.attrs["best_model"] = best_key


def plot_source(name, results, best_key, outdir):
    """Plot the data and the selected model for one source."""
    r = results[best_key]
    f = r["freq"]
    S = r["S"]
    sigma_lin = r["sigma_lin"]

    xq = np.log(np.geomspace(f.min(), f.max(), 300) / NU_0)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.errorbar(f / 1e9, S, yerr=sigma_lin, fmt="o", ms=4, color="black",
                label="data", zorder=3)

    if r["kind"] == "polynomial":
        # np.vander coefficients are already in descending-power order, which
        # is the order np.polyval expects; do not reverse them.
        model_flux = np.exp(np.polyval(r["coef"], xq))
        ax.plot(np.exp(xq) * NU_0 / 1e9, model_flux, "-", color="C0",
                label=f"polynomial (order {r['order']})")
    else:
        spline = sf.NaturalCubicSpline([xq.min(), xq.max()],
                                       n_interior_knots=r["K"],
                                       degree=1 if r["kind"] == "pw" else 3)
        # Reconstruct the spline from the stored coefficients and knots.
        spline._knot_x = np.concatenate([[xq.min()], np.log(r["knots"]),
                                         [xq.max()]])
        spline._coef = r["coef"]
        model_flux = np.exp(spline.evaluate(xq))
        ax.plot(np.exp(xq) * NU_0 / 1e9, model_flux, "--", color="C1",
                label=f"{r['kind']}{r['K']}")
        for k in r["knots"]:
            ax.axvline(k, color="grey", ls=":", alpha=0.6)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Flux density (Jy)")
    ax.set_title(f"{FULL_NAMES[name][0]}: {best_key}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, f"{name}_catalogue.pdf"))
    plt.close(fig)


def write_latex_table(outfile, results_by_source, best_by_source):
    """Write the catalogue selection table to a LaTeX file."""
    print("\\begin{table*}", file=outfile)
    print("  \\caption{Best spectral model for each Perley--Butler calibrator "
          "source, selected by BIC. Columns: source; frequency range (GHz); "
          "number of measurements $n$; selected model type; order or knot "
          "positions (GHz); $\\chi^2$; BIC. Polynomial models (poly) use "
          "orders 2--6; piecewise linear (pw) and natural cubic (nc) models "
          "use 1--3 and 1--2 interior knots respectively.}", file=outfile)
    print("  \\label{tab:catalogue}", file=outfile)
    print("\\resizebox{\\textwidth}{!}{%", file=outfile)
    print("\\begin{tabular}{l|c|c|c|c|c|c}", file=outfile)
    print("    Source & Range (GHz) & $n$ & Model & Order/Knots & "
          "$\\chi^2$ & BIC \\\\", file=outfile)
    print("    \\hline", file=outfile)

    for name in STARS:
        r = results_by_source[name][best_by_source[name]]
        f = r["freq"]
        n = len(r["S"])
        if r["kind"] == "polynomial":
            model = "poly"
            detail = str(r["order"])
        elif r["kind"] == "pw":
            model = "pw"
            detail = ", ".join(f"{k:.2f}" for k in r["knots"])
        else:
            model = "nc"
            detail = ", ".join(f"{k:.2f}" for k in r["knots"])
        print(f"{FULL_NAMES[name][0]} & {f.min()/1e9:.2f}--{f.max()/1e9:.2f} "
              f"& {n} & {model} & {detail} & {r['chi2']:.1f} "
              f"& {r['BIC']:.1f} \\\\", file=outfile)

    print("\\end{tabular}", file=outfile)
    print("}", file=outfile)
    print("\\end{table*}", file=outfile)


def main():
    data_file = os.path.join(ROOT, "examples", "2016Flux-B.dat")
    data = pd.read_csv(data_file, skiprows=6, sep=r"\s+", skipfooter=1,
                       skipinitialspace=True, quotechar="'",
                       keep_default_na=True, engine="python")

    outdir = os.path.join(ROOT, "examples", "output")
    hdf5_path = os.path.join(outdir, "perley_butler_catalogue.hdf5")
    tex_path = os.path.join(outdir, "perley_butler_catalogue.tex")

    os.makedirs(outdir, exist_ok=True)

    results_by_source = {}
    best_by_source = {}

    with h5py.File(hdf5_path, "w") as h5file:
        for name in STARS:
            print(f"=== Fitting {name} ===")
            if name in EXTERNAL_FITTERS:
                results, (best_key, best) = EXTERNAL_FITTERS[name](name)
            else:
                results, (best_key, best) = fit_source(name, data)
            results_by_source[name] = results
            best_by_source[name] = best_key
            write_hdf5(h5file, name, results, best_key)
            plot_source(name, results, best_key, outdir)
            print(f"  best model: {best_key}  BIC={best['BIC']:.1f}  "
                  f"chi2={best['chi2']:.1f}")

    with open(tex_path, "w") as outfile:
        write_latex_table(outfile, results_by_source, best_by_source)

    print(f"\nCatalogue written to {hdf5_path}")
    print(f"LaTeX table written to {tex_path}")
    print(f"Fit plots written to {outdir}/")


if __name__ == "__main__":
    main()
