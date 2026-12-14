"""
changepoint_j1939.py — Fit a spectral break (changepoint) to the J1939-6342
calibrator spectrum and produce a publication-ready plot, using the specfit
changepoint model.

Usage:
    python changepoint_j1939.py

Requires: specfit, pymc, matplotlib. Writes changepoint_j1939.pdf.
"""
import os

import numpy as np

import specfit as sf

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NU0 = 1.0e9

# Data from J.E. Reynolds for J1939-6342: (freq_GHz, flux_Jy, delta_flux_Jy).
original_data = np.array(
    [[0.408,  6.24, 0.312],
     [0.843, 13.65, 0.6825],
     [1.38, 14.96, 0.748],
     [1.413, 14.87, 0.7435],
     [1.612, 14.47, 0.7235],
     [1.66, 14.06, 0.703],
     [1.665, 14.21, 0.7105],
     [2.295, 11.95, 0.5975],
     [2.378, 11.75, 0.5875],
     [4.8, 5.81, 0.2905],
     [4.8, 5.76, 0.288],
     [4.835, 5.72, 0.286],
     [4.85, 5.74, 0.287],
     [8.415, 2.99, 0.1495],
     [8.42, 2.97, 0.1485],
     [8.64, 2.81, 0.1405]])

freq_ghz, mu, sigma = original_data.T
freq = freq_ghz * 1e9


def main():
    # Fit one changepoint and write the plot in one call. (The __main__ guard
    # is required: pymc multi-chain sampling uses a forkserver that re-imports
    # this module, so the fit must not run at import time.)
    summary, idata = sf.fit_changepoint(
        freq, mu, sigma, NU0,
        n_samples=2000, n_chains=4, n_changepoints=1,
        target_accept=0.95,
        outfile="changepoint_j1939.pdf",
        title="J1939-6342: GPS turnover",
    )

    print("Break frequency (GHz):", summary["cp_median"] / 1e9)
    print("68% CI (GHz):", summary["cp_lo"] / 1e9, summary["cp_hi"] / 1e9)
    print("Spectral-index change:", summary["c_median"])
    print("Transition width:", summary["w_median"])

    # J1939-6342 is a gigahertz-peaked-spectrum (GPS) source: its spectrum rises
    # to a peak and then falls. Locate the peak of the posterior spectrum.
    x = np.linspace(np.log(freq.min() / NU0), np.log(freq.max() / NU0), 2000)
    peak = sf.changepoint_peak(idata, x, nu0=NU0)
    print("Peak frequency (GHz):", peak["peak_median"] / 1e9)
    print("Peak 68% CI (GHz):", peak["peak_lo"] / 1e9, peak["peak_hi"] / 1e9)
    print("Peak flux (Jy):", peak["peak_flux_median"])
    print("Wrote changepoint_j1939.pdf")


if __name__ == "__main__":
    main()