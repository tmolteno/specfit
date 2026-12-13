"""
generate_cv.py — Five-fold cross-validation for the polynomial and piecewise
models, producing Table~\\ref{tab:cv} of piecewise_spectra.tex.

For each source in examples/2016Flux-B.dat the script:

  1. Fits the best polynomial model (lowest BIC over orders 2--6) and the best
     piecewise model (lowest BIC over pw1--pw3, nc1--nc2), as in
     examples/catalogue.py.
  2. Runs five-fold cross-validation: the measurements are split into five
     contiguous folds (after sorting by frequency), each model class is fitted
     to the four training folds, and the chi-squared on the held-out fold is
     accumulated. The chi-squared uses the same log-space uncertainties as the
     catalogue fits.
  3. Writes a LaTeX table to perley_butler_cv.tex.

The fold assignment is deterministic (contiguous in frequency); no randomness
is involved.

Usage:
    python generate_cv.py        # from papers/piecewise_spectra/

Requires: numpy, pandas, and the specfit package (repository root).
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "examples"))

import specfit as sf  # noqa: E402
from catalogue import (EXTERNAL_SOURCES, FULL_NAMES, NU_0, PIECEWISE_MODELS,
                       POLY_ORDERS, STARS, bic, cleanup, fit_j1939,
                       fit_source, piecewise_fit, poly_fit)

N_FOLDS = 5
CV_SEED = 20160101  # fixed seed so the fold assignment is reproducible


def make_folds(n, seed=CV_SEED):
    """Deterministic K-fold assignment using a seeded random shuffle.

    Shuffling (rather than contiguous frequency blocks) makes every held-out
    point an interpolation between training points, which avoids the edge
    extrapolation that makes high-order polynomials blow up on contiguous
    folds. Returns a list of boolean masks over the sorted-by-x index.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    fold_of = np.empty(n, dtype=int)
    # assign the shuffled indices to folds in round-robin order
    fold_of[idx] = np.arange(n) % N_FOLDS
    return [(fold_of == f) for f in range(N_FOLDS)]


def cv_chi2(x, y, sigma, kind, param):
    """Accumulated held-out chi-squared over all folds.

    kind: "poly" (param = order) or "piecewise" (param = (kind, K)).
    Returns (cv_chi2, fitted_ok).
    """
    total = 0.0
    n = len(x)
    order = np.argsort(x, kind="stable")
    xs, ys, ss = x[order], y[order], sigma[order]
    n_sorted = len(xs)

    for fold in make_folds(n_sorted):
        train = ~fold
        test = fold
        if test.sum() == 0:
            continue
        if kind == "poly":
            try:
                chi2, coef, k = poly_fit(xs[train], ys[train], ss[train],
                                         param)
                A = np.vander(xs[test], param + 1)
                resid = (A @ coef - ys[test]) / ss[test]
            except Exception:
                return np.nan, False
        else:
            sub_kind, K = param
            try:
                chi2, coef, knots, k = piecewise_fit(xs[train], ys[train],
                                                     ss[train], sub_kind, K)
                xq = xs[test]
                spline = sf.NaturalCubicSpline(
                    [xs[train].min(), xs[train].max()],
                    n_interior_knots=K,
                    degree=1 if sub_kind == "pw" else 3)
                spline._knot_x = np.concatenate(
                    [[xs[train].min()], np.log(np.asarray(knots)),
                     [xs[train].max()]])
                spline._coef = coef
                resid = (spline.evaluate(xq) - ys[test]) / ss[test]
            except Exception:
                return np.nan, False
        total += float(np.sum(resid ** 2))

    return total, True


def main():
    data_file = os.path.join(ROOT, "examples", "2016Flux-B.dat")
    data = pd.read_csv(data_file, skiprows=6, sep=r"\s+", skipfooter=1,
                       skipinitialspace=True, quotechar="'",
                       keep_default_na=True, engine="python")

    out_tex = os.path.join(HERE, "perley_butler_cv.tex")
    rows = []

    for name in STARS:
        if name in EXTERNAL_SOURCES:
            results, (best_key, best) = fit_j1939(name)
        else:
            results, (best_key, best) = fit_source(name, data)
        r = results[best_key]
        x, y, sigma = r["x"], r["y"], r["sigma"]

        # Best polynomial model.
        poly_keys = [k for k in results if k.startswith("poly")]
        best_poly = min(poly_keys, key=lambda k: results[k]["BIC"])
        best_order = results[best_poly]["order"]

        # Best piecewise model.
        pw_keys = [k for k in results if k.startswith(("pw", "nc"))]
        best_pw = min(pw_keys, key=lambda k: results[k]["BIC"])
        pw_kind = "pw" if best_pw.startswith("pw") else "nc"
        pw_K = results[best_pw]["K"]

        cv_poly, ok1 = cv_chi2(x, y, sigma, "poly", best_order)
        cv_pw, ok2 = cv_chi2(x, y, sigma, "piecewise", (pw_kind, pw_K))

        rows.append({
            "name": name,
            "poly": f"N={best_order}",
            "cv_poly": cv_poly,
            "pw": best_pw.upper(),
            "cv_pw": cv_pw,
        })
        print(f"{name}: poly N={best_order} cv={cv_poly:.1f} | "
              f"{best_pw} cv={cv_pw:.1f}")

    with open(out_tex, "w") as f:
        print("\\begin{table*}", file=f)
        print("  \\caption{Five-fold cross-validated $\\chi^2$ (summed over "
              "held-out points) for the best polynomial and best piecewise "
              "model of each source. Negative $\\Delta$ favours the piecewise "
              "model. The fold assignment is a seeded random shuffle "
              "(reproducible); see generate\\_cv.py.}", file=f)
        print("  \\label{tab:cv}", file=f)
        print("\\resizebox{\\textwidth}{!}{%", file=f)
        print("\\begin{tabular}{l|c|c|c|c|c}", file=f)
        print("    Source & Best polynomial & CV$\\chi^2_{\\mathrm{poly}}$ "
              "& Best piecewise & CV$\\chi^2_{\\mathrm{pw}}$ "
              "& $\\Delta$ \\\\", file=f)
        print("    \\hline", file=f)
        for row in rows:
            delta = row["cv_pw"] - row["cv_poly"]
            sign = "+" if delta >= 0 else "$-$"
            label = FULL_NAMES[row["name"]][0]
            print(f"{label} & {row['poly']} & {row['cv_poly']:.0f} "
                  f"& {row['pw']} & {row['cv_pw']:.0f} "
                  f"& {sign}{abs(delta):.0f} \\\\", file=f)
        print("\\end{tabular}", file=f)
        print("}", file=f)
        print("\\end{table*}", file=f)

    print(f"\nCross-validation table written to {out_tex}")


if __name__ == "__main__":
    main()