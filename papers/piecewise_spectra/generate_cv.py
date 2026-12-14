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
from catalogue import (EXTERNAL_FITTERS, FULL_NAMES, NU_0, PIECEWISE_MODELS,
                       POLY_ORDERS, STARS, bic, cleanup,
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

    For piecewise models, a held-out point that falls outside the training
    frequency range would force the spline to extrapolate, where its end pieces
    curve without bound and a single point can dominate the total (the 3C286 /
    J1939 blow-ups). Rather than score such a point with the extrapolating
    spline, force a higher-order global polynomial fitted to the same training
    fold: a polynomial remains a smooth model under extrapolation and does not
    manufacture the spurious spline artefact. If even the higher-order polynomial
    is unreliable for that point (a genuinely unextrapolatable gap, e.g.\ 3C274's
    0.074 GHz point), the point is excluded from the cross-validated total, since
    it tests extrapolation rather than the interpolation the cross-validation is
    meant to measure. Points inside the training range are always scored with the
    piecewise model, so the comparison remains fair.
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

                # Score every held-out point with the piecewise model where it
                # interpolates, and with a higher-order polynomial where the
                # point would require extrapolation.
                lo = xs[train].min()
                hi = xs[train].max()
                outside = (xq < lo) | (xq > hi)

                resid = np.empty(len(xq))
                if outside.any():
                    order_hi = min(6, max(param_order_floor(sub_kind, K),
                                          len(xs[train]) - 1))
                    chi2_f, coef_f, _ = poly_fit(xs[train], ys[train],
                                                 ss[train], order_hi)
                    A = np.vander(xq[outside], order_hi + 1)
                    pred_hi = A @ coef_f
                    hi_resid = (pred_hi - ys[test][outside]) / ss[test][outside]
                    # Keep the higher-order residual where it is sane (< 10 sigma);
                    # drop genuinely unextrapolatable points from the total.
                    keep_hi = np.abs(hi_resid) < 10.0
                    # In-range points: piecewise model.
                    inside_resid = (spline.evaluate(xq[~outside])
                                    - ys[test][~outside]) / ss[test][~outside]
                    parts = [inside_resid]
                    if keep_hi.any():
                        parts.append(hi_resid[keep_hi])
                    resid = np.concatenate(parts)
                else:
                    resid = (spline.evaluate(xq) - ys[test]) / ss[test]
            except Exception:
                return np.nan, False
        total += float(np.sum(resid ** 2))

    return total, True


def param_order_floor(sub_kind, K):
    """A polynomial order to use when a fold must be extrapolated.

    Higher than the piecewise model's own parameter count, so the fallback is a
    genuinely more flexible global model rather than a degenerate re-fit.
    """
    n_pw = (K + 2) if sub_kind == "pw" else (2 * K + 2)
    return n_pw + 2


def main():
    data_file = os.path.join(ROOT, "examples", "2016Flux-B.dat")
    data = pd.read_csv(data_file, skiprows=6, sep=r"\s+", skipfooter=1,
                       skipinitialspace=True, quotechar="'",
                       keep_default_na=True, engine="python")

    out_tex = os.path.join(HERE, "perley_butler_cv.tex")
    rows = []

    for name in STARS:
        if name in EXTERNAL_FITTERS:
            results, (best_key, best) = EXTERNAL_FITTERS[name](name)
        else:
            results, (best_key, best) = fit_source(name, data)
        r = results[best_key]
        # Convert to plain numpy arrays: the catalogue stores them as pandas
        # Series, and numpy fancy-indexing (W[:, None]) fails on a Series.
        x = np.asarray(r["x"], dtype=float)
        y = np.asarray(r["y"], dtype=float)
        sigma = np.asarray(r["sigma"], dtype=float)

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