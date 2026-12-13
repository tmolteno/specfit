import numpy as np
import scipy.interpolate as si

"""
    Natural Spline Fitting

    Author Tim Molteno tim@elec.ac.nz (c) 2024

    This code performs a spline regression to fit a spline to some data. The spline is natural 
    in that the second derivative on the boundary is zero. The position of the interior knots is
    a parameter in this code. 

    The implementation is numeric (no symbolic algebra): the natural cubic spline
    space with boundary knots [x_0, x_1] and interior knots t is spanned by the
    B-spline basis on the repeated-endpoint knot vector, restricted to the
    subspace where the second derivative vanishes at both boundaries. Given
    fixed knots, the coefficients are obtained by weighted least squares; the
    knot positions are then optimised by Nelder-Mead over the profiled
    chi-squared. Degrees 1, 2 and 3 are all supported and produce continuous
    fits.
"""

RANDOM_SEED = 123


def natural_spline_basis(x, knots, degree=3):
    """
    Design matrix for the natural spline space on [knots[0], knots[-1]] with
    the interior knots knots[1:-1].

    The columns are an orthonormal basis of the space of degree-`degree`
    splines that are C^(degree-1) continuous at the interior knots and have
    vanishing derivatives of order >= 2 at the boundary knots (the "natural"
    boundary conditions). For degree 3 this is the usual natural cubic spline
    space, of dimension K + 2 where K is the number of interior knots.

    Parameters
    ----------
    x : array-like
        Evaluation points.
    knots : array-like
        Knot positions, strictly increasing, starting and ending at the
        boundary knots (knots[0] and knots[-1]).
    degree : int
        Spline degree (1, 2 or 3).

    Returns
    -------
    B : ndarray, shape (len(x), n_free)
        Design matrix; n_free = degree + 1 + (len(knots) - 2) for the natural
        space (the boundary conditions remove `degree - 1` degrees of freedom
        from the full spline space).
    """
    x = np.asarray(x, dtype=float)
    knots = np.asarray(knots, dtype=float)
    if knots.ndim != 1 or knots.size < 2:
        raise ValueError("knots must be a 1-D sequence with at least 2 entries")
    if np.any(np.diff(knots) <= 0):
        raise ValueError("knots must be strictly increasing")

    degree = int(degree)
    if degree < 1 or degree > 3:
        raise ValueError("degree must be 1, 2 or 3")

    a, b = knots[0], knots[-1]
    interior = knots[1:-1]

    # Full B-spline basis on the repeated-endpoint knot vector. The endpoints
    # are repeated degree+1 times so that the basis is well defined at the
    # boundary (scipy requires len(t) >= 2*degree + 2).
    t_full = np.concatenate([[a] * (degree + 1), interior, [b] * (degree + 1)])
    n_basis = len(t_full) - degree - 1

    cols = []
    for j in range(n_basis):
        c = np.zeros(n_basis)
        c[j] = 1.0
        cols.append(si.BSpline(t_full, c, degree, extrapolate=True)(x))
    B_full = np.column_stack(cols)

    # Natural boundary conditions: the second derivative vanishes at both
    # boundary knots (f''(a) = f''(b) = 0). This is the defining property of a
    # natural spline and is only meaningful for degree 3 (the natural cubic
    # spline); for degree 3 it removes exactly 2 degrees of freedom, leaving
    # K + 2 free parameters where K is the number of interior knots. For lower
    # degrees the second derivative is constant or zero, so the constraint
    # would be degenerate; the full C^(degree-1) spline space is used instead.
    if degree == 3:
        def deriv_at(c, at, order):
            return si.BSpline(t_full, c, degree, extrapolate=True).derivative(order)(at)

        rows = []
        for at in (a, b):
            rows.append(np.array([deriv_at(np.eye(n_basis)[j], at, 2)
                                  for j in range(n_basis)]))
        M = np.vstack(rows)  # (2, n_basis)

        # The natural space is the null space of M in coefficient space.
        from scipy.linalg import null_space
        N = null_space(M)
        if N.shape[1] == 0:
            raise ValueError("degenerate natural spline space (no free parameters)")
        return B_full @ N

    return B_full


def weighted_least_squares(x, y, sigma, knots, degree=3):
    """
    Weighted least-squares fit of a natural spline to (x, y) with fixed knots.

    Parameters
    ----------
    x, y : array-like
        Data points.
    sigma : array-like or float
        Standard deviation of each measurement (weight 1/sigma^2).
    knots : array-like
        Knot positions including the two boundary knots.
    degree : int
        Spline degree.

    Returns
    -------
    coef : ndarray
        Coefficients in the natural_spline_basis basis.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sigma = np.asarray(sigma, dtype=float) * np.ones_like(x)

    B = natural_spline_basis(x, knots, degree=degree)
    w = 1.0 / sigma
    Aw = B * w[:, None]
    yw = y * w

    coef, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    return coef


def _chi2_fixed_knots(x, y, sigma, knots, degree):
    """Profiled chi-squared for fixed knot positions."""
    if np.any(np.diff(knots) <= 1e-12):
        return 1e12
    try:
        coef = weighted_least_squares(x, y, sigma, knots, degree=degree)
    except (ValueError, np.linalg.LinAlgError):
        return 1e12
    B = natural_spline_basis(x, knots, degree=degree)
    y_fit = B @ coef
    residual = (y_fit - y) / sigma
    return float(np.sum(residual ** 2))


def _fit_knots(x, y, sigma, degree, n_interior_knots, interval=None,
               n_starts=8, seed=RANDOM_SEED):
    """
    Optimise interior knot positions by multistart Nelder-Mead over the
    profiled chi-squared.

    The boundary knots are the interval bounds (the interval passed to the
    NaturalCubicSpline constructor), not the data range, so the fitted spline
    is defined on the requested interval. Returns (knot_x, chi2, success,
    nfev).
    """
    from scipy.optimize import minimize

    rng = np.random.default_rng(seed)
    if interval is None:
        lo, hi = float(x[0]), float(x[-1])
    else:
        lo, hi = float(interval[0]), float(interval[1])
    # keep knots a small margin inside the interval so the basis stays
    # well conditioned and the bounds are respected by construction
    margin = 1e-3 * (hi - lo)
    bounds = [(lo + margin, hi - margin)] * n_interior_knots

    best_chi2 = np.inf
    best_knots = None
    all_success = True
    total_nfev = 0

    for _ in range(n_starts):
        k0 = np.sort(rng.uniform(lo + margin, hi - margin, n_interior_knots))

        def objective(kp):
            kp = np.sort(np.clip(kp, lo + margin, hi - margin))
            knot_x = np.concatenate([[lo], kp, [hi]])
            return _chi2_fixed_knots(x, y, sigma, knot_x, degree)

        result = minimize(objective, k0, method="Nelder-Mead",
                          bounds=bounds,
                          options={"xatol": 1e-7, "fatol": 1e-7,
                                   "maxfev": 2000})
        total_nfev += int(result.nfev)
        all_success = all_success and bool(result.success)
        if result.fun < best_chi2:
            best_chi2 = float(result.fun)
            best_knots = np.sort(np.clip(result.x, lo + margin, hi - margin))

    knot_x = np.concatenate([[lo], best_knots, [hi]])
    return knot_x, best_chi2, all_success, total_nfev


class NaturalCubicSpline:
    """
    A natural spline of the given degree that can be evaluated using numpy,
    with unknown knot positions.

    The fit is obtained by weighted least squares: the spline coefficients are
    profiled out (solved exactly for fixed knots) and the knot positions are
    optimised by Nelder-Mead over the profiled chi-squared. Degrees 1, 2 and
    3 are supported; all produce continuous fits.
    """

    def __init__(self, interval, n_interior_knots, degree=3):
        self.x_0, self.x_1 = float(interval[0]), float(interval[1])
        if self.x_1 <= self.x_0:
            raise ValueError("interval must satisfy x_0 < x_1")
        self.n_interior_knots = int(n_interior_knots)
        if self.n_interior_knots < 0:
            raise ValueError("n_interior_knots must be >= 0")
        self.degree = int(degree)
        if self.degree < 1 or self.degree > 3:
            raise ValueError("degree must be 1, 2 or 3")

        # Number of free spline coefficients in the natural space, which must
        # match natural_spline_basis(). The natural boundary conditions remove
        # 2 degrees of freedom from the cubic space (K + 2); degrees 1 and 2
        # have no such constraint and keep the full spline space.
        if self.degree == 3:
            self.n_coeff = self.n_interior_knots + 2
        elif self.degree == 2:
            self.n_coeff = self.n_interior_knots + 3
        else:
            self.n_coeff = self.n_interior_knots + 2
        # Total free parameters: coefficients plus interior knot positions.
        self.n_param = self.n_coeff + self.n_interior_knots

        # Filled in by regression():
        self._knot_x = None
        self._coef = None
        self._last = None

    def get_expr(self):
        """
        Backwards-compatible accessor. Returns a function that evaluates the
        fitted spline. It must be called after regression().
        """
        if self._knot_x is None or self._coef is None:
            raise RuntimeError("call regression() before get_expr()")

        def evaluate(x, **kwargs):
            # tolerate the old keyword style (k_0=..., y_0=...) by ignoring it
            return self.evaluate(x)

        return evaluate

    def evaluate(self, x):
        """Evaluate the fitted natural spline at x."""
        if self._knot_x is None or self._coef is None:
            raise RuntimeError("call regression() before evaluate()")
        B = natural_spline_basis(np.asarray(x, dtype=float), self._knot_x,
                                 degree=self.degree)
        return B @ self._coef

    def regression(self, x_data, y_data, y_sigma):
        """
        Calculate the best-fit natural spline to match the data in a weighted
        least-squares sense.

        Parameters
        ----------
        x_data : array-like
            Independent variable (e.g. log frequency).
        y_data : array-like
            Dependent variable (e.g. log flux).
        y_sigma : array-like or float
            Standard deviation of each measurement.

        Returns
        -------
        dict
            interior_knots : list of fitted interior knot positions
            interval : [x_0, x_1]
            degree : the spline degree
            knot_x : all knots including boundaries
            knot_y : spline values at the knots
            y_fit : fitted values at x_data
            chi2 : weighted chi-squared of the fit
            success : whether the optimiser converged
            nfev : number of objective evaluations
        """
        x = np.asarray(x_data, dtype=float)
        y = np.asarray(y_data, dtype=float)
        sigma = np.asarray(y_sigma, dtype=float) * np.ones_like(x)

        # sort by x so that duplicate/unordered input is handled
        order = np.argsort(x, kind="stable")
        x, y, sigma = x[order], y[order], sigma[order]

        if self.n_interior_knots == 0:
            # no free knots: boundary knots only, single interval
            knot_x = np.array([self.x_0, self.x_1])
            chi2 = _chi2_fixed_knots(x, y, sigma, knot_x, self.degree)
            coef = weighted_least_squares(x, y, sigma, knot_x, degree=self.degree)
            success = True
            nfev = 0
        else:
            knot_x, chi2, success, nfev = _fit_knots(
                x, y, sigma, self.degree, self.n_interior_knots,
                interval=(self.x_0, self.x_1))
            coef = weighted_least_squares(x, y, sigma, knot_x, degree=self.degree)

        self._knot_x = knot_x
        self._coef = coef
        y_fit = natural_spline_basis(x, knot_x, degree=self.degree) @ coef

        # spline values at the knots (for backwards compatibility)
        knot_y = natural_spline_basis(knot_x, knot_x, degree=self.degree) @ coef

        self._last = {
            "interior_knots": knot_x[1:-1].tolist(),
            "interval": [self.x_0, self.x_1],
            "degree": self.degree,
            "knot_x": knot_x.tolist(),
            "knot_y": knot_y.tolist(),
            "y_fit": y_fit,
            "chi2": chi2,
            "success": success,
            "nfev": nfev,
            "coef": coef.tolist(),
        }
        return self._last


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    spline = NaturalCubicSpline([-1, 3], n_interior_knots=1, degree=3)

    x = np.linspace(-1, 3, 40)
    y = np.sin(x) + np.random.default_rng(0).normal(0, 0.05, len(x))

    ret = spline.regression(x, y, y_sigma=0.05)
    print(ret["chi2"], ret["interior_knots"])

    plt.plot(x, y, ".", label="data")
    x_curve = np.linspace(-1, 3, 200)
    plt.plot(x_curve, spline.evaluate(x_curve), label="spline regression")
    plt.legend()
    plt.show()
