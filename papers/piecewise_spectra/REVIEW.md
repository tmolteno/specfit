# Review of the piecewise spectral models and paper

## Overall assessment

The fixed-knot spline mathematics and the catalogue's BIC arithmetic are sound. Representative BIC results were reproduced exactly, and all 27 existing tests pass. However, the manuscript contains several incorrect interpretations and numerical claims, and some auxiliary plotting and inference code is wrong.

## Paper issues

### 1. The Bayesian changepoint model has the wrong slope-change parameterisation

`papers/piecewise_spectra/generate_changepoint.py:89-90` uses

\[
c\,\operatorname{softplus}((x-\log cp)/w).
\]

Away from the changepoint, the spectral-index change is **\(c/w\)**, not \(c\) as stated in the code comment. The intended smooth broken power law is:

```python
smooth = w * tt.softplus((log_nu - np.log(cp)) / w)
logS = a + b * log_nu + c * smooth
```

The reported posterior should be regenerated after this correction before relying on its numerical agreement with the least-squares knot.

### 2. The J0133 discussion is internally inconsistent

`piecewise_spectra.tex:178-192` describes the one-knot PW1 model as preferred and having “two fewer effective parameters” than the quadratic polynomial.

- PW1 and a quadratic both have **3 parameters**.
- A rerun gave PW1 BIC = **4266.982**, versus **4228.763** for the best polynomial. PW1 is therefore preferred only over the displayed quadratic, not over the best polynomial.
- The actual best piecewise model is PW3: BIC = **2862.975**, with knots at **0.296445, 0.298278 and 2.493681 GHz**.

The abstract's “BIC improvements of up to 38” at `piecewise_spectra.tex:49` also contradicts the tabulated J0133 improvement of **1365.8**. It should say “up to 1366”, or explicitly “up to 38 when excluding J0133”.

### 3. Natural-cubic knots are not spectral-index breaks

The claims at `piecewise_spectra.tex:68,82-85,196-198` apply to piecewise-linear models only. A natural cubic spline is \(C^2\): spectral index and its first derivative remain continuous at an interior knot; the **third derivative** may jump. Natural-cubic knots should be described as changes in polynomial piece or curvature structure, rather than frequencies where the spectral index abruptly changes.

### 4. The changepoint figure does not contain the claimed posterior band

`generate_changepoint.py:109` computes `posterior_mean` but never uses it. The only shaded region is a vertical credible interval drawn with `fill_betweenx` at lines 114-117. The rendered PDF contains an orange vertical interval, whereas `piecewise_spectra.tex:198-203` describes a purple posterior band. A posterior median curve and predictive or credible band need to be computed and plotted explicitly.

### 5. The cross-validation results are not reproducible from the repository

Table 2 is hard-coded at `piecewise_spectra.tex:145-174`; there is no cross-validation implementation, fold assignment, seed, or model-selection procedure in the repository. Consequently, those numbers and the explanation for the very large spline cross-validation scores could not be verified. The BIC table is reproducible through `examples/catalogue.py`.

### 6. Two methodological statements need correction

- `piecewise_spectra.tex:66`: increasing polynomial order makes the nested model space **more flexible**, not “more rigid”. The valid concern is global coefficient coupling, possible oscillations, and conditioning. Strictly, the Runge phenomenon concerns interpolation under particular node distributions, not weighted least squares generally.
- `piecewise_spectra.tex:94`: \(\Delta\mathrm{BIC}>2\) is evidence on the Kass–Raftery scale, not statistical “significance”. Standard BIC regularity also fails for coincident knots and knots on boundaries, both of which occur in the fitted catalogue. The formula remains usable as a heuristic, but the physical interpretation of such knots needs restraint.

## Implementation issues

### Polynomial curves in the paper figures are unweighted

`papers/piecewise_spectra/generate_fits.py:83-91` accepts no uncertainties and calls ordinary `lstsq`, despite the weighted-fit description at `piecewise_spectra.tex:77`. It should use the same weighted calculation as `examples/catalogue.py:94-104`.

### Catalogue polynomial plots evaluate coefficients backwards

`examples/catalogue.py:239` uses:

```python
np.polyval(r["coef"][::-1], xq)
```

However, `np.vander` at line 99 already returns coefficients in the order required by `np.polyval`. The reversal must be removed. On the J1939 test data, this produced a maximum discrepancy of **11.25 in log flux**.

### Catalogue error bars use log-space uncertainties on linear flux values

`examples/catalogue.py:235` passes `sigma`, computed as log-flux uncertainty at line 152, directly as `yerr` for `S`. It should retain the original linear errors or convert appropriately, approximately `S * sigma` for small errors.

### Bayesian spline plots change the basis between fitting and plotting

`specfit/splines.py:98-103` normalises columns using the supplied evaluation points. `plot_spline` then recomputes these norms on a new grid at lines 275-283 and applies the fitted coefficients to that differently normalised basis. Training norms must be stored and reused. A targeted check produced a **0.84 maximum log-flux discrepancy** for fixed coefficients.

### Reported natural-cubic parameter counts are wrong

`specfit/natural_spline.py:214-217` assigns `degree + 1 + K` coefficients for every degree. After natural boundary conditions, cubic splines have \(K+2\) coefficients and \(2K+2\) total parameters:

- NC1: the code reports 6 parameters; the correct value is 4.
- NC2: the code reports 8; the correct value is 6.

The paper and catalogue BIC values are unaffected because `examples/catalogue.py:121` correctly uses `len(coef) + K`.

### Optimizer diagnostics and interval handling are incorrect

`specfit/natural_spline.py:163` derives boundaries from the data rather than the interval passed to the constructor. In a check with requested interval `[-10, 10]` and data on `[-1, 1]`, the returned boundary knots were `[-1, 1]`. Additionally, `regression` always returns `success=True` and `nfev=0` at lines 289-293, regardless of Nelder–Mead's actual result.

## Verified sound

- The natural-cubic basis spans the same space as SciPy's natural cubic spline.
- Piecewise-linear and natural-cubic parameter counts **in the paper** are correct.
- Representative J0133, For_A, PicA, 3C196 and 3C286 BIC results reproduced exactly.
- `uv run pytest`: **27 passed**.
