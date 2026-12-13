# Specfit 

Infer polynomial coefficients and their covariance structure for fitting radio-astronometric callibrator spectra.

* Author: Tim Molteno. tim@elec.ac.nz
* Publication: Molteno, Timothy CA. "Correlation structure in flux-density calibrator models." Monthly Notices of the Royal Astronomical Society 527.3 (2024): 5732-5740.

## Data

Machine readable data from this catalogue is available in the HDF file in the data directory. [calibrator_catalogue.hdf5](data/calibrator_catalogue.hdf5)

## Install

    pip install specfit

## Development

This project uses [uv](https://docs.astral.sh/uv/) for package management.
The lockfile (`uv.lock`) pins the full dependency set; `pyproject.toml` is the
single source of truth for dependencies.

    uv sync          # create/update .venv from uv.lock (editable install)
    uv run pytest    # run the test suite in the managed environment
    uv lock          # refresh the lockfile after changing dependencies

The Makefile wraps these (`make develop`, `make test`, `make lock`).

## Examples

Here is an example. This code is in the examples directory.

    import numpy as np
    import specfit as sf
    import matplotlib.pyplot as plt

    # Data from J.E. Reynolds for J1939-6342
    original_data = np.array(
        [[0.408,  6.24, 0.312 ],
         [0.843, 13.65, 0.6825],
         [1.38 , 14.96, 0.748 ],
         [1.413, 14.87, 0.7435],
         [1.612, 14.47, 0.7235],
         [1.66 , 14.06, 0.703 ],
         [1.665, 14.21, 0.7105],
         [2.295, 11.95, 0.5975],
         [2.378, 11.75, 0.5875],
         [4.8  ,  5.81, 0.2905],
         [4.8  ,  5.76, 0.288 ],
         [4.835,  5.72, 0.286 ],
         [4.85 ,  5.74, 0.287 ],
         [8.415,  2.99, 0.1495],
         [8.42 ,  2.97, 0.1485],
         [8.64 ,  2.81, 0.1405],
         [8.64 ,  2.81, 0.1405]])

    freq_ghz, mu, sigma = original_data.T
    freq = freq_ghz*1e9

    names, stats, a_cov, a_corr, idata = \
        sf.spectral_inference("J1939-6342", 
            freq=nu, mu=data, sigma=sigma, order=4, nu0=1.4e9)

Now we can plot the data and show the results.

    fig, ax = sf.dataplot(plt, "J1939-6342", freq=freq, mu=data, sigma=sigma)

    a = stats[0] # Means

    nu = np.linspace(min_freq, max_freq, 100)
    S = sf.flux(nu, a, nu0=1.4e9)
    ax.plot(nu/1e9, S, label="polynomial fit")
    ax.legend()
    fig.tight_layout()
    plt.show()

    print(names, stats)
    print(a_cov)

### Spectral breaks (changepoints)

The package can also infer *spectral breaks* — frequencies at which the spectral
index (the local slope of log S against log nu) changes — using a Bayesian smooth
broken power law, and produce a publication-ready plot in one call. This is in
`examples/changepoint_j1939.py`.

    import numpy as np
    import specfit as sf

    freq = freq_ghz * 1e9          # frequencies in Hz
    # mu = flux density, sigma = its uncertainty (same units as mu)

    summary, idata = sf.fit_changepoint(
        freq, mu, sigma, nu0=1.0e9,
        n_samples=2000, n_chains=4, n_changepoints=1,
        outfile="break.pdf", title="my source")

    print(summary["cp_median"] / 1e9)   # break frequency (GHz)
    print(summary["c_median"])          # change in spectral index across it

`fit_changepoint` returns `(summary, idata)` and writes the plot. The `summary`
dict holds the posterior median and 68% credible interval for each break
frequency (`cp_median`, `cp_lo`, `cp_hi`), the spectral-index change (`c_median`,
`c_lo`, `c_hi`), and the transition width (`w_median`). For finer control, build
the model and sample separately with `sf.get_changepoint_model` and
`sf.changepoint_inference`, then plot with `sf.plot_changepoint`. Multiple
breaks are supported with `n_changepoints > 1`.


## TODO

- Incorporate some ideas on using variances of parameters and constraints on flux uncertainties in place of requiring an explicit assumption of the sigma (in the case of data-free inference)

## Changelog

- 0.6.0b2 Add the Bayesian changepoint model (specfit/changepoint.py): infer
          spectral breaks (frequencies where the spectral index changes) with a
          smooth broken power law, supporting multiple breaks, and produce
          publication-ready plots (fit_changepoint / plot_changepoint). Fix a
          coordinate bug in the changepoint parameterisation (the break position
          was compared on the wrong log-frequency scale) and thread target_accept
          through the sampler.
- 0.6.0b1 Move to uv for package management: pyproject.toml is the single source
          of truth, uv.lock pins dependencies, requirements.txt is generated from
          it; Makefile and CI use uv. Rewrite the natural spline fitting
          numerically (no sympy): exact natural
          boundary conditions, degrees 1-3, knot positions optimised over the
          profiled weighted chi-squared, fit diagnostics returned. Fix the
          Bayesian spline model: real interior knots, numeric B-spline design
          matrix (no patsy), smoothness prior option, posterior statistics
          pooled over all chains, and a relative-error likelihood in log space.
          Add a pytest test suite.

- 0.5.0b2 Move to hatchling as the build system, add pyproject.toml.
- 0.5.0b1 Add spline fits, and piecewise linear fits. (WORK IN PROGRESS). Add a new function for processing marginal likelihood.
- 0.4.0b1 Update the marginal_likelihood method to correctly no longer use inferenceData objects to avoid a bug in pymc.
          Return the relative marginal likelihood (rather than the log marginal likelihood)
- 0.3.0b3 Clean up to use the natural log throughout! (*IMPORTANT*)
          Use consistent way to get names of variables from the posterior
          Add machine readable hdf5 file output.
- 0.3.0b2 Use pymc and upgrade to newer versions.
- 0.2.0b4 Include a separate function (marginal_likelihood) for estimating the marginal likelihood using SMC
          Change the likelihood to use a Student's t distribution for robustness.
- 0.2.0b3 Fix examples, move to github automation for release information.
- 0.1.0b3 First functioning release.
- 0.1.0b4 [In progress] Add the frequency range to the full_column output.
            Return the inference data to allow further processing
            Improved plotting and postprocessing.
            Added posterior PDF helper plotting function (slow)
            Use different tuning depending on polynomial order
            Output to a file, including lists of alternate names
