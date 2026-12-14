"""
generate_fits.py — Regenerate the polynomial-vs-piecewise comparison figures
used in piecewise_spectra.tex.

Produces: fig_j0133.pdf, fig_3c196.pdf, fig_3c147.pdf, fig_3c286.pdf

Data: examples/2016Flux-B.dat (Perley & Butler calibrator fluxes, in the
repository root). Requires the specfit package and matplotlib.
"""
import os
import sys

import numpy as np

# Ensure the repository root is importable (papers/ is a subdirectory).
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import specfit as sf  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NU0 = 1.0e9  # normalisation frequency in Hz

# Sources to plot: (name, polynomial order, piecewise model spec).
# Piecewise spec is (kind, K) with kind in {"pw", "nc"}.
SOURCES = [
    ("J0133", 2, ("pw", 1)),
    ("3C196", 6, ("nc", 1)),
    ("3C147", 6, ("pw", 3)),
    ("3C286", 3, ("nc", 1)),
    ("J1939", 3, ("nc", 1)),
    ("J0408", 2, ("nc", 1)),
]


# J0408-6545 (PKS B0407-65) is the MeerKAT bandpass calibrator; its measurements
# are sampled from the published MeerKAT/SDP spectral model. Mirrors
# examples/catalogue.py. (freq_GHz, flux_Jy, percent_uncertainty).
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


def load_j0408():
    """Return J0408-6545 as (freq_GHz, S_Jy, rel_err)."""
    freq_ghz, S, pct = J0408_MEASUREMENTS.T
    return np.asarray(freq_ghz), np.asarray(S), np.asarray(pct) / 100.0


# J1939-6342 (Reynolds 1994) is not in the Perley--Butler file; its measurements
# are (freq_GHz, flux_Jy, percent_uncertainty). Mirrors examples/catalogue.py.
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


def load_j1939():
    """Return J1939-6342 as (freq_GHz, S_Jy, rel_err)."""
    freq_ghz, S, pct = J1939_MEASUREMENTS.T
    return np.asarray(freq_ghz), np.asarray(S), np.asarray(pct) / 100.0


def load_catalogue():
    """Parse examples/2016Flux-B.dat into {name: (freq_GHz, S_Jy, rel_err)}."""
    path = os.path.join(ROOT, "examples", "2016Flux-B.dat")
    with open(path) as f:
        lines = [ln for ln in f if ln.strip() and not ln.startswith("#")]

    # The file begins with comment lines (leading '&'); the header row is the
    # first line starting with 'Freq'.
    header_idx = next(i for i, ln in enumerate(lines) if ln.startswith("Freq"))
    header = lines[header_idx].split()
    # Columns: Freq, then 20 source names, then %Err (relative error per row).
    src_names = header[1:21]
    lines = lines[header_idx + 1:]

    data = {name: {"freq": [], "S": [], "rel": []} for name in src_names}
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) < 22:
            continue
        try:
            freq = float(parts[0])
            rel = float(parts[21]) / 100.0
        except ValueError:
            continue
        for i, name in enumerate(src_names):
            try:
                S = float(parts[1 + i])
            except ValueError:
                continue
            if np.isfinite(S) and S > 0:
                data[name]["freq"].append(freq)
                data[name]["S"].append(S)
                data[name]["rel"].append(rel)

    out = {}
    for name, d in data.items():
        if d["freq"]:
            out[name] = (
                np.array(d["freq"]),
                np.array(d["S"]),
                np.array(d["rel"]),
            )
    return out


def evaluate_poly(x, y, order, sigma=None):
    """Weighted least-squares polynomial in log space; returns callable.

    Uses the same weighted calculation as examples/catalogue.py: with sigma
    supplied the fit is weighted by 1/sigma, matching the weighted-fit
    description in the paper.
    """
    A = np.vander(x, order + 1)
    if sigma is None:
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    else:
        W = 1.0 / sigma
        coef, *_ = np.linalg.lstsq(A * W[:, None], y * W, rcond=None)

    def f(xq):
        return np.vander(xq, order + 1) @ coef

    return f


def fit_piecewise(x, y, sigma, kind, K):
    """Fit a piecewise model; returns (callable, interior knot frequencies in GHz).

    The returned knot list excludes the two boundary knots (which coincide
    with the data range and are not spectral breaks).
    """
    degree = 1 if kind == "pw" else 3
    spline = sf.NaturalCubicSpline(
        [x.min(), x.max()], n_interior_knots=K, degree=degree
    )
    ret = spline.regression(x, y, y_sigma=sigma)
    # ret["knot_x"] is [x_min, interior..., x_max] in log-frequency units;
    # drop the boundary knots and convert the interior ones to GHz.
    knots_ghz = np.exp(np.asarray(ret["knot_x"])[1:-1])

    def f(xq):
        return spline.evaluate(xq)

    return f, knots_ghz


def make_panel(figs, out_path):
    """Combine individual panel PDFs into a single 2x3 image (fig_fits_panel.pdf).

    Each panel is rendered to a high-resolution PNG and tiled into a 2-row by
    3-column grid with (a)-(f) labels, so the whole grid can be included as one
    figure at width=\\linewidth.
    """
    from PIL import Image, ImageDraw, ImageFont

    # Render each panel PDF to a PNG at high resolution.
    tiles = []
    for path in figs:
        # pdf -> png via pdftoppm (poppler), single page.
        import subprocess, tempfile
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile",
                            path, os.path.join(td, "p")], check=True)
            png = os.path.join(td, "p.png")
            tiles.append(Image.open(png).convert("RGB"))

    # Normalise tile sizes to a common width.
    tw = max(t.width for t in tiles)
    tiles = [t.resize((tw, int(t.height * tw / t.width))) for t in tiles]
    th = max(t.height for t in tiles)

    label_h = 40
    pad = 20
    cols, rows = 3, 2
    W = cols * tw + (cols + 1) * pad
    H = rows * (th + label_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 34)
    except OSError:
        font = ImageFont.load_default()

    labels = "abcdef"
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = pad + r * (th + label_h + pad)
        canvas.paste(t, (x, y + label_h))
        draw.text((x + tw // 2, y + label_h // 2), f"({labels[i]})",
                  fill="black", font=font, anchor="mm")

    canvas.save(out_path)
    return out_path


def main():
    catalogue = load_catalogue()
    panel_paths = []

    for name, poly_order, (kind, K) in SOURCES:
        if name == "J1939":
            freq, S, rel = load_j1939()
        elif name == "J0408":
            freq, S, rel = load_j0408()
        elif name in catalogue:
            freq, S, rel = catalogue[name]
        else:
            print(f"WARNING: {name} not in catalogue; skipping")
            continue
        x = np.log(freq * 1e9 / NU0)
        y = np.log(S)
        # Propagate the relative error into log space.
        sigma = np.maximum(np.log(S + S * rel) - y, 1e-3)

        # Polynomial fit (weighted, as described in the paper).
        poly_f = evaluate_poly(x, y, poly_order, sigma)

        # Piecewise fit.
        pw_f, knots = fit_piecewise(x, y, sigma, kind, K)

        xq = np.linspace(x.min(), x.max(), 400)

        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.errorbar(
            np.exp(x), S, yerr=S * rel, fmt="o", ms=4,
            color="black", label="data", zorder=3,
        )
        ax.plot(np.exp(xq), np.exp(poly_f(xq)), "-", color="C0",
                label=f"polynomial (order {poly_order})")
        pw_label = f"piecewise ({kind}{K})"
        ax.plot(np.exp(xq), np.exp(pw_f(xq)), "--", color="C1", label=pw_label)
        for k in knots:
            ax.axvline(k, color="grey", ls=":", alpha=0.6)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel("Flux density (Jy)")
        ax.set_title(name)
        ax.legend(fontsize=8)
        fig.tight_layout()
        out = os.path.join(HERE, f"fig_{name.lower()}.pdf")
        fig.savefig(out)
        plt.close(fig)
        panel_paths.append(out)
        print(f"wrote {out}")

    # Combine the individual panels into a single 2x3 image for the paper.
    panel_out = os.path.join(HERE, "fig_fits_panel.pdf")
    make_panel(panel_paths, panel_out)
    print(f"wrote {panel_out}")


if __name__ == "__main__":
    main()
