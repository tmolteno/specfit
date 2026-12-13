# Makefile for regenerating the figures used in piecewise_spectra.tex
#
# All figures are generated from the calibrator data in
#   examples/2016Flux-B.dat  (Perley & Butler flux measurements)
# using the specfit package in the repository root.
#
# Usage:
#   make figures        regenerate all figures
#   make paper          regenerate figures and compile the paper
#   make clean          remove generated files

# Repository root is two levels up from papers/piecewise_spectra/
REPO_ROOT := ../..
PYTHON := $(REPO_ROOT)/.venv/bin/python

FIGURES := \
	fig_j0133.pdf \
	fig_3c196.pdf \
	fig_3c147.pdf \
	fig_3c286.pdf \
	fig_changepoint.pdf

all: paper

figures: $(FIGURES)

paper: figures
	pdflatex -interaction=nonstopmode piecewise_spectra.tex
	bibtex piecewise_spectra
	pdflatex -interaction=nonstopmode piecewise_spectra.tex
	pdflatex -interaction=nonstopmode piecewise_spectra.tex

# --------------------------------------------------------------- figures

fig_j0133.pdf: generate_fits.py
	$(PYTHON) generate_fits.py

fig_3c196.pdf: generate_fits.py
	$(PYTHON) generate_fits.py

fig_3c147.pdf: generate_fits.py
	$(PYTHON) generate_fits.py

fig_3c286.pdf: generate_fits.py
	$(PYTHON) generate_fits.py

fig_changepoint.pdf: generate_changepoint.py
	$(PYTHON) generate_changepoint.py

# Table 2 (cross-validation) is reproduced by generate_cv.py; the generated
# LaTeX is written to perley_butler_cv.tex and can be pasted into the paper.
cv: generate_cv.py
	$(PYTHON) generate_cv.py

# --------------------------------------------------------------- targets

clean:
	rm -f $(FIGURES) piecewise_spectra.pdf piecewise_spectra.aux \
		piecewise_spectra.bbl piecewise_spectra.blg piecewise_spectra.log \
		piecewise_spectra.out piecewise_spectra.bcf

distclean: clean
	rm -rf __pycache__

.PHONY: all figures paper cv clean distclean
