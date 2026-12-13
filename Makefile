# For development purposes, use the 'develop' target to install this package from the source repository (rather than the public python packages). This means that local changes to the code will automatically be used by the package on your machine.
# To do this type
#     make develop
# in this directory

# NOTE This project uses uv for package management (see pyproject.toml).
# 'uv sync' creates/updates the managed .venv from uv.lock and installs
# specfit in editable mode; 'uv run <cmd>' executes commands in that
# environment.

develop:
	uv sync

lock:
	uv lock

requirements:
	uv pip compile pyproject.toml -o requirements.txt

example:
	uv run python examples/raw_j1939_6342.py

spline:
	uv run python examples/spline_j1939.py

test:
	uv run pytest

lint:
	uv run pylint --extension-pkg-whitelist=numpy --ignored-modules=numpy,tart_tools,dask,dask.array --extension-pkg-whitelist=astropy --extension-pkg-whitelist=dask specfit

test_upload:
	rm -rf specfit.egg-info dist
	uv build
	uv publish --publish-url https://test.pypi.org/legacy/

upload:
	rm -rf specfit.egg-info dist
	uv build
	uv publish
