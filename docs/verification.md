# Starter verification

The starter was checked on Linux CPU using CPython 3.12.16 and uv 0.13.15.

| Check | Observed outcome |
|---|---|
| uv lock / uv sync --locked --extra config | Resolved and installed |
| Ruff | All checks passed |
| mypy (strict) | No issues in 10 source files |
| pytest | 10 tests passed, including Hydra integration; 3 subtests passed |
| aerotwin --grid 32 | Executed; relative L2 = 0.0032086359550391685 |
| aerotwin-experiment numerics.grid=16 | Executed; relative L2 = 0.012785169233341843; metrics and resolved config written |

These errors come from a manufactured-solution stencil test and are not ML
prediction accuracy or GPU performance results. No PDEBench files or trained
models were downloaded. CUDA compilation/execution, Docker builds, macOS,
Python 3.11, and GitHub Actions have not been verified locally. No GPU
resources were purchased.

## M1 branch verification

Linux CPU, Python 3.12: 20 pytest tests (3 subtests) passed, strict mypy and
Ruff passed. The HDF5 tests use generated fixtures only, including non-square
axes, correlated groups, duplicate sources, train-only statistics, corrupted
files and timestamp/completion checks. No real PDEBench values or GPU
performance were measured.
