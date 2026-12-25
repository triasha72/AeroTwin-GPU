# AeroTwin-GPU

**Reliable fluid-dynamics surrogates, from numerical verification to GPU
performance engineering.**

An independent scientific machine learning research project by Triasha Sarkar.
The goal is to evaluate whether neural operators can predict fluid dynamics
reliably under distribution shift, and whether their physics computations can
be accelerated without sacrificing numerical accuracy.

> Status: v0.1.0 starter. CPU numerical verification and group-disjoint splitting
> are implemented. The M1 HDF5 pipeline is implemented and tested on synthetic fixtures. Neural networks,
real PDEBench validation, GPU performance
> measurements and multi-GPU training are future milestones. No claimed ML
> accuracy, speedup, production readiness or NVIDIA affiliation.

## Quick start

Install [uv](https://docs.astral.sh/uv/) and Git, then:

```sh
uv python install 3.11
uv sync --locked --extra config --extra data
uv run --no-sync aerotwin --grid 32
uv run --no-sync aerotwin-experiment numerics.grid=64
uv run --no-sync pytest
uv run --no-sync ruff check .
uv run --no-sync mypy
```

The first command-line experiment evaluates a centered periodic Laplacian
against an analytical solution. Its error is **numerical discretization error,
not a trained model's prediction error**. The Hydra entry point stores the
resolved configuration and JSON metrics under `outputs/`.

Dependency-free fallback (from the repository root, Python 3.11+):
```sh
PYTHONPATH=src python3 -m aerotwin.cli --grid 32
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The committed `uv.lock` pins the resolved Python dependencies. Use `uv sync --locked`
for reproducible installation; update it intentionally with `uv lock`.

## Research program

| Milestone | Status | Evidence gate |
|---|---|---|
| M0: Engineering foundation | Starter implemented | Local tests, reviewed CI/config |
| M1: Scientific data | Pipeline tested on synthetic HDF5 | Real shard manifest and held-out trajectories pending |
| M2: FNO and persistence baseline | Planned | Reproducible field and rollout errors |
| M3: Physics-constrained training | Planned | Residual/accuracy ablation |
| M4: CUDA stencil | Correctness prototype, untested on GPU | CPU/GPU agreement and sanitizer checks |
| M5: Performance | Planned | Synchronized timing and profiler traces |
| M6: Distributed training | Planned | Matched 1/2/4 physical GPU experiments |
| M7: UQ and active learning | Planned | Calibration and matched-budget curves |
| M8: Technical report | Planned | Reproducible artifacts, limitations, tagged release |

## Architecture

```mermaid
flowchart TD
    A[Simulation trajectories] --> B[Manifest and group-disjoint split]
    B --> C[Persistence / FNO]
    C --> D[Accuracy and long-horizon evaluation]
    C --> E[Physics residuals]
    E --> F[CPU reference and CUDA implementation]
    F --> G[Correctness then profiling]
    C --> H[Distributed training]
    D --> I[Uncertainty and OOD evaluation]
    G --> J[Research report]
    H --> J
    I --> J
```

The diagram depicts the **target** architecture, not completed functionality.

## Repository guide

- `src/aerotwin/`: numerical reference, metric, split primitive, CLI and Hydra config.
- `csrc/`: standalone CUDA C++ correctness prototype and CMake build.
- `tests/`: unit and Hydra integration tests.
- `docs/`: [architecture](docs/architecture.md), [research questions](docs/research_questions.md),
  [benchmark protocol](docs/benchmarking_protocol.md), [roadmap](docs/roadmap.md),
  [development and publication guide](docs/development.md).
- `data/`: [PDEBench dataset plan](data/README.md).
- `docker/`: CPU and CUDA prototype container recipes.
- `benchmarks/`: run-record requirements; no synthetic claimed performance data.

## Development principles

Compare baselines under matched conditions. Split by trajectory before forming
windows. Fit normalization only on training data. Report numerical and
statistical uncertainty, hardware and software versions, and negative results.
Never confuse a public dataset with permission to redistribute it.

## Citation and license

See [CITATION.cff](CITATION.cff) for citation metadata. Source code is licensed
under [Apache 2.0](LICENSE). Third-party data and dependencies retain their
respective licenses.
