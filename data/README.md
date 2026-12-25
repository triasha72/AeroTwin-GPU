# PDEBench: data acquisition and provenance

Start with the 2D incompressible Navier–Stokes benchmark, not cylinder wake.
PDEBench comprises multiple separate PDE families and configurations; do not
download the full archive unless necessary.

- Upstream repository: https://github.com/pdebench/PDEBench
- Paper: https://arxiv.org/abs/2210.07182
- Dataset catalog: https://darus.uni-stuttgart.de/dataverse/pdebench

## Acquisition checkpoint (M1, not yet implemented)

1. Follow the upstream download instructions for the chosen 2D incompressible
   Navier–Stokes file(s); confirm file size, license and required storage.
2. Save privately under `data/raw/`. Do not commit data or redistribute it
   until the exact file's licensing terms are checked.
3. Record source URL, exact filename, SHA-256, dataset version, license and
   citation, physical quantities, coordinates, time grid, boundary conditions,
   viscosity/forcing information and array dtype/shape in a versioned manifest.
4. Inspect HDF5 keys and dimensions (with h5py, installed by
   `uv sync --extra data`); never assume channel order or units.
5. Establish simulation/trajectory IDs. Assign IDs to train/validation/test
   partitions before slicing time windows; persist the exact split. If only
   a single independent trajectory is available, do not claim IID trajectory
   generalization. Reserve a contiguous time holdout and disclose the limitation.
6. Choose a documented OOD holdout (e.g., different viscosity **only if metadata
   supports it**) and fit all normalization statistics on training data alone.
7. Establish an independent verification reference and audit missing/invalid data.

The starter includes a deterministic group split primitive but no downloader,
real dataset samples, HDF5 loader, or verified dataset manifest. Do not assume
this benchmark provides pressure or a particular Reynolds-number sweep;
inspect the actual schema. Cylinder wake and AirfRANS are separate optional
datasets and must not be mixed into an identical benchmark.
