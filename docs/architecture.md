# Architecture and interfaces

## Current implementation

The CPU reference uses [y][x] arrays, uniform periodic grids, positive grid
spacing and second-order centered differences. Manufactured solutions separate
numerical correctness from model accuracy. The metric validates shape and
finite input and explicitly rejects zero-norm reference targets. Splits operate
on simulation IDs, not frames. Hydra wraps only the smoke experiment. M1 adds an HDF5 metadata inspector,
explicit axis mapping, SHA-256 source manifest, streaming finite/time checks,
group-disjoint splits and train-only normalization. Real PDEBench shards have
not been inspected or evaluated yet; no windows or model loader are implemented.

The CUDA executable uses the same mathematical stencil in row-major FP64.
It is a standalone prototype; it is not connected to training, and numerical
equivalence has not yet been measured on a GPU. Boundary handling is periodic,
not no-slip wall physics.

## Planned interfaces

- Data: trajectory manifest -> split -> train-only normalization -> fixed
  history/forecast windows. Store channel meanings and dimensional scales.
- Models: input (batch, history, channels, y, x) -> predicted state at next step
  and optional rollout. Compare persistence and FNO with identical targets.
- Physics: residual operators depend on governing equations, grid and boundary
  conditions; use validated derivatives and consistent units. Never apply
  periodic stencils blindly to bounded geometry.
- CUDA: independently test operator correctness and gradients before bridging
  with torch.utils.cpp_extension; benchmark against eager and compiled PyTorch.
- Distributed: torchrun/DDP/NCCL with single process per physical GPU and
  DistributedSampler; record global batch and effective optimizer steps.
- Reliability: ensembles, calibration, error-vs-uncertainty and pool-based
  active learning. Hold back final test trajectories from acquisition.
- PhysicsNeMo: evaluate integration once the baseline and supported versions
  are verified; it is not currently a dependency.

Keep GPU-specific dependencies out of CPU CI. Prefer small, reviewable modules
and versioned experiment configurations over monolithic notebooks.
