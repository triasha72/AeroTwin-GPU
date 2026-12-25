# Roadmap and acceptance criteria

| Milestone | Deliverable / exit criterion |
|---|---|
| M0 foundational scaffold | CPU smoke, tests, CI, docs; committed dependency lockfile |
| M1 data and baselines | Manifest, validation, split and normalization implemented on synthetic fixtures; real shard, windowing and persistence remain pending |
| M2 FNO | Implement spectral layer; train several seeds; evaluate held-out trajectories and rollout |
| M3 physics | Validate derivatives and loss; physical residual versus data-error ablation |
| M4 native CUDA | Compile/test correctness prototype; sanitizer; CPU/GPU shared fixture; optional autograd extension |
| M5 optimization | Establish profiling baseline; improve measured bottleneck; report numerical effects and honest speedups |
| M6 distributed | Implement DDP; test sampler and rank behavior; run 1/2/4 GPU comparisons if hardware available |
| M7 reliability | Ensemble uncertainty; OOD calibration, matched-budget active-learning comparison |
| M8 report | Reproduce selected experiments from clean checkout; publish figures, limitations, citations and tag |

Prioritize M1–M6 for scientific ML and accelerated computing roles. Transolver,
MeshGraphNet, diffusion, multi-node work and full digital twin deployment are
stretch goals only after core experiments are sound.
