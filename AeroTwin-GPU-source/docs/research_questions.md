# Research questions and falsifiable hypotheses

| Question | Hypothesis | Evaluation and controls |
|---|---|---|
| RQ1: Neural operator generalization | FNO improves field and rollout error vs persistence | Independent trajectories, matched resolution, train-only normalization, per-channel relative L2, RMSE, rollout stability |
| RQ2: Physics consistency | A residual term lowers physically meaningful violations | Matched architecture, optimizer/budget and seeds; sweep residual weights; report accuracy trade-offs |
| RQ3: CUDA acceleration | A fused stencil reduces runtime vs equivalent reference | Same dtype, grid and boundary conditions; correctness first; compare eager and compiled PyTorch, report end-to-end timing |
| RQ4: Multi-GPU scaling | DDP increases samples/s with measurable synchronization overhead | Same GPU model/topology; strong and weak scaling separately, repeated runs, matched precision |
| RQ5: Reliable acquisition | Uncertainty-guided acquisition reaches error targets with fewer labeled trajectories | Same initialization budget and pool; compare random sampling; repeated seeds and held-out evaluation |

A null or negative result is valid. Do not claim novelty without checking prior
work. Pre-register splits, metrics, controls, error tolerances and compute
budgets before tuning. Cite the dataset and each borrowed architecture.

For periodic incompressible flow, use divergence and momentum residuals only
when the available fields, forcing, pressure representation, temporal
resolution and governing-equation assumptions support them. If pressure is
unavailable, use an appropriate velocity/vorticity formulation rather than
inventing pressure labels.
