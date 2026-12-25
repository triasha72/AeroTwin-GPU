# Benchmarking protocol

## Numerical gate
Compare against manufactured analytic solutions and a CPU FP64 reference;
report absolute/relative error and convergence on successively refined grids.
For native CUDA add constant, rectangular, non-block-aligned, boundary and
nonfinite-input tests; run Compute Sanitizer before claiming correctness.
Establish tolerance by dtype before timing, verify outputs and gradients where
applicable. Current standalone test has a host reference only.

## Scientific ML
Report exact trajectory split, channel scaling, resolution, time-step, rollout
horizon, parameter count, loss, optimizer, budget and seed. Report field
relative L2 (undefined for zero-norm targets; separately record RMSE and count),
RMSE, physics metrics and rollout stability per trajectory. Summarize across
independent seeds and report uncertainty/variation. Keep test data untouched.

## GPU
Record Git SHA, GPU name/count, memory, driver/CUDA/PyTorch versions, CPU,
interconnect/topology, clock/power conditions, dtype, shapes, batch size and
data-transfer policy. Warm up at least 20 iterations or until stable; collect
at least 100 synchronized timing samples, repeated across fresh runs if
practical. Use CUDA events for kernel timing, host wall clock with explicit
synchronization for end-to-end timing. Separate transfer, preprocessing,
compilation and steady-state execution. Report median/p95, peak memory,
throughput, error and hardware-specific assumptions. Do not compare a CUDA
kernel with a Python loop alone: use an equivalent vectorized PyTorch GPU
baseline and torch.compile where supported. Use Nsight Systems for timelines
and Nsight Compute for kernel occupancy, bandwidth and bottlenecks. Roofline
requires stated FLOP/byte counting and appropriate hardware ceilings.

## Distributed
Single-node physical GPUs first. Strong scaling fixes global batch and workload;
weak scaling fixes per-GPU batch. Record effective optimizer steps and sample
counts, sampler padding, gradient accumulation, convergence and all-reduce
overhead. Compare 1/2/4 matching physical GPUs when available. Compute
strong-scaling speedup = T1/Tn, efficiency = speedup/n. Report weak-scaling
throughput per GPU separately. Measure per-rank time and maximum rank wall
time with barriers at measurement boundaries. Do not treat MIG as separate
physical GPUs.

## Evidence
Store raw measurements with metadata, scripts, resolved configuration and
commit hash. Publish plots generated from these records; distinguish targets
from measurements. No GPU measurements or profiler traces exist in this
starter.
