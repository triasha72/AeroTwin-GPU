# Benchmark records

No scientific ML or GPU results are available yet. Follow
[the benchmarking protocol](../docs/benchmarking_protocol.md).

For every run, retain machine-readable metadata: run_id, commit_sha,
experiment, dataset_manifest_hash, split_hash, seed, device, GPU count,
precision, grid shape, batch size, versions, warmups, repeats, raw timing
samples, metric definitions and all failures. Keep large profiler reports out
of Git. Small reviewed summary CSV/JSON files and figure-generation scripts
may be published alongside the report.
