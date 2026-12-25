# PDEBench: data acquisition and provenance

M1 implements the field ingestion and validation primitives, verified on
synthetic HDF5 fixtures. **No real PDEBench simulation file has been downloaded
or tested.** The official repository ZIP contains generator and download code,
not the fluid arrays.

## Sources and initial shard

- [PDEBench source](https://github.com/pdebench/PDEBench)
- [Paper, section D.6 and section 3.5](https://arxiv.org/abs/2210.07182)
- [DaRUS dataset DOI](https://doi.org/10.18419/DARUS-2986)
- [Initial candidate: ns_incom_inhom_2d_512-0.h5](https://darus.uni-stuttgart.de/api/access/datafile/133280)
  (approximately 9.2 GB in the catalog; upstream download CSV lists MD5
  `54109d46f9c957317bd670ddb2068ac0`).

The upstream download README estimates 2.3 TB for the full incompressible
collection. Do not use the bulk download command. Verify the specific file
license and current catalog metadata before downloading or redistributing.
Download just one shard initially, ensure sufficient free space, and inspect
it. If only one independent simulation group is present, acquire more
independent shards before attempting train/validation/test group splits.

```sh
mkdir -p data/raw
# Optional: download only after confirming storage and data terms.
curl --fail --location --retry 3 --continue-at - \
  'https://darus.uni-stuttgart.de/api/access/datafile/133280' \
  -o data/raw/ns_incom_inhom_2d_512-0.h5
# macOS:
md5 data/raw/ns_incom_inhom_2d_512-0.h5
# Linux:
md5sum data/raw/ns_incom_inhom_2d_512-0.h5

uv sync --locked --extra config --extra data
uv run --no-sync python -m aerotwin.data inspect data/raw/ns_incom_inhom_2d_512-0.h5
```

## Inspect before specifying

The upstream generator's `data_io.py` describes velocity as
(batch,time,x,y,vector), particles as a time-dependent scalar, force as a
spatial vector, and t as batch/time. Its `latestIndex` attribute records the
last stored frame. These are **source-code expectations, not measurements of
the published shard**. Check HDF5 keys, shapes, config, time grid, and completed
frame count with the inspection command before setting axes, units, IDs or
metadata. The uploaded source and paper describe non-periodic boundaries and
spatially varying forcing. Do not reuse the periodic CPU stencil as a
real-data physics residual without a validated boundary treatment. The
current pipeline reads one declared time-dependent field per source entry;
joint velocity/particles/force conditioning, physical coordinates, windows,
and physics residuals are later work.

Copy `data/spec.example.json` to a local specification, then replace every
REPLACE placeholder, including group IDs. Add one source per file/field you
are analyzing and give each a unique ID. Group IDs must represent verified
independent simulations or shared initial conditions/related runs. Rows of
one file are not automatically independent. Use the same group ID for
dependent trajectories; no group may cross partitions. At least three
independent groups are required. Do not commit raw HDF5 files or local specs
containing private paths.

```sh
uv run --no-sync python -m aerotwin.data prepare \
  --root data/raw --spec data/local-spec.json \
  --output data/processed/pdebench-m1 --seed 42 --chunk-frames 4
```

The output directory is created only after validation and normalization pass.
It contains:

- manifest.json: portable file metadata, SHA-256, shape, dtype, axes, group IDs
  and trajectory references.
- validation.json: finite-value scan, frame and value counts; optional time
  monotonicity and completion check when declared.
- splits.json: deterministic approximately 70/15/15 group assignments plus
  trajectory IDs (ratios by groups, not necessarily by frames).
- normalization.json: population per-channel FP64 statistics, counts, fit IDs,
  and constant-channel handling. Fit on training only.

Use small frame chunks if RAM is limited. Source files are checksum-scanned
more than once for integrity; this may be slow on multi-GB shards. The manifest
records user-verified provenance, not a guarantee of independence, license,
physical accuracy, or full PDE consistency. Keep the final test set untouched.
Real-data completion requires a validated manifest, independent groups, and
a persistence baseline. Never claim ML accuracy from fixture tests.
