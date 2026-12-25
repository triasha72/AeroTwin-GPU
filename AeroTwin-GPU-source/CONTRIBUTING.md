# Contributing

Keep changes scoped to one milestone. Add a failing test for numerical behavior
before fixing it. Run `make check` and include the tested environment in the PR.
For GPU changes, provide correctness evidence and benchmark methodology;
never claim acceleration from an untested kernel. Clearly mark untested
hardware paths. Do not add datasets, checkpoints, credentials, or proprietary
simulation artifacts to Git.
