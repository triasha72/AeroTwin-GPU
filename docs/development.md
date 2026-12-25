# Development and publication

## macOS (local)
Install Git and uv, then run the quick start from README. Apple Silicon is
appropriate for CPU development; CUDA requires a compatible NVIDIA GPU on
Linux or Windows. PyTorch MPS may be evaluated later, but it is not CUDA and
cannot establish NVIDIA GPU speedup. Keep source and small fixtures in Git.

## Linux remote NVIDIA host
Use an existing authorized GPU host; no purchase is required by this project.
Install compatible NVIDIA drivers and CUDA toolkit via official instructions;
verify with `nvidia-smi` and `nvcc --version`. Use SSH keys and avoid committing
credentials. Clone the repository, run CPU checks, then follow
[csrc/README](../csrc/README.md). Pin the PyTorch/CUDA build and PhysicsNeMo
version when they are introduced. Verify GPU access before scheduling runs.

For Docker, use a host with Docker; CUDA requires NVIDIA Container Toolkit and
a compatible driver. These recipes are untested in the starter environment.

```sh
docker build -f docker/Dockerfile.cpu -t aerotwin-cpu .
docker run --rm aerotwin-cpu
# Example for Ampere A100 (SM 80); change to your actual GPU:
docker build -f docker/Dockerfile.cuda --build-arg CUDA_ARCHITECTURES=80 -t aerotwin-cuda .
docker run --rm --gpus all aerotwin-cuda
```

## Publish the local Git history

The starter ZIP contains source and a separate Git bundle. Extract it, then
restore the verified initial commit, preserving history:

```sh
unzip AeroTwin-GPU-starter.zip
git clone -b main AeroTwin-GPU.bundle AeroTwin-GPU
cd AeroTwin-GPU
git remote remove origin
gh auth login
gh auth status
gh api user --jq .login
# Verify the result is triasha72 before proceeding.
gh repo create triasha72/AeroTwin-GPU --public --source=. --remote=origin --push \
  --description "Reliable scientific ML and GPU performance engineering for fluid dynamics"
git ls-remote --heads origin main
git log -1 --oneline
gh repo view triasha72/AeroTwin-GPU --web
```

If GitHub reports that the repo already exists, inspect it before adding a
remote or pushing; never force-push or overwrite existing history.
Run `make check` on your machine and inspect the GitHub Actions results.
Update the committed lockfile only when intentionally changing dependencies.
