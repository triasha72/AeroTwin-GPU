# Native CUDA prototype

The standalone FP64 periodic Laplacian is an initial correctness target, not an
optimized kernel, PyTorch operator or GPU benchmark. It has not been compiled
or executed in the starter's CPU environment.

On a Linux host with an NVIDIA GPU, CUDA toolkit, compatible driver, CMake and
a supported host compiler:

```sh
nvidia-smi
nvcc --version
cmake -S csrc -B build/cuda -DCMAKE_BUILD_TYPE=Release
cmake --build build/cuda
ctest --test-dir build/cuda --output-on-failure
```

Set CMAKE_CUDA_ARCHITECTURES to the actual GPU compute capability if needed.
The test compares a rectangular non-block-aligned grid with a host reference.
Next: test against the Python reference on shared fixtures, implement a
PyTorch extension with autograd, then profile before attempting optimization.
