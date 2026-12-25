// Initial standalone correctness prototype. Not yet a PyTorch extension.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(expr) do { \
    cudaError_t err = (expr); \
    if (err != cudaSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(err)); \
        std::exit(EXIT_FAILURE); \
    } \
} while (false)

__global__ void laplacian(const double* input, double* output, int nx, int ny,
                          double inv_dx2, double inv_dy2) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;
    int i = y * nx + x;
    int l = y * nx + (x + nx - 1) % nx;
    int r = y * nx + (x + 1) % nx;
    int b = ((y + ny - 1) % ny) * nx + x;
    int t = ((y + 1) % ny) * nx + x;
    output[i] = (input[l] - 2.0 * input[i] + input[r]) * inv_dx2
              + (input[b] - 2.0 * input[i] + input[t]) * inv_dy2;
}

int main() {
    constexpr int nx = 67, ny = 35; // exercise partial blocks and rectangular grids
    constexpr double dx = 0.1, dy = 0.2;
    constexpr double ax = 1.0 / (dx * dx), ay = 1.0 / (dy * dy);
    constexpr size_t bytes = nx * ny * sizeof(double);
    std::vector<double> input(nx * ny), output(nx * ny);
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x)
            input[y * nx + x] = std::sin(0.3 * x) * std::cos(0.2 * y);
    double *d_input = nullptr, *d_output = nullptr;
    CUDA_CHECK(cudaMalloc(&d_input, bytes));
    CUDA_CHECK(cudaMalloc(&d_output, bytes));
    CUDA_CHECK(cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice));
    dim3 block(16, 16), grid((nx + 15) / 16, (ny + 15) / 16);
    laplacian<<<grid, block>>>(d_input, d_output, nx, ny, ax, ay);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(output.data(), d_output, bytes, cudaMemcpyDeviceToHost));
    double max_error = 0.0;
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            int i = y * nx + x;
            double ref = (input[y * nx + (x + nx - 1) % nx] - 2 * input[i]
                        + input[y * nx + (x + 1) % nx]) * ax
                       + (input[((y + ny - 1) % ny) * nx + x] - 2 * input[i]
                        + input[((y + 1) % ny) * nx + x]) * ay;
            double error = std::abs(output[i] - ref);
            if (!std::isfinite(error)) return EXIT_FAILURE;
            max_error = std::fmax(max_error, error);
        }
    }
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    std::printf("max_abs_error=%.12g\n", max_error);
    return max_error <= 1e-10 ? EXIT_SUCCESS : EXIT_FAILURE;
}
