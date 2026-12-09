// Check the shared GPU operator loader, storage order and per-energy batching.
#include "angle_diffusion.cuh"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::ifstream file(argv[1], std::ios::binary);
    int header[2] = {};
    file.read(reinterpret_cast<char*>(header), sizeof(header));
    if ((header[0] != 11 && header[0] != 21) || header[1] != 500) return 3;
    const int n = header[0], nangle = n*n, ng = 500, nyz = 2;
    std::vector<double> matrix(ng*nangle*nangle), input(ng*nyz*nangle);
    std::vector<double> actual(input.size()), expected(input.size());
    file.read(reinterpret_cast<char*>(matrix.data()), matrix.size()*sizeof(double));
    if (!file) return 4;
    for (int plane = 0; plane < ng*nyz; ++plane) {
        for (int col = 0; col < nangle; ++col)
            input[plane*nangle+col] = std::sin(.013*(plane+1)*(col+1)) + .2*std::cos(.31*col);
        for (int row = 0; row < nangle; ++row)
            for (int col = 0; col < nangle; ++col)
                expected[plane*nangle+row] +=
                    matrix[(plane/nyz)*nangle*nangle+col*nangle+row]*input[plane*nangle+col];
    }
    double *state, *sigma;
    check(cudaMalloc(&state, input.size()*sizeof(double)));
    check(cudaMalloc(&sigma, ng*sizeof(double)));
    // The precomputed action contains physical sigma; this pointer is unused by it.
    check(cudaMemset(sigma, 0, ng*sizeof(double)));
    check(cudaMemcpy(state, input.data(), input.size()*sizeof(double), cudaMemcpyHostToDevice));
    cublasHandle_t handle;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) return 5;
    {
        AngleDiffusionSolver solver(n, n, handle);
        solver.initializeDiffusionFactor(sigma, 1./6, 1./6, .02, 1.757);
        solver.solveEq19(state, sigma, nyz, ng, .02, 1.757);
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(actual.data(), state, actual.size()*sizeof(double), cudaMemcpyDeviceToHost));
    }
    double error = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i])) return 6;
        error = std::max(error, std::abs(actual[i]-expected[i]));
    }
    check(cudaFree(state));
    check(cudaFree(sigma));
    cublasDestroy(handle);
    std::cout << "500 energies x 2 planes: GPU versus host max error=" << error << '\n';
    return error > 2e-12;
}
