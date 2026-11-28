#include "angle_diffusion.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

double applyStencil(
    const FullMetricAngularGeometry& geometry,
    const std::vector<double>& values,
    int angle) {
    const int i = angle % geometry.nom;
    const int j = angle / geometry.nom;
    double result = 0.0;
    for (int dj = -1; dj <= 1; ++dj) {
        if (j + dj < 0 || j + dj >= geometry.nmu) continue;
        for (int di = -1; di <= 1; ++di) {
            if (i + di < 0 || i + di >= geometry.nom) continue;
            const int slot = (dj + 1) * 3 + (di + 1);
            result += geometry.dg_stencil[angle * 9 + slot] *
                      values[(j + dj) * geometry.nom + i + di];
        }
    }
    return result;
}

double manufacturedError(int n) {
    const double lu = 2.0;
    const double lv = 1.6;
    const double du = lu / (n + 1);
    const double dv = lv / (n + 1);
    const auto geometry = assembleFullMetricAngularGeometry(n, n, du, dv);
    std::vector<double> chi(n * n);
    std::vector<double> exact(n * n);
    const double au = std::acos(-1.0) / lu;
    const double av = std::acos(-1.0) / lv;
    for (int j = 0; j < n; ++j) {
        const double v = -0.5 * lv + (j + 1) * dv;
        for (int i = 0; i < n; ++i) {
            const double u = -0.5 * lu + (i + 1) * du;
            const double c_u = std::cos(au * u);
            const double c_v = std::cos(av * v);
            const double s_u = std::sin(au * u);
            const double s_v = std::sin(av * v);
            const int index = j * n + i;
            chi[index] = c_u * c_v;
            const double chi_u = -au * s_u * c_v;
            const double chi_v = -av * c_u * s_v;
            const double chi_uu = -au * au * chi[index];
            const double chi_vv = -av * av * chi[index];
            const double chi_uv = au * av * s_u * s_v;
            const double q = 1.0 + u * u + v * v;
            exact[index] = ((1.0 + u * u) * chi_uu +
                            2.0 * u * v * chi_uv +
                            (1.0 + v * v) * chi_vv +
                            2.0 * u * chi_u + 2.0 * v * chi_v) /
                           std::sqrt(q);
        }
    }
    double error2 = 0.0;
    for (int angle = 0; angle < n * n; ++angle) {
        const double difference = applyStencil(geometry, chi, angle) - exact[angle];
        error2 += difference * difference * du * dv;
    }
    return std::sqrt(error2);
}

void runHostTests() {
    const auto geometry = assembleFullMetricAngularGeometry(7, 7, 0.25, 0.20);
    for (int angle = 0; angle < 49; ++angle) {
        const double q = projectedQ(angle, 7, 7, 0.25, 0.20);
        if (std::abs(geometry.sqrt_q[angle] - std::sqrt(q)) > 1.0e-14 ||
            std::abs(geometry.weight[angle] - 1.0 / (q * q)) > 1.0e-14) {
            throw std::runtime_error("shared projected q weights disagree with Q1 geometry");
        }
    }
    double symmetry_error = 0.0;
    for (int row = 0; row < 49; ++row) {
        const int i = row % 7;
        const int j = row / 7;
        for (int dj = -1; dj <= 1; ++dj) {
            for (int di = -1; di <= 1; ++di) {
                if (i + di < 0 || i + di >= 7 || j + dj < 0 || j + dj >= 7) continue;
                const int column = (j + dj) * 7 + i + di;
                const int slot = (dj + 1) * 3 + di + 1;
                const int reverse = (-dj + 1) * 3 - di + 1;
                symmetry_error = std::max(
                    symmetry_error,
                    std::abs(geometry.dg_stencil[row * 9 + slot] -
                             geometry.dg_stencil[column * 9 + reverse]));
            }
        }
    }
    if (symmetry_error > 1.0e-12) {
        throw std::runtime_error("assembled D_G is not symmetric");
    }

    const double error7 = manufacturedError(7);
    const double error15 = manufacturedError(15);
    const double error31 = manufacturedError(31);
    const double rate1 = std::log(error7 / error15) / std::log(2.0);
    const double rate2 = std::log(error15 / error31) / std::log(2.0);
    if (rate1 < 1.8 || rate2 < 1.8) {
        throw std::runtime_error("full-metric manufactured solution is not second order");
    }
    std::printf(
        "host Q1 checks: symmetry=%.3e errors=[%.6e %.6e %.6e] rates=[%.3f %.3f]\n",
        symmetry_error, error7, error15, error31, rate1, rate2);
}

void runGpuSmokeTest() {
    int device_count = 0;
    const cudaError_t status = cudaGetDeviceCount(&device_count);
    if (status != cudaSuccess || device_count == 0) {
        std::printf("GPU smoke test skipped: %s\n", cudaGetErrorString(status));
        return;
    }

    constexpr int nmu = 7;
    constexpr int nom = 7;
    constexpr int ny = 1;
    constexpr int nz = 1;
    constexpr int nyz = (ny + 1) * (nz + 1);
    constexpr int ng = 3;
    constexpr int count = nmu * nom * nyz * ng;
    std::vector<double> state(count, 0.0);
    std::vector<double> slope(count, 0.0);
    std::vector<double> sigma(ng, 0.02);
    std::vector<double> energy_faces{1.0, 2.0, 3.0, 4.0};
    constexpr double du = 0.25;
    constexpr double dv = 0.25;
    constexpr double dy = 0.4;
    constexpr double dz = 0.6;
    constexpr double density = 1.2;
    for (int energy = 0; energy < ng; ++energy) {
        for (int spatial = 0; spatial < nyz; ++spatial) {
            for (int j = 0; j < nmu; ++j) {
                for (int i = 0; i < nom; ++i) {
                    const int angle = j * nom + i;
                    const int index = (energy * nyz + spatial) * nmu * nom + angle;
                    const double u = -1.0 + (i + 1) * du;
                    const double v = -1.0 + (j + 1) * dv;
                    const double profile = std::exp(-2.0 * (u * u + v * v));
                    state[index] = (1.0 + 0.1 * energy + 0.03 * spatial) * profile;
                    slope[index] = (0.2 - 0.02 * energy + 0.01 * spatial) * profile;
                }
            }
        }
    }

    double* d_state = nullptr;
    double* d_slope = nullptr;
    double* d_sigma = nullptr;
    double* d_energy_faces = nullptr;
    cudaMalloc(&d_state, count * sizeof(double));
    cudaMalloc(&d_slope, count * sizeof(double));
    cudaMalloc(&d_sigma, ng * sizeof(double));
    cudaMalloc(&d_energy_faces, energy_faces.size() * sizeof(double));
    cudaMemcpy(d_state, state.data(), count * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_slope, slope.data(), count * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sigma, sigma.data(), ng * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_energy_faces, energy_faces.data(), energy_faces.size() * sizeof(double),
               cudaMemcpyHostToDevice);

    AngleDiffusionSolver solver(nmu, nom, nullptr);
    solver.initializeDiffusionFactor(d_sigma, du, dv, 0.01, density);

    const auto geometry = assembleFullMetricAngularGeometry(nmu, nom, du, dv);
    double expected_moment = 0.0;
    std::vector<double> chi1(nmu * nom);
    std::vector<double> chi2(nmu * nom);
    for (int energy = 0; energy < ng; ++energy) {
        for (int spatial = 0; spatial < nyz; ++spatial) {
            const int base = (energy * nyz + spatial) * nmu * nom;
            for (int angle = 0; angle < nmu * nom; ++angle) {
                chi1[angle] = geometry.sqrt_q[angle] * state[base + angle];
                chi2[angle] = geometry.sqrt_q[angle] * slope[base + angle];
            }
            double plane_rate = 0.0;
            const double energy_mid = 0.5 * (energy_faces[energy] + energy_faces[energy + 1]);
            for (int angle = 0; angle < nmu * nom; ++angle) {
                plane_rate += 0.5 * density * sigma[energy] *
                    (energy_mid * applyStencil(geometry, chi1, angle) +
                     applyStencil(geometry, chi2, angle) / 6.0);
            }
            expected_moment -= 0.25 * du * dv * dy * dz * plane_rate / density;
        }
    }
    const double gpu_moment = solver.computeIntegratedAngularEnergyMoment(
        d_state, d_slope, d_sigma, d_energy_faces, nyz, ng, ny, nz,
        1.0, dy, dz, density, true);
    const double moment_error = std::abs(gpu_moment - expected_moment);
    if (moment_error > 1.0e-12 * std::max(1.0, std::abs(expected_moment))) {
        throw std::runtime_error("Eq. (102a) GPU moment disagrees with host assembly");
    }

    solver.solveEq19(d_state, d_sigma, nyz, ng, 0.01, density);
    const int pcg_status = solver.convergenceStatus();
    if (pcg_status != 0) {
        throw std::runtime_error("GPU PCG-CN did not converge");
    }
    cudaMemcpy(state.data(), d_state, count * sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(d_state);
    cudaFree(d_slope);
    cudaFree(d_sigma);
    cudaFree(d_energy_faces);

    if (!std::all_of(state.begin(), state.end(), [](double value) {
            return std::isfinite(value);
        })) {
        throw std::runtime_error("GPU result contains non-finite values");
    }
    std::printf(
        "GPU Eq. (102a) moment check: host=%.15e gpu=%.15e error=%.3e\n",
        expected_moment, gpu_moment, moment_error);
    std::printf("GPU PCG-CN smoke test passed\n");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        runHostTests();
        if (argc < 2 || std::strcmp(argv[1], "--host-only") != 0) {
            runGpuSmokeTest();
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "test failure: %s\n", error.what());
        return 1;
    }
}
