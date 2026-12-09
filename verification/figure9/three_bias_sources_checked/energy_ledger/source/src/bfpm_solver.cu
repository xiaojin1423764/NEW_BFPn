// src/bfpm_solver.cu
#include "bfpm_solver.cuh"
#include "projected_weights.cuh"
#include "projected_source.cuh"
#include "projected_source_energy.hpp"
#include <iostream>
#include <fstream>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <iomanip>
#include <limits>
#include <algorithm>
#include <array>
#include <chrono>
#include <future>
#include <cstdio>
#include <unistd.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <cerrno>
#include <cstdint>

namespace {
double bytesToGiB(size_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

std::string formatGiB(size_t bytes) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2) << bytesToGiB(bytes) << " GiB";
    return out.str();
}

size_t checkedMul(size_t a, size_t b, const char* label) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        throw std::overflow_error(std::string("Grid is too large while estimating ") + label);
    }
    return a * b;
}

size_t alignedLaneChunk(size_t requested, size_t n_angle) {
    if (n_angle == 0) {
        return std::max<size_t>(1, requested);
    }
    return std::max(n_angle, (std::max<size_t>(1, requested) / n_angle) * n_angle);
}

using Clock = std::chrono::steady_clock;

double secondsSince(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void readStoreFd(int fd, const std::string& path, size_t element_offset,
                 double* dst, size_t count) {
    char* out = reinterpret_cast<char*>(dst);
    size_t bytes = count * sizeof(double);
    off_t offset = static_cast<off_t>(element_offset * sizeof(double));
    size_t done = 0;
    while (done < bytes) {
        ssize_t got = pread(fd, out + done, bytes - done, offset + static_cast<off_t>(done));
        if (got <= 0) {
            throw std::runtime_error("Cannot read streaming file chunk: " + path);
        }
        done += static_cast<size_t>(got);
    }
}

void writeStoreFd(int fd, const std::string& path, size_t element_offset,
                  const double* src, size_t count) {
    const char* in = reinterpret_cast<const char*>(src);
    size_t bytes = count * sizeof(double);
    off_t offset = static_cast<off_t>(element_offset * sizeof(double));
    size_t done = 0;
    while (done < bytes) {
        ssize_t put = pwrite(fd, in + done, bytes - done, offset + static_cast<off_t>(done));
        if (put <= 0) {
            throw std::runtime_error("Cannot write streaming file chunk: " + path);
        }
        done += static_cast<size_t>(put);
    }
}

void printStepProfile(const StepProfile& profile) {
    if (profile.steps == 0) {
        return;
    }
    auto pct = [&](double seconds) {
        return profile.total_seconds > 0.0 ? 100.0 * seconds / profile.total_seconds : 0.0;
    };
    std::cout << std::fixed << std::setprecision(6)
              << "Step timing summary (" << profile.steps << " steps):\n"
              << "  total       " << profile.total_seconds << " s"
              << ", per step " << profile.total_seconds / profile.steps << " s\n"
              << "  energy      " << profile.energy_seconds << " s"
              << ", per step " << profile.energy_seconds / profile.steps << " s"
              << ", " << pct(profile.energy_seconds) << "%\n"
              << "  transport   " << profile.transport_seconds << " s"
              << ", per step " << profile.transport_seconds / profile.steps << " s"
              << ", " << pct(profile.transport_seconds) << "%\n"
              << "  angle       " << profile.angle_seconds << " s"
              << ", per step " << profile.angle_seconds / profile.steps << " s"
              << ", " << pct(profile.angle_seconds) << "%\n"
              << "  diagnostics " << profile.diagnostics_seconds << " s"
              << ", per step " << profile.diagnostics_seconds / profile.steps << " s"
              << ", " << pct(profile.diagnostics_seconds) << "%"
              << std::endl;
    if (profile.streaming_chunks_total > 0) {
        std::cout << "  zero chunks " << profile.streaming_chunks_skipped
                  << " / " << profile.streaming_chunks_total << " skipped ("
                  << 100.0 * profile.streaming_chunks_skipped /
                         profile.streaming_chunks_total
                  << "%)" << std::endl;
    }
    const EnergyTiming& e = profile.energy_timing;
    const double detailed = e.copy_in_seconds + e.legacy_kernel_seconds
                          + e.precompute_seconds + e.recurrence_seconds
                          + e.copy_out_seconds + e.secondary_source_seconds
                          + e.secondary_source_io_seconds;
    if (detailed > 0.0) {
        auto epct = [&](double seconds) {
            return profile.energy_seconds > 0.0 ? 100.0 * seconds / profile.energy_seconds : 0.0;
        };
        std::cout << "Energy detail:\n"
                  << "  primary solve       " << profile.primary_energy_solve_seconds << " s"
                  << ", " << epct(profile.primary_energy_solve_seconds) << "% of energy\n"
                  << "  secondary source    " << e.secondary_source_seconds << " s"
                  << ", " << epct(e.secondary_source_seconds) << "% of energy\n"
                  << "  secondary source I/O " << e.secondary_source_io_seconds << " s"
                  << ", " << epct(e.secondary_source_io_seconds) << "% of energy\n"
                  << "  secondary update    " << e.secondary_update_seconds << " s"
                  << ", " << epct(e.secondary_update_seconds) << "% of energy\n"
                  << "  copy in             " << e.copy_in_seconds << " s"
                  << ", " << epct(e.copy_in_seconds) << "% of energy\n"
                  << "  Eq15 precompute     " << e.precompute_seconds << " s"
                  << ", " << epct(e.precompute_seconds) << "% of energy\n"
                  << "  energy recurrence   " << e.recurrence_seconds << " s"
                  << ", " << epct(e.recurrence_seconds) << "% of energy\n"
                  << "  copy out            " << e.copy_out_seconds << " s"
                  << ", " << epct(e.copy_out_seconds) << "% of energy\n";
        if (e.legacy_kernel_seconds > 0.0) {
            std::cout << "  legacy kernel       " << e.legacy_kernel_seconds << " s"
                      << ", " << epct(e.legacy_kernel_seconds) << "% of energy\n";
        }
    }
}

struct ElementFraction {
    int Z;
    double weight;
};

double meanExcitationEV(int Z) {
    if (Z == 1) return 19.0;
    if (Z <= 13) return 11.2 + 11.7 * Z;
    return 52.8 + 8.71 * Z;
}

double atomicMassNumber(int Z) {
    switch (Z) {
        case 1: return 1.0;
        case 6: return 12.0;
        case 7: return 14.0;
        case 8: return 16.0;
        case 11: return 23.0;
        case 12: return 24.0;
        case 15: return 31.0;
        case 16: return 32.0;
        case 18: return 40.0;
        case 20: return 40.0;
        default: return 2.0 * Z;
    }
}

double betheStoppingElement(double E, int Z) {
    constexpr double kappa = 0.307;
    constexpr double me_c2 = 0.51099895e6;
    double beta2 = E * (E + 2.0 * 938.3) / ((E + 938.3) * (E + 938.3));
    beta2 = std::max(beta2, Numerics::EPSILON);
    double gamma2 = 1.0 / std::max(1.0 - beta2, Numerics::EPSILON);
    double I = meanExcitationEV(Z);
    double log_arg = std::max(2.0 * me_c2 * beta2 * gamma2 / I, 1.0 + Numerics::EPSILON);
    // Eq. (26). The paper references SRIM for the density correction but
    // supplies no material parameters, so the reproducible paper-formula
    // baseline uses delta = 0.
    double bracket = std::log(log_arg) - beta2;
    return kappa * (static_cast<double>(Z) / atomicMassNumber(Z)) / beta2 * bracket;
}

std::vector<ElementFraction> materialComposition(const std::string& material) {
    if (material == "bone") {
        return {
            {1, 0.04200}, {6, 0.1940}, {7, 0.04000}, {8, 0.4250},
            {11, 0.001000}, {12, 0.002000}, {15, 0.09200}, {16, 0.003000},
            {20, 0.2010}
        };
    }
    if (material == "air") {
        return {{6, 0.0001248}, {7, 0.7553}, {8, 0.2318}, {18, 0.01283}};
    }
    return {{1, 0.1111}, {8, 0.8889}};
}

double boneStoppingCorrection(double E) {
    constexpr double low_energy = 100.0;
    constexpr double high_energy = 230.0;
    constexpr double low_scale = 1.030;
    constexpr double high_scale = 1.000;
    if (E <= low_energy) return low_scale;
    if (E >= high_energy) return high_scale;
    const double t = (E - low_energy) / (high_energy - low_energy);
    return low_scale + t * (high_scale - low_scale);
}

double boneStragglingCorrection(double) {
    return 1.35;
}

double lowEnergyMaterialRamp(double E, double low_scale) {
    constexpr double low_energy = 100.0;
    constexpr double high_energy = 230.0;
    if (E <= low_energy) return low_scale;
    if (E >= high_energy) return 1.0;
    const double t = (E - low_energy) / (high_energy - low_energy);
    return low_scale + t * (1.0 - low_scale);
}

double interpolateFaceScale(const std::vector<double>& values,
                            const GridParams& grid,
                            double E) {
    if (values.empty()) return 1.0;
    const double pos = (E - grid.energy_min) / grid.dg;
    if (pos <= 0.0) return values.front();
    if (pos >= grid.Ng) return values.back();
    const int lo = static_cast<int>(std::floor(pos));
    const int hi = std::min(lo + 1, grid.Ng);
    const double t = pos - lo;
    return (1.0 - t) * values[static_cast<size_t>(lo)]
         + t * values[static_cast<size_t>(hi)];
}

double nearestCenterScale(const std::vector<double>& values,
                          const GridParams& grid,
                          double E) {
    if (values.empty()) return 1.0;
    const double pos = (E - grid.energy_min) / grid.dg - 0.5;
    const int group = std::max(0, std::min(
        static_cast<int>(std::llround(pos)), grid.Ng - 1));
    return values[static_cast<size_t>(group)];
}

double stoppingMassAtEnergy(double E,
                            const PhysicsParams& phys,
                            const GridParams& grid) {
    if (!phys.stopping_absolute_mass_faces.empty()) {
        return interpolateFaceScale(phys.stopping_absolute_mass_faces, grid, E);
    }
    const auto composition = materialComposition(phys.material_name);
    double weighted = 0.0;
    for (const auto& elem : composition) {
        weighted += elem.weight * betheStoppingElement(E, elem.Z);
    }
    double scale = phys.stopping_power_scale;
    if (phys.bone_stopping_correction && phys.material_name == "bone") {
        scale *= boneStoppingCorrection(E);
    }
    if (phys.material_name == "bone") {
        scale *= lowEnergyMaterialRamp(E, phys.bone_low_energy_stopping_scale);
    }
    scale *= interpolateFaceScale(phys.primary_stopping_scale_faces, grid, E);
    return std::max(scale * weighted, Numerics::EPSILON);
}

double stragglingMassAtEnergy(double E,
                              const PhysicsParams& phys,
                              const GridParams& grid) {
    const auto composition = materialComposition(phys.material_name);
    constexpr double electron_rest_mev = 0.51099895;
    constexpr double classical_electron_radius_cm = 2.8179403262e-13;
    constexpr double avogadro = 6.02214076e23;
    const double prefactor = 4.0 * Physics::PI
                           * std::pow(classical_electron_radius_cm
                                      * electron_rest_mev, 2)
                           * avogadro;
    double beta2 = E * (E + 2.0 * 938.3)
                 / ((E + 938.3) * (E + 938.3));
    beta2 = std::max(beta2, Numerics::EPSILON);
    double weighted = 0.0;
    for (const auto& elem : composition) {
        const double I_mev = meanExcitationEV(elem.Z) * 1.0e-6;
        const double me_v2 = electron_rest_mev * beta2;
        const double log_arg = std::max(2.0 * me_v2 / I_mev,
                                        1.0 + Numerics::EPSILON);
        const double binding = 1.0
                             + 4.0 * I_mev / (3.0 * me_v2)
                             * std::log(log_arg);
        weighted += elem.weight
                  * (static_cast<double>(elem.Z) / atomicMassNumber(elem.Z))
                  * binding;
    }
    double scale = phys.straggling_scale;
    if (phys.bone_straggling_correction && phys.material_name == "bone") {
        scale *= boneStragglingCorrection(E);
    }
    if (phys.material_name == "bone") {
        scale *= lowEnergyMaterialRamp(E, phys.bone_low_energy_straggling_scale);
    }
    scale *= nearestCenterScale(phys.primary_straggling_scale_centers, grid, E);
    return std::max(scale * prefactor * weighted, 0.0);
}

double lowEnergyCrossSectionCorrection(double E) {
    constexpr double low_energy = 100.0;
    constexpr double high_energy = 230.0;
    constexpr double low_scale = 0.90;
    constexpr double high_scale = 1.00;
    if (E <= low_energy) return low_scale;
    if (E >= high_energy) return high_scale;
    const double t = (E - low_energy) / (high_energy - low_energy);
    return low_scale + t * (high_scale - low_scale);
}

double energyRampScale(double E, double low_energy, double high_energy,
                       double low_scale, double high_scale) {
    if (E <= low_energy) return low_scale;
    if (E >= high_energy) return high_scale;
    const double t = (E - low_energy) / (high_energy - low_energy);
    return low_scale + t * (high_scale - low_scale);
}
}

__global__ void reduceSumKernel(const double* in, double* block_sums, size_t n) {
    extern __shared__ double shared[];
    unsigned int tid = threadIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x * 2 + threadIdx.x;
    size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x * 2;

    double sum = 0.0;
    while (idx < n) {
        sum += in[idx];
        if (idx + blockDim.x < n) {
            sum += in[idx + blockDim.x];
        }
        idx += stride;
    }

    shared[tid] = sum;
    __syncthreads();

    for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            shared[tid] += shared[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_sums[blockIdx.x] = shared[0];
    }
}

__global__ void integratedDepthDoseKernel(
    const double* F,
    const double* f_F,
    const double* F1,
    const double* f_F1,
    const double* S_s,
    const double* sigma_c,
    const double* en,
    double* block_sums,
    int Ng,
    int nyz,
    int NmuNom,
    int Ny,
    int Nz,
    double dg,
    double du,
    double dv,
    double dy,
    double dz,
    double density,
    bool trapezoidal_yz,
    bool dose_catastrophic_loss,
    double secondary_dose_scale,
    double secondary_loss_dose_scale,
    const double* loss_dose_fraction,
    const double* loss_deposit_energy,
    size_t total
) {
    extern __shared__ double shared[];
    unsigned int tid = threadIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x * 2 + threadIdx.x;
    size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x * 2;

    double sum = 0.0;
    const long long n_per_E = static_cast<long long>(nyz) * NmuNom;

    while (idx < total) {
        for (int pass = 0; pass < 2; ++pass) {
            size_t cur = idx + static_cast<size_t>(pass) * blockDim.x;
            if (cur >= total) continue;

            int ek = static_cast<int>(cur / n_per_E);
            long long local = static_cast<long long>(cur % n_per_E);
            int spatial = static_cast<int>(local / NmuNom);
            int iy = spatial % (Ny + 1);
            int iz = spatial / (Ny + 1);
            double yz_weight = 1.0;
            if (trapezoidal_yz) {
                if (iy == 0 || iy == Ny) yz_weight *= 0.5;
                if (iz == 0 || iz == Nz) yz_weight *= 0.5;
            }
            double primary_psi1 = F[cur];
            double primary_psi2 = f_F[cur];
            double secondary_psi1 = secondary_dose_scale * F1[cur];
            double secondary_psi2 = secondary_dose_scale * f_F1[cur];
            double psi1 = primary_psi1 + secondary_psi1;
            double psi2 = primary_psi2 + secondary_psi2;

            double S_mid = 0.5 * (S_s[ek] + S_s[ek + 1]);
            double slope_weight = (S_s[ek + 1] - S_s[ek]) / 6.0;
            double dose = psi1 * S_mid * dg + psi2 * slope_weight * dg;
            if (dose_catastrophic_loss) {
                double sigma = max(sigma_c[ek], 0.0);
                double E_mid = 0.5 * (en[ek] + en[ek + 1]);
                double E_loss = loss_deposit_energy ? loss_deposit_energy[ek] : E_mid;
                double loss_psi1 = primary_psi1 +
                                   secondary_loss_dose_scale * secondary_psi1;
                double loss_psi2 = primary_psi2 +
                                   secondary_loss_dose_scale * secondary_psi2;
                dose += loss_dose_fraction[ek] *
                        (loss_psi1 * E_loss * sigma * dg
                         + loss_psi2 * (en[ek + 1] - en[ek]) * sigma * dg / 6.0);
            }

            // Leading dose term: local fluence times stopping power,
            // integrated over energy and angle, then divided by density.
            const int angle = static_cast<int>(cur % NmuNom);
            sum += yz_weight * projectedQMinusThreeHalves(angle) * dose / density;
        }
        idx += stride;
    }

    shared[tid] = sum;
    __syncthreads();

    for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            shared[tid] += shared[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_sums[blockIdx.x] = shared[0] * du * dv * dy * dz;
    }
}

__global__ void energyMomentKernel(
    const double* F,
    const double* f_F,
    const double* F1,
    const double* f_F1,
    double* moments,
    int Ng,
    int nyz,
    int NmuNom,
    int Ny, int Nz, bool trapezoidal_yz,
    double du,
    double dv,
    double dy,
    double dz
) {
    int ek = blockIdx.x;
    int tid = threadIdx.x;
    if (ek >= Ng) return;

    extern __shared__ double shared[];
    double* shared_psi1 = shared;
    double* shared_psi2 = shared + blockDim.x;

    const long long n_per_E = static_cast<long long>(nyz) * NmuNom;
    const long long base = static_cast<long long>(ek) * n_per_E;
    double sum1 = 0.0;
    double sum2 = 0.0;
    for (long long lane = tid; lane < n_per_E; lane += blockDim.x) {
        long long idx = base + lane;
        const int yz = static_cast<int>(lane / NmuNom);
        const int iy = yz / (Nz + 1), iz = yz % (Nz + 1);
        double yz_weight = 1.0;
        if (trapezoidal_yz) {
            if (iy == 0 || iy == Ny) yz_weight *= 0.5;
            if (iz == 0 || iz == Nz) yz_weight *= 0.5;
        }
        sum1 += (F[idx] + F1[idx]) * yz_weight;
        sum2 += (f_F[idx] + f_F1[idx]) * yz_weight;
    }

    shared_psi1[tid] = sum1;
    shared_psi2[tid] = sum2;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            shared_psi1[tid] += shared_psi1[tid + offset];
            shared_psi2[tid] += shared_psi2[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        double weight = du * dv * dy * dz;
        moments[2 * ek + 0] = shared_psi1[0] * weight;
        moments[2 * ek + 1] = shared_psi2[0] * weight;
    }
}

__global__ void pairDepthDoseLaneKernel(
    const double* F,
    const double* f_F,
    const double* S_s,
    const double* sigma_c,
    const double* en,
    double* block_sums,
    int Ng,
    int lanes,
    int lane_start,
    int nyz,
    int NmuNom,
    int Ny,
    int Nz,
    double dg,
    double density,
    double quadrature_weight,
    bool trapezoidal_yz,
    bool dose_catastrophic_loss,
    const double* loss_dose_fraction,
    const double* loss_deposit_energy,
    size_t total
) {
    extern __shared__ double shared[];
    unsigned int tid = threadIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x * 2 + threadIdx.x;
    size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x * 2;

    double sum = 0.0;
    while (idx < total) {
        for (int pass = 0; pass < 2; ++pass) {
            size_t cur = idx + static_cast<size_t>(pass) * blockDim.x;
            if (cur >= total) continue;

            int ek = static_cast<int>(cur / lanes);
            int global_lane = lane_start + static_cast<int>(cur % lanes);
            int spatial = (global_lane / NmuNom) % nyz;
            int iy = spatial % (Ny + 1);
            int iz = spatial / (Ny + 1);
            double yz_weight = 1.0;
            if (trapezoidal_yz) {
                if (iy == 0 || iy == Ny) yz_weight *= 0.5;
                if (iz == 0 || iz == Nz) yz_weight *= 0.5;
            }
            double S_mid = 0.5 * (S_s[ek] + S_s[ek + 1]);
            double slope_weight = (S_s[ek + 1] - S_s[ek]) / 6.0;
            double dose = F[cur] * S_mid * dg + f_F[cur] * slope_weight * dg;
            if (dose_catastrophic_loss) {
                double sigma = max(sigma_c[ek], 0.0);
                double E_mid = 0.5 * (en[ek] + en[ek + 1]);
                double E_loss = loss_deposit_energy ? loss_deposit_energy[ek] : E_mid;
                dose += loss_dose_fraction[ek] *
                        (F[cur] * E_loss * sigma * dg
                         + f_F[cur] * (en[ek + 1] - en[ek]) * sigma * dg / 6.0);
            }
            const int angle = static_cast<int>(cur % NmuNom);
            sum += yz_weight * projectedQMinusThreeHalves(angle) * dose / density;
        }
        idx += stride;
    }

    shared[tid] = sum;
    __syncthreads();

    for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            shared[tid] += shared[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_sums[blockIdx.x] = shared[0] * quadrature_weight;
    }
}

__global__ void spotDosePlaneKernel(
    const double* F,
    const double* f_F,
    const double* F1,
    const double* f_F1,
    const double* S_s,
    const double* sigma_c,
    const double* S_s1,
    const double* sigma_c1,
    const double* en,
    double* plane,
    int Ng,
    int nyz,
    int NmuNom,
    int Ny,
    int Nz,
    double dg,
    double du,
    double dv,
    double density,
    bool dose_catastrophic_loss,
    const double* loss_dose_fraction,
    const double* loss_deposit_energy
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nyz) return;

    double sum = 0.0;
    const long long n_per_E = static_cast<long long>(nyz) * NmuNom;
    for (int ek = 0; ek < Ng; ++ek) {
        double S_mid = 0.5 * (S_s[ek] + S_s[ek + 1]);
        double slope_weight = (S_s[ek + 1] - S_s[ek]) / 6.0;
        double S1_mid = 0.5 * (S_s1[ek] + S_s1[ek + 1]);
        double slope1_weight = (S_s1[ek + 1] - S_s1[ek]) / 6.0;
        long long base = static_cast<long long>(ek) * n_per_E + static_cast<long long>(s) * NmuNom;
        for (int a = 0; a < NmuNom; ++a) {
            long long idx = base + a;
            double dose = (F[idx] * S_mid * dg + f_F[idx] * slope_weight * dg
                         + F1[idx] * S1_mid * dg + f_F1[idx] * slope1_weight * dg);
            if (dose_catastrophic_loss) {
                double sigma = max(sigma_c[ek], 0.0);
                double sigma1 = max(sigma_c1[ek], 0.0);
                double E_mid = 0.5 * (en[ek] + en[ek + 1]);
                double E_loss = loss_deposit_energy ? loss_deposit_energy[ek] : E_mid;
                dose += loss_dose_fraction[ek] *
                        (F[idx] * E_loss * sigma * dg
                         + f_F[idx] * (en[ek + 1] - en[ek]) * sigma * dg / 6.0
                         + F1[idx] * E_loss * sigma1 * dg
                         + f_F1[idx] * (en[ek + 1] - en[ek]) * sigma1 * dg / 6.0);
            }
            sum += dose / density;
        }
    }
    plane[s] = sum * du * dv;
}

__global__ void energyFluxKernel(
    const double* F,
    const double* f_F,
    const double* en,
    double* block_sums,
    int Ng,
    int nyz,
    int NmuNom,
    int Ny,
    int Nz,
    double dg,
    double du,
    double dv,
    double dy,
    double dz,
    bool trapezoidal_yz,
    size_t total
) {
    extern __shared__ double shared[];
    unsigned int tid = threadIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x * 2 + threadIdx.x;
    size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x * 2;

    double sum = 0.0;
    const long long n_per_E = static_cast<long long>(nyz) * NmuNom;
    while (idx < total) {
        for (int pass = 0; pass < 2; ++pass) {
            size_t cur = idx + static_cast<size_t>(pass) * blockDim.x;
            if (cur >= total) continue;
            int ek = static_cast<int>(cur / n_per_E);
            double E_mid = 0.5 * (en[ek] + en[ek + 1]);
            double psi1 = F[cur];
            double psi2 = f_F ? f_F[cur] : 0.0;
            int spatial = static_cast<int>((cur % n_per_E) / NmuNom);
            int iy = spatial % (Ny + 1);
            int iz = spatial / (Ny + 1);
            double yz_weight = 1.0;
            if (trapezoidal_yz) {
                if (iy == 0 || iy == Ny) yz_weight *= 0.5;
                if (iz == 0 || iz == Nz) yz_weight *= 0.5;
            }
            const int angle = static_cast<int>(cur % NmuNom);
            const double angular_weight = projectedQMinusThreeHalves(angle);
            sum += yz_weight * angular_weight * (E_mid * psi1 * dg + psi2 * dg * dg / 6.0);
        }
        idx += stride;
    }

    shared[tid] = sum;
    __syncthreads();
    for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) shared[tid] += shared[tid + offset];
        __syncthreads();
    }
    if (tid == 0) {
        block_sums[blockIdx.x] = shared[0] * du * dv * dy * dz;
    }
}

// Net energy carried through the four lateral faces of the finite YZ domain.
// Positive values mean energy leaves the domain; this is the boundary term in
// the conservative IDD balance.
__global__ void lateralEnergyFluxKernel(
    const double* F,
    const double* f_F,
    const double* en,
    double* block_sums,
    int Ng,
    int nyz,
    int NmuNom,
    int Nmu,
    int Nom,
    int Ny,
    int Nz,
    double dg,
    double du,
    double dv,
    double dy,
    double dz,
    double Lu,
    double Lv,
    bool trapezoidal_yz,
    size_t total
) {
    extern __shared__ double shared[];
    const unsigned int tid = threadIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x * 2 + tid;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x * 2;
    const long long n_per_E = static_cast<long long>(nyz) * NmuNom;
    double sum = 0.0;
    while (idx < total) {
        for (int pass = 0; pass < 2; ++pass) {
            const size_t cur = idx + static_cast<size_t>(pass) * blockDim.x;
            if (cur >= total) continue;
            const int ek = static_cast<int>(cur / n_per_E);
            const double E_mid = 0.5 * (en[ek] + en[ek + 1]);
            const double psi1 = F[cur];
            const double psi2 = f_F ? f_F[cur] : 0.0;
            const double Epsi = E_mid * psi1 * dg + psi2 * dg * dg / 6.0;
            const int spatial = static_cast<int>((cur % n_per_E) / NmuNom);
            const int angle = static_cast<int>(cur % NmuNom);
            const int iy = spatial % (Ny + 1);
            const int iz = spatial / (Ny + 1);
            const int iu = angle % Nmu;
            const int iv = angle / Nmu;
            const double u = -0.5 * Lu + static_cast<double>(iu + 1) * du;
            const double v = -0.5 * Lv + static_cast<double>(iv + 1) * dv;
            double tangential_z = dz;
            double tangential_y = dy;
            if (trapezoidal_yz) {
                if (iz == 0 || iz == Nz) tangential_z *= 0.5;
                if (iy == 0 || iy == Ny) tangential_y *= 0.5;
            }
            const double angular_weight = projectedQMinusThreeHalves(angle);
            if (iy == 0) sum -= angular_weight * Epsi * u * tangential_z;
            if (iy == Ny) sum += angular_weight * Epsi * u * tangential_z;
            if (iz == 0) sum -= angular_weight * Epsi * v * tangential_y;
            if (iz == Nz) sum += angular_weight * Epsi * v * tangential_y;
        }
        idx += stride;
    }
    shared[tid] = sum;
    __syncthreads();
    for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) shared[tid] += shared[tid + offset];
        __syncthreads();
    }
    if (tid == 0) block_sums[blockIdx.x] = shared[0] * du * dv;
}

__global__ void integratedDepthDoseLiteKernel(
    const double* F,
    const double* S_s,
    const double* sigma_c,
    const double* en,
    double* block_sums,
    int Ng,
    int nyz,
    int NmuNom,
    int Ny,
    int Nz,
    double dg,
    double du,
    double dv,
    double dy,
    double dz,
    double density,
    bool trapezoidal_yz,
    bool dose_catastrophic_loss,
    const double* loss_dose_fraction,
    const double* loss_deposit_energy,
    size_t total
) {
    extern __shared__ double shared[];
    unsigned int tid = threadIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x * 2 + threadIdx.x;
    size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x * 2;

    double sum = 0.0;
    const long long n_per_E = static_cast<long long>(nyz) * NmuNom;

    while (idx < total) {
        for (int pass = 0; pass < 2; ++pass) {
            size_t cur = idx + static_cast<size_t>(pass) * blockDim.x;
            if (cur >= total) continue;

            int ek = static_cast<int>(cur / n_per_E);
            long long local = static_cast<long long>(cur % n_per_E);
            int spatial = static_cast<int>(local / NmuNom);
            int iy = spatial % (Ny + 1);
            int iz = spatial / (Ny + 1);
            double yz_weight = 1.0;
            if (trapezoidal_yz) {
                if (iy == 0 || iy == Ny) yz_weight *= 0.5;
                if (iz == 0 || iz == Nz) yz_weight *= 0.5;
            }
            double S_mid = 0.5 * (S_s[ek] + S_s[ek + 1]);
            double dose = F[cur] * S_mid * dg;
            if (dose_catastrophic_loss) {
                double E_mid = 0.5 * (en[ek] + en[ek + 1]);
                double E_loss = loss_deposit_energy ? loss_deposit_energy[ek] : E_mid;
                dose += loss_dose_fraction[ek] *
                        F[cur] * E_loss * max(sigma_c[ek], 0.0) * dg;
            }
            const int angle = static_cast<int>(cur % NmuNom);
            sum += yz_weight * projectedQMinusThreeHalves(angle) * dose / density;
        }
        idx += stride;
    }

    shared[tid] = sum;
    __syncthreads();

    for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            shared[tid] += shared[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_sums[blockIdx.x] = shared[0] * du * dv * dy * dz;
    }
}

__global__ void litePrimaryEnergyStepKernel(
    double* F,
    const double* S_s,
    const double* sigma_c,
    int Ng,
    int nyz,
    int NmuNom,
    double dt,
    double dg
) {
    const long long n_per_E = static_cast<long long>(nyz) * NmuNom;
    long long lane = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (lane >= n_per_E) return;

    double next_F = 0.0;
    for (int ek = Ng - 1; ek >= 0; --ek) {
        long long idx = static_cast<long long>(ek) * n_per_E + lane;
        double Fg = max(F[idx], 0.0);
        double sig = max(sigma_c[ek], 0.0);
        double S_lo = max(S_s[ek], 0.0);
        double S_hi = max(S_s[ek + 1], 0.0);
        double denom = 1.0 / dt + S_lo / dg + sig;
        double F_val = (Fg / dt + S_hi / dg * next_F)
                     / max(denom, Numerics::EPSILON);
        F[idx] = max(F_val, 0.0);
        next_F = F[idx];
    }
}

struct EnergyVec2 {
    double x, y;
};

struct EnergyMat2 {
    double a00, a01, a10, a11;
};

// Experimental one-sided P1 reconstruction at the low-energy outflow cell.
// Cell averages are unchanged; only the boundary-cell slope coefficient is
// replaced by the quadratic one-sided derivative through the first 3 cells.
__global__ void reconstructLowEnergyOutflowSlopeKernel(
    const double* F, double* f_F, int Ng, int lanes) {
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes || Ng < 3) return;
    const double a0 = F[lane];
    const double a1 = F[static_cast<size_t>(lanes) + lane];
    const double a2 = F[static_cast<size_t>(2) * lanes + lane];
    f_F[lane] = 0.25 * (-3.0 * a0 + 4.0 * a1 - a2);
}

__device__ __forceinline__ EnergyVec2 energyMatVec(const EnergyMat2& a,
                                                    const EnergyVec2& x) {
    return {a.a00 * x.x + a.a01 * x.y,
            a.a10 * x.x + a.a11 * x.y};
}

__device__ __forceinline__ EnergyMat2 energyMatMul(const EnergyMat2& a,
                                                    const EnergyMat2& b) {
    return {
        a.a00 * b.a00 + a.a01 * b.a10,
        a.a00 * b.a01 + a.a01 * b.a11,
        a.a10 * b.a00 + a.a11 * b.a10,
        a.a10 * b.a01 + a.a11 * b.a11
    };
}

__device__ __forceinline__ EnergyMat2 energyMatInv(const EnergyMat2& a) {
    double det = a.a00 * a.a11 - a.a01 * a.a10;
    if (fabs(det) < Numerics::EPSILON) {
        det = copysign(Numerics::EPSILON, det == 0.0 ? 1.0 : det);
    }
    const double inv_det = 1.0 / det;
    return {a.a11 * inv_det, -a.a01 * inv_det,
            -a.a10 * inv_det, a.a00 * inv_det};
}

// Eq. (15) energy operator for one group. Values outside [0, Ng) are the
// homogeneous exterior trace used at the truncated energy boundaries. The
// optional no-flux boundary only changes the strict T diffusion closure; the
// stopping-power inflow/outflow closure remains unchanged.

__constant__ int angleAuditFlatEnergy;
__device__ double angleAuditEnergyScale(int a){
 return angleAuditFlatEnergy?1.:projectedSqrtQ(a);
}
__global__ void angleAuditMoments(const double* F,const double* f,double* out,
 int ng,int na,int ny,int nz,double du,double dv,double dy,double dz){
 int g=blockIdx.x,tid=threadIdx.x,lanes=(ny+1)*(nz+1)*na;
 double v[8]={};
 for(int lane=tid;lane<lanes;lane+=blockDim.x){
  int a=lane%na,sp=lane/na,iy=sp%(ny+1),iz=sp/(ny+1);
  // Capture actual geometry even in the flat-energy experiment.
  double q=projectedQ(a),r2=q-1.;
  double w=du*dv*dy*dz*angleMeshAreaRatioDevice(a)/(q*sqrt(q));
  if(iy==0||iy==ny)w*=.5;if(iz==0||iz==nz)w*=.5;
  size_t k=static_cast<size_t>(g)*lanes+lane;
  double weights[4]={w,w*sqrt(q),w*r2,w*r2*r2};
  for(int j=0;j<4;++j){v[2*j]+=weights[j]*F[k];v[2*j+1]+=weights[j]*f[k];}
 }
 __shared__ double buf[8*256];
 for(int j=0;j<8;++j)buf[j*256+tid]=v[j];__syncthreads();
 for(int d=128;d;d/=2){if(tid<d)for(int j=0;j<8;++j)buf[j*256+tid]+=buf[j*256+tid+d];__syncthreads();}
 if(tid==0)for(int j=0;j<8;++j)out[8*g+j]=buf[j*256];
}
static void angleAuditCapture(const double* F,const double* f,int ng,int na,int ny,int nz,
 double du,double dv,double dy,double dz,const char* phase){
 static double* device=nullptr;
 if(!device)CUDA_CHECK(cudaMalloc(&device,ng*8*sizeof(double)));
 angleAuditMoments<<<ng,256>>>(F,f,device,ng,na,ny,nz,du,dv,dy,dz);
 CUDA_CHECK(cudaGetLastError());std::vector<double> host(ng*8);
 CUDA_CHECK(cudaMemcpy(host.data(),device,ng*8*sizeof(double),cudaMemcpyDeviceToHost));
 static std::ofstream end("primary_moments.bin",std::ios::binary);
 static std::ofstream before("before_angle_moments.bin",std::ios::binary);
 static std::ofstream after("after_angle_moments.bin",std::ios::binary);
 std::ofstream* file=std::string(phase)=="end"?&end:(std::string(phase)=="before"?&before:&after);
 file->write(reinterpret_cast<const char*>(host.data()),host.size()*sizeof(double));
 if(!*file)throw std::runtime_error("Cannot write angle audit");
}

__device__ __forceinline__ EnergyVec2 applyStrictEnergyOperator(
    int g, int Ng,
    const EnergyVec2& lo, const EnergyVec2& cur, const EnergyVec2& hi,
    const double* S_s, const double* sigma_c, const double* T_c,
    double dg, double density, bool t_weighted_penalty, bool include_t_terms,
    bool include_loss_terms, bool t_noflux_boundary,
    double projected_scale = 1.0) {
    density *= projected_scale;
    const double inv_h = 1.0 / max(dg, Numerics::EPSILON);
    const double inv_h2 = inv_h * inv_h;
    const double S_lo = max(S_s[g], 0.0);
    const double S_hi = max(S_s[g + 1], 0.0);
    const double sig = include_loss_terms
        ? max(sigma_c[g], 0.0) * projected_scale : 0.0;
    const double T_g = include_t_terms ? max(T_c[g], 0.0) : 0.0;
    const double T_lo = (include_t_terms && g > 0)
        ? max(T_c[g - 1], 0.0)
        : ((include_t_terms && t_noflux_boundary) ? T_g : 0.0);
    const double T_hi = (include_t_terms && g + 1 < Ng)
        ? max(T_c[g + 1], 0.0)
        : ((include_t_terms && t_noflux_boundary) ? T_g : 0.0);

    const double up = hi.x - hi.y;
    const double here = cur.x - cur.y;
    EnergyVec2 out;
    out.x = density * S_hi * inv_h * up
          - density * S_lo * inv_h * here - sig * cur.x;
    // At the low-energy face phi_g^2=-1, so the weak form gives plus signs
    // below. The printed second row of Eq. (15) shows minus signs instead.
    out.y = 3.0 * density * S_hi * inv_h * up
          + 3.0 * density * S_lo * inv_h * here
          - 3.0 * density * (S_hi + S_lo) * inv_h * cur.x
          - density * (S_hi - S_lo) * inv_h * cur.y - sig * cur.y;

    // The second term in Eq. (17): d_E((d_E T) psi).
    const double dT_hi = 0.5 * density * (T_hi - T_g) * inv_h2;
    const double dT_lo = 0.5 * density * (T_g - T_lo) * inv_h2;
    out.x += dT_hi * up - dT_lo * here;
    out.y += 3.0 * dT_hi * up + 3.0 * dT_lo * here
           - 1.5 * density * (T_hi - T_lo) * inv_h2 * cur.x;

    if (!include_t_terms) return out; // audit-only: suppress residual unweighted SIPG penalty

    // SIPG Q1/Q2 for d_E(T d_E psi), alpha=2 for the linear DG basis.
    // T_c stores group centres followed by exact group-face values; the
    // volume integral uses the average of the linear cell representation.
    constexpr double alpha = 2.0;
    const double T_face_lo = include_t_terms ? max(T_c[Ng + g], 0.0) : 0.0;
    const double T_face_hi = include_t_terms ? max(T_c[Ng + g + 1], 0.0) : 0.0;
    const double T_cell_avg = 0.5 * (T_face_lo + T_face_hi);
    const bool t_noflux_lo = include_t_terms && t_noflux_boundary && g == 0;
    const bool t_noflux_hi = include_t_terms && t_noflux_boundary && g + 1 == Ng;
    const double jump_lo = t_noflux_lo ? 0.0 : lo.x + lo.y - cur.x + cur.y;
    const double jump_hi = t_noflux_hi ? 0.0 : cur.x + cur.y - hi.x + hi.y;
    const double avg_grad_lo = t_noflux_lo ? 0.0 : T_face_lo * (lo.y + cur.y) * inv_h;
    const double avg_grad_hi = t_noflux_hi ? 0.0 : T_face_hi * (cur.y + hi.y) * inv_h;

    const double penalty_q1 = t_weighted_penalty
        ? alpha * (T_face_hi * jump_hi - T_face_lo * jump_lo) * inv_h2
        : alpha * (jump_hi - jump_lo) * inv_h;
    const double penalty_q2 = t_weighted_penalty
        ? 3.0 * alpha * (T_face_hi * jump_hi + T_face_lo * jump_lo) * inv_h2
        : 3.0 * alpha * (jump_hi + jump_lo) * inv_h;

    const double Q1 = (avg_grad_hi - avg_grad_lo) * inv_h - penalty_q1;
    const double Q2 = 3.0 * (avg_grad_hi + avg_grad_lo) * inv_h
                    // The test basis exists only in cell g, so its face
                    // derivative enters the average with a factor one half.
                    + 3.0 * (T_face_hi * jump_hi
                           + T_face_lo * jump_lo) * inv_h2
                    - 12.0 * T_cell_avg * cur.y * inv_h2
                    - penalty_q2;
    out.x += 0.5 * density * Q1;
    out.y += 0.5 * density * Q2;
    return out;
}

// Integrate the four discrete Eq. (10a) right-hand-side terms over the
// transverse and angular grids.  Each CUDA block owns one energy group and
// a contiguous lane slice, which avoids cross-group atomic contention.
// F/f_F carry one zero-padded energy halo on both sides of the active chunk.
__global__ void eq10aTermPartialKernel(
    const double* F, const double* f_F,
    const double* S_s, const double* sigma_c, const double* T_c,
    const double* sig_trg,
    double* partials,
    int global_e0, int chunk_groups, int total_groups, int lanes,
    int lane_blocks, int nyz, int n_angle, int Ny, int Nz, int Nom, int Nmu,
    double dg, double du, double dv, double density,
    double quadrature_weight, bool trapezoidal_yz,
    bool t_weighted_penalty, bool t_noflux_boundary) {
    const int local_g = blockIdx.y;
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    const int global_g = global_e0 + local_g;
    double values[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    if (local_g < chunk_groups && lane < lanes) {
        const int stored_g = local_g + 1;
        const size_t idx = static_cast<size_t>(stored_g) * lanes + lane;
        const EnergyVec2 lo{F[idx - lanes], f_F[idx - lanes]};
        const EnergyVec2 cur{F[idx], f_F[idx]};
        const EnergyVec2 hi{F[idx + lanes], f_F[idx + lanes]};
        const EnergyVec2 stopping = applyStrictEnergyOperator(
            global_g, total_groups, lo, cur, hi, S_s, sigma_c, T_c,
            dg, density, t_weighted_penalty, false, false, t_noflux_boundary);
        const EnergyVec2 full = applyStrictEnergyOperator(
            global_g, total_groups, lo, cur, hi, S_s, sigma_c, T_c,
            dg, density, t_weighted_penalty, true, true, t_noflux_boundary);
        const EnergyVec2 loss{-max(sigma_c[global_g], 0.0) * cur.x,
                              -max(sigma_c[global_g], 0.0) * cur.y};
        const EnergyVec2 straggling{full.x - stopping.x - loss.x,
                                    full.y - stopping.y - loss.y};

        const int angle = lane % n_angle;
        const int iu = angle % Nom;
        const int iv = angle / Nom;
        const size_t plane = static_cast<size_t>(stored_g) * lanes;
        const double q1_left = iu > 0 ? F[plane + lane - 1] : 0.0;
        const double q1_right = iu + 1 < Nom ? F[plane + lane + 1] : 0.0;
        const double q1_down = iv > 0 ? F[plane + lane - Nom] : 0.0;
        const double q1_up = iv + 1 < Nmu ? F[plane + lane + Nom] : 0.0;
        const double q2_left = iu > 0 ? f_F[plane + lane - 1] : 0.0;
        const double q2_right = iu + 1 < Nom ? f_F[plane + lane + 1] : 0.0;
        const double q2_down = iv > 0 ? f_F[plane + lane - Nom] : 0.0;
        const double q2_up = iv + 1 < Nmu ? f_F[plane + lane + Nom] : 0.0;
        const double D = 0.5 * density * max(sig_trg[global_g], 0.0);
        const double angle_q1 = D * ((q1_left - 2.0 * cur.x + q1_right) / (du * du)
                                    + (q1_down - 2.0 * cur.x + q1_up) / (dv * dv));
        const double angle_q2 = D * ((q2_left - 2.0 * cur.y + q2_right) / (du * du)
                                    + (q2_down - 2.0 * cur.y + q2_up) / (dv * dv));

        const int spatial = (lane / n_angle) % nyz;
        const int iy = spatial % (Ny + 1);
        const int iz = spatial / (Ny + 1);
        double yz_weight = 1.0;
        if (trapezoidal_yz) {
            if (iy == 0 || iy == Ny) yz_weight *= 0.5;
            if (iz == 0 || iz == Nz) yz_weight *= 0.5;
        }
        const double weight = yz_weight * quadrature_weight;
        values[0] = weight * angle_q1;
        values[1] = weight * stopping.x;
        values[2] = weight * loss.x;
        values[3] = weight * straggling.x;
        values[4] = weight * angle_q2;
        values[5] = weight * stopping.y;
        values[6] = weight * loss.y;
        values[7] = weight * straggling.y;
    }

    extern __shared__ double shared[];
    const int tid = threadIdx.x;
    for (int term = 0; term < 8; ++term) {
        shared[term * blockDim.x + tid] = values[term];
    }
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            for (int term = 0; term < 8; ++term) {
                shared[term * blockDim.x + tid] += shared[term * blockDim.x + tid + offset];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        const size_t out = (static_cast<size_t>(local_g) * lane_blocks + blockIdx.x) * 8;
        for (int term = 0; term < 8; ++term) partials[out + term] = shared[term * blockDim.x];
    }
}

// Eq. (24) applied to the same discrete energy operator used by the CN solve.
// The paper states the primary-proton functional only.  A secondary-source
// energy term is therefore an explicit diagnostic extension, not part of the
// literal --paper-strict IDD definition.

// Read-only energy-current and RHS moments. One block per energy group.
__global__ void ledgerMomentKernel(const double* F,const double* f,const double* source,
 const double* S,const double* sig,const double* T,double* result,
 int ng,int lanes,int na,int ny,int nz,double emin,double h,double density,
 double weight,bool penalty,bool noflux,bool operators){
 int g=blockIdx.x,tid=threadIdx.x;
 double sum[7]={0,0,0,0,0,0,0};
 for(int lane=tid;lane<lanes;lane+=blockDim.x){
  size_t k=static_cast<size_t>(g)*lanes+lane;
  int sp=lane/na,iy=sp%(ny+1),iz=sp/(ny+1),a=lane%na;
  double w=weight*projectedQMinusThreeHalves(a);
  if(iy==0||iy==ny)w*=.5;
  if(iz==0||iz==nz)w*=.5;
  double E=emin+(g+.5)*h;
  EnergyVec2 cur{F[k],f[k]};
  double moment=E*h*cur.x+h*h/6*cur.y;
  sum[0]+=w*moment; // longitudinal energy current, J psi (not q^-1 psi)
  sum[6]+=w*h*cur.x;
  if(operators){
   EnergyVec2 lo=g?EnergyVec2{F[k-lanes],f[k-lanes]}:EnergyVec2{0,0};
   EnergyVec2 hi=g+1<ng?EnergyVec2{F[k+lanes],f[k+lanes]}:EnergyVec2{0,0};
   double scale=projectedSqrtQ(a);
   auto op=applyStrictEnergyOperator(g,ng,lo,cur,hi,S,sig,T,h,density,penalty,true,true,noflux,scale);
   auto stop=applyStrictEnergyOperator(g,ng,lo,cur,hi,S,sig,T,h,density,penalty,false,false,noflux,scale);
   sum[1]-=w*(E*h*op.x+h*h/6*op.y);
   sum[2]-=w*(E*h*stop.x+h*h/6*stop.y);
   sum[3]+=w*max(sig[g],0.)*scale*moment;
   if(g==0)sum[4]+=w*density*scale*emin*max(S[0],0.)*(cur.x-cur.y);
   if(source)sum[5]+=w*E*h*source[k];
  }
 }
 __shared__ double buf[7*256];
 for(int j=0;j<7;++j)buf[j*256+tid]=sum[j];
 __syncthreads();
 for(int off=128;off;off/=2){
  if(tid<off)for(int j=0;j<7;++j)buf[j*256+tid]+=buf[j*256+tid+off];
  __syncthreads();
 }
 if(tid==0)for(int j=0;j<7;++j)result[7*g+j]=buf[j*256];
}

static std::vector<double> ledgerMoments(const double* F,const double* f,const double* source,
 const double* S,const double* sig,const double* T,int ng,int ny,int nz,int na,
 double emin,double h,double density,double weight,bool penalty,bool noflux,
 bool operators,cudaStream_t stream){
 static double* device=nullptr;
 static int allocated=0;
 if(allocated<ng*7){
  if(device)CUDA_CHECK(cudaFree(device));
  CUDA_CHECK(cudaMalloc(&device,ng*7*sizeof(double)));allocated=ng*7;
 }
 ledgerMomentKernel<<<ng,256,0,stream>>>(F,f,source,S,sig,T,device,
  ng,(ny+1)*(nz+1)*na,na,ny,nz,emin,h,density,weight,penalty,noflux,operators);
 CUDA_CHECK(cudaGetLastError());
 std::vector<double> host(ng*7),out(7,0.);
 CUDA_CHECK(cudaMemcpyAsync(host.data(),device,ng*7*sizeof(double),cudaMemcpyDeviceToHost,stream));
 CUDA_CHECK(cudaStreamSynchronize(stream));
 for(int g=0;g<ng;++g)for(int j=0;j<7;++j)out[j]+=host[7*g+j];
 return out;
}

__global__ void strictEnergyDepositionLaneKernel(
    const double* F,
    const double* f_F,
    const double* source_term,
    const double* primary_F_for_loss,
    const double* primary_f_F_for_loss,
    const double* primary_sigma_c_for_loss,
    const double* S_s,
    const double* sigma_c,
    const double* T_c,
    const double* en,
    double* block_sums,
    int Ng,
    int lanes,
    int lane_start,
    int nyz,
    int NmuNom,
    int Ny,
    int Nz,
    double dg,
    double density,
    double quadrature_weight,
    bool trapezoidal_yz,
    bool subtract_source_energy,
    bool add_source_energy,
    bool reverse_source_energy,
    bool slope_only,
    bool t_weighted_penalty,
    bool include_t_terms,
    bool include_loss_terms,
    bool t_noflux_boundary,
    const double* loss_dose_fraction,
    const double* loss_deposit_energy,
    size_t total
) {
    extern __shared__ double shared[];
    unsigned int tid = threadIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x * 2 + threadIdx.x;
    size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x * 2;
    const EnergyVec2 zero{0.0, 0.0};

    double sum = 0.0;
    while (idx < total) {
        for (int pass = 0; pass < 2; ++pass) {
            size_t cur_idx = idx + static_cast<size_t>(pass) * blockDim.x;
            if (cur_idx >= total) continue;

            int g = static_cast<int>(cur_idx / lanes);
            int lane = static_cast<int>(cur_idx % lanes);
            auto state = [&](int group) -> EnergyVec2 {
                if (group < 0 || group >= Ng) return zero;
                size_t state_idx = static_cast<size_t>(group) * lanes + lane;
                return {F[state_idx], f_F[state_idx]};
            };
            EnergyVec2 op = applyStrictEnergyOperator(
                g, Ng, state(g - 1), state(g), state(g + 1),
                S_s, sigma_c, T_c, dg, density, t_weighted_penalty,
                include_t_terms, include_loss_terms, t_noflux_boundary,
                angleAuditEnergyScale((lane_start + lane) % NmuNom));
            EnergyVec2 dose_op = op;
            const double f_loss = loss_dose_fraction[g];
            EnergyVec2 op_no_loss{};
            bool split_loss = include_loss_terms &&
                              (f_loss != 1.0 || loss_deposit_energy);
            if (split_loss) {
                op_no_loss = applyStrictEnergyOperator(
                    g, Ng, state(g - 1), state(g), state(g + 1),
                    S_s, sigma_c, T_c, dg, density, t_weighted_penalty,
                    include_t_terms, false, t_noflux_boundary,
                    angleAuditEnergyScale((lane_start + lane) % NmuNom));
            }
            if (include_loss_terms && f_loss != 1.0) {
                dose_op.x = op_no_loss.x + f_loss * (op.x - op_no_loss.x);
                dose_op.y = op_no_loss.y + f_loss * (op.y - op_no_loss.y);
            }
            if (slope_only) {
                op.x = 0.0;
                dose_op.x = 0.0;
                op_no_loss.x = 0.0;
            }

            double E_mid = 0.5 * (en[g] + en[g + 1]);
            double energy_rate = 0.0;
            if (include_loss_terms && loss_deposit_energy) {
                const double E_loss = loss_deposit_energy[g];
                const EnergyVec2 loss_op{
                    f_loss * (op.x - op_no_loss.x),
                    f_loss * (op.y - op_no_loss.y)
                };
                energy_rate = E_mid * op_no_loss.x * dg
                            + op_no_loss.y * dg * dg / 6.0
                            + E_loss * loss_op.x * dg
                            + loss_op.y * dg * dg / 6.0;
            } else {
                energy_rate = E_mid * dose_op.x * dg
                            + dose_op.y * dg * dg / 6.0;
            }
            if (source_term && subtract_source_energy) {
                energy_rate += E_mid * source_term[cur_idx] * dg;
            }
            // The revised third-part functional uses a positive source-energy
            // integral in the secondary IDD functional.
            if (source_term && add_source_energy) {
                const double source_rate = E_mid * source_term[cur_idx] * dg;
                energy_rate += reverse_source_energy ? -source_rate : source_rate;
            }
            if (primary_F_for_loss) {
                const double sig = max(primary_sigma_c_for_loss[g], 0.0)
                    * angleAuditEnergyScale((lane_start + lane) % NmuNom);
                const double primary_loss_rate =
                    E_mid * sig * primary_F_for_loss[cur_idx] * dg
                    + sig * primary_f_F_for_loss[cur_idx] * dg * dg / 6.0;
                // All report formulas add back the primary catastrophic-loss
                // integral omitted from primary IDD.  Eq.13 changes only the
                // sign of the secondary source-energy term above.
                energy_rate -= primary_loss_rate;
            }

            int global_lane = lane_start + lane;
            int spatial = (global_lane / NmuNom) % nyz;
            int iy = spatial % (Ny + 1);
            int iz = spatial / (Ny + 1);
            double yz_weight = 1.0;
            if (trapezoidal_yz) {
                if (iy == 0 || iy == Ny) yz_weight *= 0.5;
                if (iz == 0 || iz == Nz) yz_weight *= 0.5;
            }
            const int angle_weight_index = global_lane % NmuNom;
            sum -= yz_weight * projectedQMinusThreeHalves(angle_weight_index) * energy_rate / density;
        }
        idx += stride;
    }

    shared[tid] = sum;
    __syncthreads();
    for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) shared[tid] += shared[tid + offset];
        __syncthreads();
    }
    if (tid == 0) {
        block_sums[blockIdx.x] = shared[0] * quadrature_weight;
    }
}

// The same Eq. (112)/(113) energy operator as the IDD reduction, retaining
// one value per angular node after integrating energy and the transverse plane.
__device__ __forceinline__ double uvEnergyDoseRate(
    const double* F, const double* f_F, int g, int Ng, int lane, int lanes,
    int angle, const double* S_s, const double* sigma_c, const double* T_c,
    const double* en, const double* loss_dose_fraction,
    const double* loss_deposit_energy, double dg, double density,
    bool t_weighted_penalty, bool t_noflux_boundary) {
    const EnergyVec2 zero{0.0, 0.0};
    auto state = [&](int group) -> EnergyVec2 {
        if (group < 0 || group >= Ng) return zero;
        const size_t index = static_cast<size_t>(group) * lanes + lane;
        return {F[index], f_F[index]};
    };
    const EnergyVec2 lo = state(g-1), cur = state(g), hi = state(g+1);
    const double scale = angleAuditEnergyScale(angle);
    const EnergyVec2 full = applyStrictEnergyOperator(
        g, Ng, lo, cur, hi, S_s, sigma_c, T_c, dg, density,
        t_weighted_penalty, true, true, t_noflux_boundary, scale);
    const double fraction = loss_dose_fraction[g];
    const bool split = fraction != 1.0 || loss_deposit_energy;
    const EnergyVec2 no_loss = split ? applyStrictEnergyOperator(
        g, Ng, lo, cur, hi, S_s, sigma_c, T_c, dg, density,
        t_weighted_penalty, true, false, t_noflux_boundary, scale) : zero;
    const double E_mid = 0.5 * (en[g] + en[g+1]);
    if (loss_deposit_energy) {
        const double E_loss = loss_deposit_energy[g];
        return -(E_mid * no_loss.x * dg + no_loss.y * dg * dg / 6.0
                 + fraction * (E_loss * (full.x-no_loss.x) * dg
                 + (full.y-no_loss.y) * dg * dg / 6.0));
    }
    const double q1 = split ? no_loss.x + fraction * (full.x-no_loss.x) : full.x;
    const double q2 = split ? no_loss.y + fraction * (full.y-no_loss.y) : full.y;
    return -(E_mid * q1 * dg + q2 * dg * dg / 6.0);
}

__global__ void uvDosePlaneKernel(
    const double* F, const double* f_F,
    const double* F1, const double* f_F1,
    const double* primary_S, const double* primary_sigma, const double* primary_T,
    const double* secondary_S, const double* secondary_sigma, const double* secondary_T,
    const double* en, const double* loss_dose_fraction,
    const double* loss_deposit_energy, double* out,
    int Ng, int Ny, int Nz, int n_angle, double dg,
    double dy, double dz, double density, bool trapezoidal_yz,
    bool t_weighted_penalty, bool t_noflux_boundary) {
    const int angle = blockIdx.x * blockDim.x + threadIdx.x;
    if (angle >= n_angle) return;
    const int nyz = (Ny+1)*(Nz+1);
    const int lanes = nyz*n_angle;
    double primary=0.0, secondary=0.0;
    for (int g=0; g<Ng; ++g) {
        for (int spatial=0; spatial<nyz; ++spatial) {
            const int iy = spatial%(Ny+1), iz = spatial/(Ny+1);
            const double wy = trapezoidal_yz && (iy==0 || iy==Ny) ? 0.5 : 1.0;
            const double wz = trapezoidal_yz && (iz==0 || iz==Nz) ? 0.5 : 1.0;
            const int lane=spatial*n_angle+angle;
            const double weight=wy*wz*projectedQMinusThreeHalves(angle)/density;
            primary += weight*uvEnergyDoseRate(
                F,f_F,g,Ng,lane,lanes,angle,primary_S,primary_sigma,primary_T,
                en,loss_dose_fraction,loss_deposit_energy,dg,density,
                t_weighted_penalty,t_noflux_boundary);
            secondary += weight*uvEnergyDoseRate(
                F1,f_F1,g,Ng,lane,lanes,angle,secondary_S,secondary_sigma,secondary_T,
                en,loss_dose_fraction,loss_deposit_energy,dg,density,
                t_weighted_penalty,t_noflux_boundary);
        }
    }
    out[angle]=primary*dy*dz;
    out[n_angle+angle]=secondary*dy*dz;
    out[2*n_angle+angle]=out[angle]+out[n_angle+angle];
}

// mode: 0 = full Eq. (15) operator, 1 = stopping plus catastrophic loss
// (T/Q terms omitted), 2 = catastrophic loss alone.  The returned value is
// the Eq. (24) energy-deposition sign convention.
__global__ void strictEnergyComponentLaneKernel(
    const double* F,
    const double* f_F,
    const double* S_s,
    const double* sigma_c,
    const double* T_c,
    const double* en,
    double* block_sums,
    int Ng,
    int lanes,
    int lane_start,
    int nyz,
    int NmuNom,
    int Ny,
    int Nz,
    double dg,
    double density,
    double quadrature_weight,
    bool trapezoidal_yz,
    bool t_weighted_penalty,
    bool t_noflux_boundary,
    int mode,
    const double* loss_dose_fraction,
    size_t total
) {
    extern __shared__ double shared[];
    const unsigned int tid = threadIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x * 2 + tid;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x * 2;
    const EnergyVec2 zero{0.0, 0.0};
    double sum = 0.0;
    while (idx < total) {
        for (int pass = 0; pass < 2; ++pass) {
            const size_t cur_idx = idx + static_cast<size_t>(pass) * blockDim.x;
            if (cur_idx >= total) continue;
            const int g = static_cast<int>(cur_idx / lanes);
            const int lane = static_cast<int>(cur_idx % lanes);
            const size_t state_idx = static_cast<size_t>(g) * lanes + lane;
            EnergyVec2 op{};
            if (mode == 2) {
                const double sigma = max(sigma_c[g], 0.0)
                    * angleAuditEnergyScale((lane_start + lane) % NmuNom);
                const double f_loss = loss_dose_fraction[g];
                op = {-f_loss * sigma * F[state_idx],
                      -f_loss * sigma * f_F[state_idx]};
            } else {
                auto state = [&](int group) -> EnergyVec2 {
                    if (group < 0 || group >= Ng) return zero;
                    const size_t i = static_cast<size_t>(group) * lanes + lane;
                    return {F[i], f_F[i]};
                };
                op = applyStrictEnergyOperator(
                    g, Ng, state(g - 1), state(g), state(g + 1),
                    S_s, sigma_c, T_c, dg, density, t_weighted_penalty,
                    mode == 0, true, t_noflux_boundary,
                    angleAuditEnergyScale((lane_start + lane) % NmuNom));
                const double f_loss = loss_dose_fraction[g];
                if (f_loss != 1.0) {
                    const EnergyVec2 op_no_loss = applyStrictEnergyOperator(
                        g, Ng, state(g - 1), state(g), state(g + 1),
                        S_s, sigma_c, T_c, dg, density, t_weighted_penalty,
                        mode == 0, false, t_noflux_boundary,
                        angleAuditEnergyScale((lane_start + lane) % NmuNom));
                    op.x = op_no_loss.x + f_loss * (op.x - op_no_loss.x);
                    op.y = op_no_loss.y + f_loss * (op.y - op_no_loss.y);
                }
            }
            const double E_mid = 0.5 * (en[g] + en[g + 1]);
            const double energy_rate = E_mid * op.x * dg + op.y * dg * dg / 6.0;
            const int global_lane = lane_start + lane;
            const int spatial = (global_lane / NmuNom) % nyz;
            const int iy = spatial % (Ny + 1);
            const int iz = spatial / (Ny + 1);
            double yz_weight = 1.0;
            if (trapezoidal_yz) {
                if (iy == 0 || iy == Ny) yz_weight *= 0.5;
                if (iz == 0 || iz == Nz) yz_weight *= 0.5;
            }
            const int angle_weight_index = global_lane % NmuNom;
            sum -= yz_weight * projectedQMinusThreeHalves(angle_weight_index) * energy_rate / density;
        }
        idx += stride;
    }
    shared[tid] = sum;
    __syncthreads();
    for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) shared[tid] += shared[tid + offset];
        __syncthreads();
    }
    if (tid == 0) block_sums[blockIdx.x] = shared[0] * quadrature_weight;
}

__device__ __forceinline__ EnergyMat2 loadEnergyBlock(const double* factors,
                                                       int block, int g, int Ng) {
    const double* p = factors + static_cast<size_t>(block) * 4 * Ng;
    return {p[g], p[Ng + g], p[2 * Ng + g], p[3 * Ng + g]};
}

__device__ __forceinline__ void storeEnergyBlock(double* factors,
                                                  int block, int g, int Ng,
                                                  const EnergyMat2& a) {
    double* p = factors + static_cast<size_t>(block) * 4 * Ng;
    p[g] = a.a00;
    p[Ng + g] = a.a01;
    p[2 * Ng + g] = a.a10;
    p[3 * Ng + g] = a.a11;
}

__global__ void factorStrictStreamingEnergyKernel(
    double* factors,
    const double* S_s, const double* sigma_c, const double* T_c,
    int Ng, double dt, double dg, double density, bool t_weighted_penalty,
    bool t_noflux_boundary, int n_angle) {
    const int angle = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (angle >= n_angle) return;
    double* angle_factors = factors + static_cast<size_t>(angle) * 20 * Ng;
    const double projected_scale = angleAuditEnergyScale(angle);
    const EnergyVec2 zero{0.0, 0.0};
    const double half = 0.5;

    for (int g = 0; g < Ng; ++g) {
        EnergyMat2 blocks[3]{};
        for (int side = 0; side < 3; ++side) {
            EnergyVec2 v0{1.0, 0.0};
            EnergyVec2 v1{0.0, 1.0};
            EnergyVec2 lo0 = side == 0 ? v0 : zero;
            EnergyVec2 cu0 = side == 1 ? v0 : zero;
            EnergyVec2 hi0 = side == 2 ? v0 : zero;
            EnergyVec2 lo1 = side == 0 ? v1 : zero;
            EnergyVec2 cu1 = side == 1 ? v1 : zero;
            EnergyVec2 hi1 = side == 2 ? v1 : zero;
            EnergyVec2 col0 = applyStrictEnergyOperator(
                g, Ng, lo0, cu0, hi0, S_s, sigma_c, T_c, dg, density,
                t_weighted_penalty, true, true, t_noflux_boundary, projected_scale);
            EnergyVec2 col1 = applyStrictEnergyOperator(
                g, Ng, lo1, cu1, hi1, S_s, sigma_c, T_c, dg, density,
                t_weighted_penalty, true, true, t_noflux_boundary, projected_scale);
            blocks[side] = {col0.x, col1.x, col0.y, col1.y};
        }
        if (g == 0) blocks[0] = {};
        if (g + 1 == Ng) blocks[2] = {};
        storeEnergyBlock(angle_factors, 0, g, Ng, blocks[0]);
        storeEnergyBlock(angle_factors, 1, g, Ng, blocks[1]);
        storeEnergyBlock(angle_factors, 2, g, Ng, blocks[2]);

        EnergyMat2 a{-half * blocks[0].a00, -half * blocks[0].a01,
                     -half * blocks[0].a10, -half * blocks[0].a11};
        EnergyMat2 b{-half * blocks[1].a00, -half * blocks[1].a01,
                     -half * blocks[1].a10, -half * blocks[1].a11};
        b.a00 += 1.0 / dt;
        b.a11 += 1.0 / dt;
        EnergyMat2 c{-half * blocks[2].a00, -half * blocks[2].a01,
                     -half * blocks[2].a10, -half * blocks[2].a11};
        if (g > 0) {
            EnergyMat2 cp_prev = loadEnergyBlock(angle_factors, 4, g - 1, Ng);
            EnergyMat2 correction = energyMatMul(a, cp_prev);
            b.a00 -= correction.a00; b.a01 -= correction.a01;
            b.a10 -= correction.a10; b.a11 -= correction.a11;
        }
        EnergyMat2 inv_b = energyMatInv(b);
        EnergyMat2 cp = energyMatMul(inv_b, c);
        storeEnergyBlock(angle_factors, 3, g, Ng, inv_b);
        storeEnergyBlock(angle_factors, 4, g, Ng, cp);
    }
}

__global__ void strictStreamingEnergyDgCnKernel(
    const double* F_old, const double* f_old,
    double* F_new, double* f_new,
    const double* source_term, const double* source_slope, const double* factors,
    int Ng, int lanes, double dt, bool is_secondary, int n_angle) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    factors += static_cast<size_t>(lane % n_angle) * 20 * Ng;
    const EnergyVec2 zero{0.0, 0.0};
    const double inv_dt = 1.0 / dt;

    for (int g = 0; g < Ng; ++g) {
        auto old_at = [&](int group) -> EnergyVec2 {
            if (group < 0 || group >= Ng) return zero;
            long long idx = static_cast<long long>(group) * lanes + lane;
            return {F_old[idx], f_old[idx]};
        };
        EnergyVec2 lo = old_at(g - 1);
        EnergyVec2 cur = old_at(g);
        EnergyVec2 hi = old_at(g + 1);
        EnergyMat2 la = loadEnergyBlock(factors, 0, g, Ng);
        EnergyMat2 lb = loadEnergyBlock(factors, 1, g, Ng);
        EnergyMat2 lc = loadEnergyBlock(factors, 2, g, Ng);
        EnergyVec2 alo = energyMatVec(la, lo);
        EnergyVec2 bcur = energyMatVec(lb, cur);
        EnergyVec2 chi = energyMatVec(lc, hi);
        EnergyVec2 rhs{inv_dt * cur.x + 0.5 * (alo.x + bcur.x + chi.x),
                       inv_dt * cur.y + 0.5 * (alo.y + bcur.y + chi.y)};
        long long idx = static_cast<long long>(g) * lanes + lane;
        if (is_secondary && source_term) rhs.x += source_term[idx];
        if (is_secondary && source_slope) rhs.y += source_slope[idx];
        if (g > 0) {
            EnergyVec2 prev{F_new[idx - lanes], f_new[idx - lanes]};
            EnergyMat2 am{-0.5 * la.a00, -0.5 * la.a01,
                          -0.5 * la.a10, -0.5 * la.a11};
            EnergyVec2 corr = energyMatVec(am, prev);
            rhs.x -= corr.x;
            rhs.y -= corr.y;
        }
        EnergyVec2 dprime = energyMatVec(loadEnergyBlock(factors, 3, g, Ng), rhs);
        F_new[idx] = dprime.x;
        f_new[idx] = dprime.y;
    }

    EnergyVec2 next{F_new[static_cast<long long>(Ng - 1) * lanes + lane],
                    f_new[static_cast<long long>(Ng - 1) * lanes + lane]};
    for (int g = Ng - 2; g >= 0; --g) {
        long long idx = static_cast<long long>(g) * lanes + lane;
        EnergyVec2 dprime{F_new[idx], f_new[idx]};
        EnergyVec2 corr = energyMatVec(loadEnergyBlock(factors, 4, g, Ng), next);
        next = {dprime.x - corr.x, dprime.y - corr.y};
        F_new[idx] = next.x;
        f_new[idx] = next.y;
    }
}

__global__ void factorCoalescedEnergyKernel(
    double* factors,
    const double* S_s, const double* sigma_c, const double* T_c,
    int Ng, double dt, double dg, double density, bool t_weighted_penalty,
    bool t_noflux_boundary, int n_angle) {
    const int angle = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (angle >= n_angle) return;
    double* angle_factors = factors + angle;
    const double projected_scale = angleAuditEnergyScale(angle);
    const EnergyVec2 zero{0.0, 0.0};
    const double half = 0.5;

    for (int g = 0; g < Ng; ++g) {
        EnergyMat2 blocks[3]{};
        for (int side = 0; side < 3; ++side) {
            EnergyVec2 v0{1.0, 0.0};
            EnergyVec2 v1{0.0, 1.0};
            EnergyVec2 lo0 = side == 0 ? v0 : zero;
            EnergyVec2 cu0 = side == 1 ? v0 : zero;
            EnergyVec2 hi0 = side == 2 ? v0 : zero;
            EnergyVec2 lo1 = side == 0 ? v1 : zero;
            EnergyVec2 cu1 = side == 1 ? v1 : zero;
            EnergyVec2 hi1 = side == 2 ? v1 : zero;
            EnergyVec2 col0 = applyStrictEnergyOperator(
                g, Ng, lo0, cu0, hi0, S_s, sigma_c, T_c, dg, density,
                t_weighted_penalty, true, true, t_noflux_boundary, projected_scale);
            EnergyVec2 col1 = applyStrictEnergyOperator(
                g, Ng, lo1, cu1, hi1, S_s, sigma_c, T_c, dg, density,
                t_weighted_penalty, true, true, t_noflux_boundary, projected_scale);
            blocks[side] = {col0.x, col1.x, col0.y, col1.y};
        }
        if (g == 0) blocks[0] = {};
        if (g + 1 == Ng) blocks[2] = {};
        storeEnergyBlock(angle_factors, 0, g*n_angle, Ng*n_angle, blocks[0]);
        storeEnergyBlock(angle_factors, 1, g*n_angle, Ng*n_angle, blocks[1]);
        storeEnergyBlock(angle_factors, 2, g*n_angle, Ng*n_angle, blocks[2]);

        EnergyMat2 a{-half * blocks[0].a00, -half * blocks[0].a01,
                     -half * blocks[0].a10, -half * blocks[0].a11};
        EnergyMat2 b{-half * blocks[1].a00, -half * blocks[1].a01,
                     -half * blocks[1].a10, -half * blocks[1].a11};
        b.a00 += 1.0 / dt;
        b.a11 += 1.0 / dt;
        EnergyMat2 c{-half * blocks[2].a00, -half * blocks[2].a01,
                     -half * blocks[2].a10, -half * blocks[2].a11};
        if (g > 0) {
            EnergyMat2 cp_prev = loadEnergyBlock(angle_factors, 4, (g-1)*n_angle, Ng*n_angle);
            EnergyMat2 correction = energyMatMul(a, cp_prev);
            b.a00 -= correction.a00; b.a01 -= correction.a01;
            b.a10 -= correction.a10; b.a11 -= correction.a11;
        }
        EnergyMat2 inv_b = energyMatInv(b);
        EnergyMat2 cp = energyMatMul(inv_b, c);
        storeEnergyBlock(angle_factors, 3, g*n_angle, Ng*n_angle, inv_b);
        storeEnergyBlock(angle_factors, 4, g*n_angle, Ng*n_angle, cp);
    }
}

__global__ void coalescedEnergyDgCnKernel(
    const double* F_old, const double* f_old,
    double* F_new, double* f_new,
    const double* source_term, const double* source_slope, const double* factors,
    int Ng, int lanes, double dt, bool is_secondary, int n_angle) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    factors += lane % n_angle;
    const EnergyVec2 zero{0.0, 0.0};
    const double inv_dt = 1.0 / dt;

    EnergyVec2 forward_previous{0.,0.};
    EnergyVec2 lo{0.,0.},cur{F_old[lane],f_old[lane]};
    for (int g = 0; g < Ng; ++g) {
        auto old_at = [&](int group) -> EnergyVec2 {
            if (group < 0 || group >= Ng) return zero;
            long long idx = static_cast<long long>(group) * lanes + lane;
            return {F_old[idx], f_old[idx]};
        };
        EnergyVec2 hi = old_at(g + 1);
        EnergyMat2 la = loadEnergyBlock(factors, 0, g*n_angle, Ng*n_angle);
        EnergyMat2 lb = loadEnergyBlock(factors, 1, g*n_angle, Ng*n_angle);
        EnergyMat2 lc = loadEnergyBlock(factors, 2, g*n_angle, Ng*n_angle);
        EnergyVec2 alo = energyMatVec(la, lo);
        EnergyVec2 bcur = energyMatVec(lb, cur);
        EnergyVec2 chi = energyMatVec(lc, hi);
        EnergyVec2 rhs{inv_dt * cur.x + 0.5 * (alo.x + bcur.x + chi.x),
                       inv_dt * cur.y + 0.5 * (alo.y + bcur.y + chi.y)};
        long long idx = static_cast<long long>(g) * lanes + lane;
        if (is_secondary && source_term) rhs.x += source_term[idx];
        if (is_secondary && source_slope) rhs.y += source_slope[idx];
        if (g > 0) {
            EnergyVec2 prev = forward_previous;
            EnergyMat2 am{-0.5 * la.a00, -0.5 * la.a01,
                          -0.5 * la.a10, -0.5 * la.a11};
            EnergyVec2 corr = energyMatVec(am, prev);
            rhs.x -= corr.x;
            rhs.y -= corr.y;
        }
        EnergyVec2 dprime = energyMatVec(loadEnergyBlock(factors, 3, g*n_angle, Ng*n_angle), rhs);
        F_new[idx] = dprime.x;
        f_new[idx] = dprime.y;
        forward_previous=dprime; lo=cur; cur=hi;
    }

    EnergyVec2 next{F_new[static_cast<long long>(Ng - 1) * lanes + lane],
                    f_new[static_cast<long long>(Ng - 1) * lanes + lane]};
    for (int g = Ng - 2; g >= 0; --g) {
        long long idx = static_cast<long long>(g) * lanes + lane;
        EnergyVec2 dprime{F_new[idx], f_new[idx]};
        EnergyVec2 corr = energyMatVec(loadEnergyBlock(factors, 4, g*n_angle, Ng*n_angle), next);
        next = {dprime.x - corr.x, dprime.y - corr.y};
        F_new[idx] = next.x;
        f_new[idx] = next.y;
    }
}

__global__ void zeroPrimaryModalInputGroupsKernel(
    double* F,
    double* f,
    const int* input_mask,
    int Ng,
    int lanes) {
    const long long gid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(Ng) * lanes;
    if (gid >= total) return;
    const int group = static_cast<int>(gid / lanes);
    if (input_mask[group]) {
        F[gid] = 0.0;
        f[gid] = 0.0;
    }
}

__global__ void restorePrimaryModalInputGroupsKernel(
    const double* old_F,
    const double* old_f,
    double* F,
    double* f,
    const int* input_mask,
    int Ng,
    int lanes) {
    const long long gid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= static_cast<long long>(Ng) * lanes) return;
    if (input_mask[gid / lanes]) {
        F[gid] += old_F[gid];
        f[gid] += old_f[gid];
    }
}

__global__ void primaryEnergyLossModalAddKernel(
    const double* F_old,
    const double* f_old,
    double* F_new,
    double* f_new,
    const int* modal_ptr,
    const int* modal_in_idx,
    const double* modal_coeffs,
    const double* modal_survival,
    const double* sigma_c,
    int Ng,
    int lanes,
    double dt) {
    const long long gid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(Ng) * lanes;
    if (gid >= total) return;
    const int lane = static_cast<int>(gid % lanes);
    const int out_g = static_cast<int>(gid / lanes);
    const int begin = modal_ptr[out_g];
    const int end = modal_ptr[out_g + 1];
    if (begin == end) return;

    double out1 = 0.0;
    double out2 = 0.0;
    for (int p = begin; p < end; ++p) {
        const int in_g = modal_in_idx[p];
        const long long input = static_cast<long long>(in_g) * lanes + lane;
        const double attenuation = sigma_c
            ? exp(-max(sigma_c[in_g], 0.0) * dt)
            : 1.0;
        const double survived = modal_survival ? modal_survival[in_g] : 1.0;
        const double psi1 = F_old[input] * attenuation * survived;
        const double psi2 = f_old[input] * attenuation * survived;
        const double k11 = modal_coeffs[static_cast<long long>(4) * p + 0];
        const double k12 = modal_coeffs[static_cast<long long>(4) * p + 1];
        const double k21 = modal_coeffs[static_cast<long long>(4) * p + 2];
        const double k22 = modal_coeffs[static_cast<long long>(4) * p + 3];
        out1 += k11 * psi1 + k12 * psi2;
        out2 += k21 * psi1 + k22 * psi2;
    }
    const long long output = static_cast<long long>(out_g) * lanes + lane;
    F_new[output] += out1;
    f_new[output] += out2;
}

__global__ void primaryEnergyLossModalDepositLaneKernel(
    const double* F_old,
    const double* f_old,
    const int* input_mask,
    const double* modal_survival,
    const double* modal_out_energy_coeffs,
    const double* sigma_c,
    const double* loss_dose_fraction,
    double* block_sums,
    int Ng,
    int lanes,
    int lane_start,
    int nyz,
    int NmuNom,
    int Ny,
    int Nz,
    double energy_min,
    double dg,
    double density,
    double quadrature_weight,
    bool trapezoidal_yz,
    bool include_loss_terms,
    double dt,
    size_t total) {
    extern __shared__ double shared[];
    const unsigned int tid = threadIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x * 2 + tid;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x * 2;
    double sum = 0.0;
    while (idx < total) {
        for (int pass = 0; pass < 2; ++pass) {
            const size_t cur_idx = idx + static_cast<size_t>(pass) * blockDim.x;
            if (cur_idx >= total) continue;
            const int g = static_cast<int>(cur_idx / lanes);
            if (!input_mask[g]) continue;
            const int lane = static_cast<int>(cur_idx % lanes);
            const double E_mid = energy_min + (static_cast<double>(g) + 0.5) * dg;
            const double in_e_F = E_mid * dg;
            const double in_e_f = dg * dg / 6.0;
            const double out_e_F = modal_out_energy_coeffs[2 * g + 0];
            const double out_e_f = modal_out_energy_coeffs[2 * g + 1];
            const double sigma = sigma_c ? max(sigma_c[g], 0.0) : 0.0;
            const double attenuation = include_loss_terms ? exp(-sigma * dt) : 1.0;
            const double f_loss = include_loss_terms && loss_dose_fraction
                                ? loss_dose_fraction[g]
                                : 0.0;
            const double survived = modal_survival ? modal_survival[g] : 1.0;
            // The FLUKA pair survival table is a boundary-crossing survival,
            // not a scored local range-out energy ledger.  Count continuous
            // energy loss only for the crossed conditional transition; keep
            // catastrophic removal as the separate sigma_c contribution.
            const double coeff_F =
                (attenuation * survived * (in_e_F - out_e_F)
                 + f_loss * (1.0 - attenuation) * in_e_F) / dt;
            const double coeff_f =
                (attenuation * survived * (in_e_f - out_e_f)
                 + f_loss * (1.0 - attenuation) * in_e_f) / dt;
            const double energy_rate = F_old[cur_idx] * coeff_F + f_old[cur_idx] * coeff_f;

            const int global_lane = lane_start + lane;
            const int spatial = (global_lane / NmuNom) % nyz;
            const int iy = spatial % (Ny + 1);
            const int iz = spatial / (Ny + 1);
            double yz_weight = 1.0;
            if (trapezoidal_yz) {
                if (iy == 0 || iy == Ny) yz_weight *= 0.5;
                if (iz == 0 || iz == Nz) yz_weight *= 0.5;
            }
            sum += yz_weight * energy_rate / density;
        }
        idx += stride;
    }
    shared[tid] = sum;
    __syncthreads();
    for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) shared[tid] += shared[tid + offset];
        __syncthreads();
    }
    if (tid == 0) {
        block_sums[blockIdx.x] = shared[0] * quadrature_weight;
    }
}

// Dense full-memory counterpart of the streaming secondary-source assembly.
// The layout matches [energy][spatial cell][angle].
__global__ void fullSecondarySourceKernel(
    const double* F_primary, const double* f_primary, double* source,
    const double* ker_e1, const double* ker_e2, const double* ker_v,
    const int* ker_e_begin, const int* ker_e_end,
    int Ng, int nyz, int n_angle, double dg, bool paper_source_q1_only,
    bool legacy_secondary_source_dg) {
    const long long total = static_cast<long long>(Ng) * nyz * n_angle;
    const long long gid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total) return;
    const long long lanes = static_cast<long long>(nyz) * n_angle;
    const int out_g = static_cast<int>(gid / lanes);
    const long long rem = gid - static_cast<long long>(out_g) * lanes;
    const int cell = static_cast<int>(rem / n_angle);
    const int out_angle = static_cast<int>(rem - static_cast<long long>(cell) * n_angle);
    const int begin = ker_e_begin ? max(0, ker_e_begin[out_g]) : 0;
    const int end = ker_e_end ? min(Ng, ker_e_end[out_g]) : Ng;
    double q1 = 0.0;
    double q2 = 0.0;
    for (int in_g = begin; in_g < end; ++in_g) {
        const double e1 = ker_e1[static_cast<long long>(out_g) * Ng + in_g];
        const double e2 = ker_e2[static_cast<long long>(out_g) * Ng + in_g];
        if (e1 == 0.0 && e2 == 0.0) continue;
        const double* angular = ker_v + static_cast<long long>(in_g) * n_angle * n_angle;
        for (int in_angle = 0; in_angle < n_angle; ++in_angle) {
            const double w = angular[static_cast<long long>(in_angle) * n_angle + out_angle];
            if (w == 0.0) continue;
            const long long input = (static_cast<long long>(in_g) * nyz + cell) * n_angle + in_angle;
            q1 += max(F_primary[input], 0.0) * e1 * w * projectedQInv(in_angle);
            if (!paper_source_q1_only) {
                q2 += f_primary[input] * e2 * w * projectedQInv(in_angle);
            }
        }
    }
    const double source_scale = legacy_secondary_source_dg ? dg : 1.0;
    source[gid] = source_scale * (paper_source_q1_only ? q1 : q1 + q2 / 3.0);
}

__global__ void averageFullSourceKernel(double* current, const double* previous,
                                        long long count) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) current[idx] = 0.5 * (current[idx] + previous[idx]);
}

__global__ void streamingEnergyDgCnKernel(
    const double* F_old,
    const double* f_old,
    double* F_new,
    double* f_new,
    const double* source_term,
    const double* S_s,
    const double* sigma_c,
    const double* T_c,
    int Ng,
    int lanes,
    double dt,
    double dg,
    double density,
    bool use_legacy,
    bool enable_straggling,
    bool is_secondary
) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;

    const double dg2 = max(dg * dg, Numerics::EPSILON);
    auto load = [&](const double* arr, int ek) -> double {
        if (!arr || ek < 0 || ek >= Ng) return 0.0;
        return arr[static_cast<long long>(ek) * lanes + lane];
    };
    double next_F = 0.0;
    double next_f = 0.0;

    for (int ek = Ng - 1; ek >= 0; --ek) {
        long long idx = static_cast<long long>(ek) * lanes + lane;
        double Fg = F_old[idx];
        double fg = f_old ? f_old[idx] : 0.0;
        double sig = max(sigma_c[ek], 0.0);
        double S_lo = max(S_s[ek], 0.0);
        double S_hi = max(S_s[ek + 1], 0.0);
        double T_g = (enable_straggling && T_c) ? max(T_c[ek], 0.0) : 0.0;
        double T_hi = (enable_straggling && T_c && ek + 1 < Ng) ? max(T_c[ek + 1], 0.0) : 0.0;
        double T_lo = (enable_straggling && T_c && ek > 0) ? max(T_c[ek - 1], 0.0) : 0.0;
        double source = (is_secondary && source_term) ? source_term[idx] : 0.0;

        if (use_legacy) {
            double denom = 1.0 / dt + density * S_lo / dg + sig;
            double F_val = (max(Fg, 0.0) / dt + density * S_hi / dg * next_F + source)
                         / max(denom, Numerics::EPSILON);
            double denom_f = 1.0 / dt + density * S_lo / dg + sig;
            double f_val = (fg / dt + density * S_hi / dg * next_f)
                         / max(denom_f, Numerics::EPSILON);
            if (T_g > 0.0) {
                double Fhi = load(F_old, ek + 1);
                double Flo = load(F_old, ek - 1);
                double lap = max(Fhi, 0.0) - 2.0 * max(Fg, 0.0) + max(Flo, 0.0);
                F_val += 0.5 * dt * T_g / dg2 * lap;
            }
            F_new[idx] = max(F_val, 0.0);
            f_new[idx] = max(f_val, 0.0);
            next_F = F_new[idx];
            next_f = f_new[idx];
            continue;
        }

        const double p1_hi = load(F_old, ek + 1);
        const double p2_hi = load(f_old, ek + 1);
        const double p1_lo = load(F_old, ek - 1);
        const double up = p1_hi - p2_hi;
        const double cur = Fg - fg;

        const double den_F = max(1.0 / dt + 0.5 * density * S_lo / dg + 0.5 * sig,
                                 Numerics::EPSILON);
        const double inv_F = 1.0 / den_F;
        const double A = (1.5 * density * S_hi / dg) * inv_F;
        const double F_from_f = (0.5 * density * S_lo / dg) * inv_F;
        const double F_from_hi = (0.5 * density * S_hi / dg) * inv_F;
        const double strag_rhs = 0.5 * density * T_hi / dg2 * p1_hi
                               + 0.5 * density * T_lo / dg2 * p1_lo
                               - density * T_g / dg2 * Fg;
        const double common_rhs = 0.5 * density * S_hi / dg * up
                                - 0.5 * density * S_lo / dg * cur
                                - 0.5 * sig * Fg
                                + Fg / dt
                                + strag_rhs
                                + source;
        const double rhs4 = inv_F * common_rhs;

        const double rhs1e = fg / dt - 0.5 * sig * fg;
        const double rhs2e = 1.5 * density * S_hi / dg * up
                           + 1.5 * density * S_lo / dg * cur
                           - 1.5 * density * (S_lo + S_hi) / dg * Fg
                           - 0.5 * density * (S_hi - S_lo) / dg * fg;
        const double rhs3e = A * common_rhs;

        const double high2 = 1.5 * density * S_hi / dg;
        const double hi_delta = next_F - next_f;
        const double rhs = rhs1e + rhs2e - rhs3e
                         + (high2 - A * 0.5 * density * S_hi / dg) * hi_delta;
        const double coe = 1.0 / dt + 0.5 * sig
                         + 1.5 * density * S_lo / dg
                         + 0.5 * density * (S_hi - S_lo) / dg
                         + A * 0.5 * density * S_lo / dg;

        double f_val = rhs / max(coe, Numerics::EPSILON);
        double F_val = F_from_f * f_val + rhs4 + F_from_hi * hi_delta;

        F_new[idx] = F_val;
        f_new[idx] = f_val;
        next_F = F_val;
        next_f = f_val;
    }

}

__global__ void streamingEnergyDgCnChunkKernel(
    const double* F_old,
    const double* f_old,
    double* F_new,
    double* f_new,
    const double* S_s,
    const double* sigma_c,
    int energy0,
    int energy_count,
    int lanes,
    double dt,
    double dg,
    double density,
    bool use_legacy,
    double* carry_old_F,
    double* carry_old_f,
    double* carry_new_F,
    double* carry_new_f
) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;

    double old_hi_F = carry_old_F[lane];
    double old_hi_f = carry_old_f[lane];
    double next_F = carry_new_F[lane];
    double next_f = carry_new_f[lane];

    for (int local_e = energy_count - 1; local_e >= 0; --local_e) {
        const int ek = energy0 + local_e;
        const long long idx = static_cast<long long>(local_e) * lanes + lane;
        const double Fg = F_old[idx];
        const double fg = f_old[idx];
        const double sig = max(sigma_c[ek], 0.0);
        const double S_lo = max(S_s[ek], 0.0);
        const double S_hi = max(S_s[ek + 1], 0.0);

        if (use_legacy) {
            const double denom = 1.0 / dt + density * S_lo / dg + sig;
            const double F_val = (max(Fg, 0.0) / dt +
                                  density * S_hi / dg * next_F) /
                                 max(denom, Numerics::EPSILON);
            const double f_val = (fg / dt + density * S_hi / dg * next_f) /
                                 max(denom, Numerics::EPSILON);
            F_new[idx] = max(F_val, 0.0);
            f_new[idx] = max(f_val, 0.0);
            next_F = F_new[idx];
            next_f = f_new[idx];
            continue;
        }

        const double p1_hi = (local_e + 1 < energy_count)
                           ? F_old[static_cast<long long>(local_e + 1) * lanes + lane]
                           : old_hi_F;
        const double p2_hi = (local_e + 1 < energy_count)
                           ? f_old[static_cast<long long>(local_e + 1) * lanes + lane]
                           : old_hi_f;
        const double up = p1_hi - p2_hi;
        const double cur = Fg - fg;

        const double den_F = max(1.0 / dt + 0.5 * density * S_lo / dg + 0.5 * sig,
                                 Numerics::EPSILON);
        const double inv_F = 1.0 / den_F;
        const double A = (1.5 * density * S_hi / dg) * inv_F;
        const double F_from_f = (0.5 * density * S_lo / dg) * inv_F;
        const double F_from_hi = (0.5 * density * S_hi / dg) * inv_F;
        const double common_rhs = 0.5 * density * S_hi / dg * up
                                - 0.5 * density * S_lo / dg * cur
                                - 0.5 * sig * Fg
                                + Fg / dt;
        const double rhs4 = inv_F * common_rhs;

        const double rhs1e = fg / dt - 0.5 * sig * fg;
        const double rhs2e = 1.5 * density * S_hi / dg * up
                           + 1.5 * density * S_lo / dg * cur
                           - 1.5 * density * (S_lo + S_hi) / dg * Fg
                           - 0.5 * density * (S_hi - S_lo) / dg * fg;
        const double rhs3e = A * common_rhs;
        const double high2 = 1.5 * density * S_hi / dg;
        const double hi_delta = next_F - next_f;
        const double rhs = rhs1e + rhs2e - rhs3e
                         + (high2 - A * 0.5 * density * S_hi / dg) * hi_delta;
        const double coe = 1.0 / dt + 0.5 * sig
                         + 1.5 * density * S_lo / dg
                         + 0.5 * density * (S_hi - S_lo) / dg
                         + A * 0.5 * density * S_lo / dg;

        const double f_val = rhs / max(coe, Numerics::EPSILON);
        const double F_val = F_from_f * f_val + rhs4 + F_from_hi * hi_delta;
        F_new[idx] = F_val;
        f_new[idx] = f_val;
        next_F = F_val;
        next_f = f_val;
    }

    carry_old_F[lane] = F_old[lane];
    carry_old_f[lane] = f_old[lane];
    carry_new_F[lane] = F_new[lane];
    carry_new_f[lane] = f_new[lane];
}

__global__ void streamingSecondarySourceKernel(
    const double* primary_F,
    const double* primary_f,
    double* source_F,
    double* source_f,
    const double* ker_e1,
    const double* ker_e2,
    const int* ker_v_col_ptr,
    const int* ker_v_in_idx,
    const double* ker_v_values,
    const int* ker_e_begin,
    const int* ker_e_end,
    const int* ker_e_ptr,
    const int* ker_e_in_idx,
    const int* ker_e_tile_ptr,
    const int* ker_e_tile_in_idx,
    int Ng,
    int lanes,
    size_t lane0,
    int NmuNom,
    double dg,
    bool paper_source_q1_only,
    bool legacy_secondary_source_dg
) {
    long long total = static_cast<long long>(Ng) * lanes;
    long long gid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    int out_e = static_cast<int>(gid / lanes);
    int lane = static_cast<int>(gid - static_cast<long long>(out_e) * lanes);
    int out_ang = static_cast<int>((lane0 + static_cast<size_t>(lane)) % NmuNom);
    int lane_base = lane - out_ang;

    double q1 = 0.0;
    double q2 = 0.0;
    const int src_begin = ker_e_begin ? max(0, ker_e_begin[out_e]) : 0;
    const int src_end = ker_e_end ? min(Ng, ker_e_end[out_e]) : Ng;
    for (int src_e = src_begin; src_e < src_end; ++src_e) {
        double e1 = ker_e1[static_cast<long long>(out_e) * Ng + src_e];
        double e2 = ker_e2[static_cast<long long>(out_e) * Ng + src_e];
        if (e1 == 0.0 && e2 == 0.0) continue;

        const int ptr_base = src_e * (NmuNom + 1) + out_ang;
        const int begin = ker_v_col_ptr[ptr_base];
        const int end = ker_v_col_ptr[ptr_base + 1];
        for (int p = begin; p < end; ++p) {
            int src_lane = lane_base + ker_v_in_idx[p];
            if (src_lane < 0 || src_lane >= lanes) continue;
            double w = ker_v_values[p];
            long long src = static_cast<long long>(src_e) * lanes + src_lane;
            q1 += max(primary_F[src], 0.0) * e1 * w * projectedQInv(src_lane % NmuNom);
            if (!paper_source_q1_only) {
                q2 += primary_f[src] * e2 * w * projectedQInv(src_lane % NmuNom);
            }
        }
    }
    const double source_scale = legacy_secondary_source_dg ? dg : 1.0;
    source_F[gid] = source_scale * (paper_source_q1_only ? q1 : q1 + q2 / 3.0);
    if (source_f) {
        source_f[gid] = paper_source_q1_only ? 0.0 : source_scale * q2;
    }
}

template<int OUT_TILE, bool Q1_ONLY = false>
__global__ void streamingSecondarySourceTiledEnergyKernel(
    const double* primary_F,
    const double* primary_f,
    double* source_F,
    double* source_f,
    const double* ker_e1,
    const double* ker_e2,
    const int* ker_v_col_ptr,
    const int* ker_v_in_idx,
    const double* ker_v_values,
    const int* ker_e_begin,
    const int* ker_e_end,
    const int* ker_e_ptr,
    const int* ker_e_in_idx,
    const int* ker_e_tile_ptr,
    const int* ker_e_tile_in_idx,
    int Ng,
    int active_Ng,
    int lanes,
    size_t lane0,
    int NmuNom,
    double dg,
    bool paper_source_q1_only,
    bool legacy_secondary_source_dg
) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;

    const int out0 = blockIdx.y * OUT_TILE;
    const int out_count = min(OUT_TILE, active_Ng - out0);
    if (out_count <= 0) return;

    int out_ang = static_cast<int>((lane0 + static_cast<size_t>(lane)) % NmuNom);
    int lane_base = lane - out_ang;

    double q1[OUT_TILE];
    double q2[OUT_TILE];
    #pragma unroll
    for (int t = 0; t < OUT_TILE; ++t) {
        q1[t] = 0.0;
        if (!Q1_ONLY) q2[t] = 0.0;
    }

    const int tile = static_cast<int>(blockIdx.y);
    const int entry_begin = ker_e_tile_ptr ? ker_e_tile_ptr[tile] : 0;
    const int entry_end = ker_e_tile_ptr ? ker_e_tile_ptr[tile + 1] : 0;
    for (int entry = entry_begin; entry < entry_end; ++entry) {
        const int src_e = ker_e_tile_in_idx[entry];
        if (src_e >= active_Ng) continue;
        const int angle_base = src_e * (NmuNom + 1) + out_ang;
        double angular_F = 0.0;
        double angular_f = 0.0;
        for (int p = ker_v_col_ptr[angle_base]; p < ker_v_col_ptr[angle_base + 1]; ++p) {
            const int src_lane = lane_base + ker_v_in_idx[p];
            if (src_lane < 0 || src_lane >= lanes) continue;
            const double w = ker_v_values[p];
            const long long src = static_cast<long long>(src_e) * lanes + src_lane;
            angular_F += max(primary_F[src], 0.0) * w * projectedQInv(src_lane % NmuNom);
            if (!Q1_ONLY) {
                if (!paper_source_q1_only) angular_f += primary_f[src] * w;
            }
        }
        #pragma unroll
        for (int t = 0; t < OUT_TILE; ++t) {
            if (t >= out_count) continue;
            const int out_e = out0 + t;
            const double e1 = ker_e1[static_cast<long long>(out_e) * Ng + src_e];
            q1[t] += angular_F * e1;
            if (!Q1_ONLY) {
                const double e2 = ker_e2[static_cast<long long>(out_e) * Ng + src_e];
                if (!paper_source_q1_only) q2[t] += angular_f * e2;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < OUT_TILE; ++t) {
        if (t < out_count) {
            // Remark 1 projects the strict source onto Q1 from psi^1 and
            // takes Q2 approximately zero.  Keep the legacy mixed modal
            // source only outside --paper-strict for compatibility studies.
            const double source_scale = legacy_secondary_source_dg ? dg : 1.0;
            if (Q1_ONLY) {
                source_F[static_cast<long long>(out0 + t) * lanes + lane] =
                    source_scale * q1[t];
            } else {
                source_F[static_cast<long long>(out0 + t) * lanes + lane] =
                    source_scale * (paper_source_q1_only ? q1[t] : q1[t] + q2[t] / 3.0);
            }
            if (source_f) {
                if (Q1_ONLY) {
                    source_f[static_cast<long long>(out0 + t) * lanes + lane] = 0.0;
                } else {
                    source_f[static_cast<long long>(out0 + t) * lanes + lane] =
                        paper_source_q1_only ? 0.0 : source_scale * q2[t];
                }
            }
        }
    }
}

// The strict source is Q1-only, so its Crank-Nicolson time average can be
// formed before the same sparse energy/angle projection.  Keeping this as a
// Q1-only kernel avoids the register spill that made the earlier P1/P2 fused
// prototype slower than two independent source evaluations.
template<int OUT_TILE>
__global__ void streamingSecondarySourceTiledEnergyCenteredQ1Kernel(
    const double* primary_F,
    const double* primary_old_F,
    double* source_F,
    const double* ker_e1,
    const int* ker_v_col_ptr,
    const int* ker_v_in_idx,
    const double* ker_v_values,
    const int* ker_e_tile_ptr,
    const int* ker_e_tile_in_idx,
    int Ng,
    int active_Ng,
    int lanes,
    size_t lane0,
    int NmuNom,
    double dg,
    bool legacy_secondary_source_dg
) {
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;

    const int out0 = blockIdx.y * OUT_TILE;
    const int out_count = min(OUT_TILE, active_Ng - out0);
    if (out_count <= 0) return;

    const int out_ang = static_cast<int>((lane0 + static_cast<size_t>(lane)) % NmuNom);
    const int lane_base = lane - out_ang;
    double q1[OUT_TILE];
    #pragma unroll
    for (int t = 0; t < OUT_TILE; ++t) q1[t] = 0.0;

    const int tile = static_cast<int>(blockIdx.y);
    const int entry_begin = ker_e_tile_ptr[tile];
    const int entry_end = ker_e_tile_ptr[tile + 1];
    for (int entry = entry_begin; entry < entry_end; ++entry) {
        const int src_e = ker_e_tile_in_idx[entry];
        if (src_e >= active_Ng) continue;

        const int angle_base = src_e * (NmuNom + 1) + out_ang;
        double angular_F = 0.0;
        for (int p = ker_v_col_ptr[angle_base]; p < ker_v_col_ptr[angle_base + 1]; ++p) {
            const int src_lane = lane_base + ker_v_in_idx[p];
            if (src_lane < 0 || src_lane >= lanes) continue;
            const long long src = static_cast<long long>(src_e) * lanes + src_lane;
            angular_F += 0.5 * (max(primary_F[src], 0.0) +
                                max(primary_old_F[src], 0.0)) * ker_v_values[p]
                       * projectedQInv(src_lane % NmuNom);
        }
        #pragma unroll
        for (int t = 0; t < OUT_TILE; ++t) {
            if (t >= out_count) continue;
            const int out_e = out0 + t;
            q1[t] += angular_F * ker_e1[static_cast<long long>(out_e) * Ng + src_e];
        }
    }

    const double source_scale = legacy_secondary_source_dg ? dg : 1.0;
    #pragma unroll
    for (int t = 0; t < OUT_TILE; ++t) {
        if (t >= out_count) continue;
        source_F[static_cast<long long>(out0 + t) * lanes + lane] = source_scale * q1[t];
    }
}

__global__ void averageSecondarySourceKernel(double* current,
                                             const double* previous,
                                             size_t count) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) current[idx] = 0.5 * (current[idx] + previous[idx]);
}

__host__ __device__ inline double initialEnergyDensity(
    double E,
    double sigma,
    double beam_energy,
    double tail_fraction,
    double tail_offset,
    double tail_sigma
) {
    const double primary = 1.0 / sqrt(2.0 * Physics::PI) / sigma
                         * exp(-pow((E - beam_energy) / sigma / sqrt(2.0), 2));
    const double tail_mean = beam_energy + tail_offset;
    const double tail = 1.0 / sqrt(2.0 * Physics::PI) / tail_sigma
                      * exp(-pow((E - tail_mean) / tail_sigma / sqrt(2.0), 2));
    return (1.0 - tail_fraction) * primary + tail_fraction * tail;
}

__host__ __device__ inline void initialEnergyDgCoefficients(
    double center, double dg, double sigma, double beam_energy,
    double tail_fraction, double tail_offset, double tail_sigma,
    bool project, double& psi1, double& psi2) {
    if (!project) {
        psi1 = initialEnergyDensity(center, sigma, beam_energy, tail_fraction,
                                    tail_offset, tail_sigma);
        psi2 = 0.0;
        return;
    }
    // Four-point Gauss-Legendre projection onto phi1=1 and phi2=xi.
    constexpr double nodes[4] = {-0.8611363115940526, -0.3399810435848563,
                                  0.3399810435848563, 0.8611363115940526};
    constexpr double weights[4] = {0.3478548451374539, 0.6521451548625461,
                                    0.6521451548625461, 0.3478548451374539};
    psi1 = 0.0;
    psi2 = 0.0;
    for (int q = 0; q < 4; ++q) {
        double value = initialEnergyDensity(center + 0.5 * dg * nodes[q], sigma,
                                            beam_energy, tail_fraction, tail_offset,
                                            tail_sigma);
        psi1 += 0.5 * weights[q] * value;
        psi2 += 1.5 * weights[q] * nodes[q] * value;
    }
}

__global__ void initializeLiteDistributionKernel(
    double* F,
    const double* Omend,
    int Ny,
    int Nz,
    int Ng,
    int NmuNom,
    double Ly,
    double Lz,
    double dy,
    double dz,
    double dg,
    double energy_min,
    double a_1,
    double a_2,
    double sig_E,
    double beam_energy,
    double energy_tail_fraction,
    double energy_tail_offset,
    double energy_tail_sigma,
    double omega1_abs_center,
    double omega2_abs_center,
    int omega1_center_count,
    int omega2_center_count,
    double du,
    double dv,
    bool discrete_angle_delta,
    double initial_scale
) {
    long long nyz = static_cast<long long>(Ny + 1) * (Nz + 1);
    long long total = static_cast<long long>(Ng) * nyz * NmuNom;
    long long gid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    int ang = static_cast<int>(gid % NmuNom);
    long long s_total = gid / NmuNom;
    int ek = static_cast<int>(s_total / nyz);
    long long s = s_total % nyz;
    int i = static_cast<int>(s % (Ny + 1));
    int j = static_cast<int>(s / (Ny + 1));

    double y = -0.5 * Ly + i * dy;
    double z = -0.5 * Lz + j * dz;
    double omega1 = Omend[2 * ang + 0];
    double omega2 = Omend[2 * ang + 1];
    double E = (ek + 0.5) * dg + energy_min;

    double domega1 = fabs(omega1) - omega1_abs_center;
    double domega2 = fabs(omega2) - omega2_abs_center;
    double angular = exp(-a_2 * (domega1 * domega1 + domega2 * domega2));
    if (discrete_angle_delta) {
        bool selected = fabs(domega1) < 0.25 * dv && fabs(domega2) < 0.25 * du;
        angular = selected
            ? 1.0 / (omega1_center_count * omega2_center_count * du * dv)
            : 0.0;
    }
    double f1 = exp(-a_1 * (y * y + z * z)) * angular;
    double f2 = initialEnergyDensity(E, sig_E, beam_energy, energy_tail_fraction,
                                     energy_tail_offset, energy_tail_sigma);

    F[gid] = initial_scale * f1 * f2;
}

__global__ void initializeStreamingDistributionKernel(
    double* F,
    double* f_F,
    const double* Omend,
    int Ny,
    int Nz,
    int NgTotal,
    int energy_start,
    int energy_count,
    int NmuNom,
    double Ly,
    double Lz,
    double dy,
    double dz,
    double dg,
    double energy_min,
    double a_1,
    double a_2,
    double sig_E,
    double beam_energy,
    double energy_tail_fraction,
    double energy_tail_offset,
    double energy_tail_sigma,
    double omega1_abs_center,
    double omega2_abs_center,
    int omega1_center_count,
    int omega2_center_count,
    double du,
    double dv,
    bool discrete_angle_delta,
    double initial_scale,
    bool initial_energy_dg_projection
) {
    long long nyz = static_cast<long long>(Ny + 1) * (Nz + 1);
    long long chunk_total = static_cast<long long>(energy_count) * nyz * NmuNom;
    long long gid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= chunk_total) return;

    int ang = static_cast<int>(gid % NmuNom);
    long long s_total = gid / NmuNom;
    int local_ek = static_cast<int>(s_total / nyz);
    int ek = energy_start + local_ek;
    if (ek >= NgTotal) return;

    long long s = s_total % nyz;
    int i = static_cast<int>(s % (Ny + 1));
    int j = static_cast<int>(s / (Ny + 1));

    double y = -0.5 * Ly + i * dy;
    double z = -0.5 * Lz + j * dz;
    double omega1 = Omend[2 * ang + 0];
    double omega2 = Omend[2 * ang + 1];
    double E = (ek + 0.5) * dg + energy_min;

    double domega1 = fabs(omega1) - omega1_abs_center;
    double domega2 = fabs(omega2) - omega2_abs_center;
    double angular = exp(-a_2 * (domega1 * domega1 + domega2 * domega2));
    if (discrete_angle_delta) {
        bool selected = fabs(domega1) < 0.25 * dv && fabs(domega2) < 0.25 * du;
        angular = selected
            ? 1.0 / (omega1_center_count * omega2_center_count * du * dv)
            : 0.0;
    }
    double f1 = exp(-a_1 * (y * y + z * z)) * angular;
    double f2 = 0.0;
    double f2_slope = 0.0;
    initialEnergyDgCoefficients(E, dg, sig_E, beam_energy, energy_tail_fraction,
                                energy_tail_offset, energy_tail_sigma,
                                initial_energy_dg_projection, f2, f2_slope);

    F[gid] = initial_scale * f1 * f2;
    f_F[gid] = initial_scale * f1 * f2_slope;
}

void GridParams::computeDeltas() {
    dt = Lx / Nx;
    dy = Ly / Ny;
    dz = Lz / Nz;
    dg = Lg / Ng;
    // Eq. (20)-(21) use zero angular boundary values and sine-series
    // interior unknowns.  Nom indexes the u columns, Nmu indexes the v rows,
    // so the physical boundary nodes are not stored.
    du = Lu / (Nom + 1);
    dv = Lv / (Nmu + 1);
}

HostDoubleBuffer::HostDoubleBuffer()
    : ptr(nullptr), capacity(0), pinned(false) {}

HostDoubleBuffer::~HostDoubleBuffer() {
    releasePinned();
}

void HostDoubleBuffer::releasePinned() {
    if (pinned && ptr) {
        cudaFreeHost(ptr);
    }
    ptr = nullptr;
    capacity = 0;
    pinned = false;
}

void HostDoubleBuffer::resize(size_t count) {
    if (count <= capacity) {
        return;
    }
    releasePinned();
    pageable.clear();

    void* raw = nullptr;
    cudaError_t err = cudaMallocHost(&raw, count * sizeof(double));
    if (err == cudaSuccess) {
        ptr = static_cast<double*>(raw);
        capacity = count;
        pinned = true;
        return;
    }

    cudaGetLastError();
    pageable.resize(count);
    ptr = pageable.data();
    capacity = count;
    pinned = false;
}

double* HostDoubleBuffer::data() {
    return ptr;
}

BFPnSolver::BFPnSolver(const GridParams& g, const PhysicsParams& p)
    : grid(g), phys(p) {

    grid.computeDeltas();
    if (phys.lite_memory || phys.streaming_full || phys.legacy_energy || !phys.eq15_straggling) {
        throw std::invalid_argument("full projected CUDA path requires full-memory strict DG/CN/SIPG (enable eq15 straggling; disable lite/streaming/legacy modes)");
    }

    // 创建CUDA句柄
    CUBLAS_CHECK(cublasCreate(&cublas_handle));
    CUSPARSE_CHECK(cusparseCreate(&cusparse_handle));

    // 创建流
    for (int i = 0; i < 2; i++) {
        CUDA_CHECK(cudaStreamCreate(&stream_primary[i]));
    }
    CUDA_CHECK(cudaStreamCreate(&stream_secondary));
    CUDA_CHECK(cudaStreamCreate(&stream_collision));

    // 创建事件
    CUDA_CHECK(cudaEventCreate(&event_primary_ready));
    CUDA_CHECK(cudaEventCreate(&event_collision_done));

    // 创建子求解器
    angle_solver = std::make_unique<AngleDiffusionSolver>(
        grid.Nmu, grid.Nom, cublas_handle);
    transport_solver = std::make_unique<SpatialTransportSolver>(
        grid.Ny, grid.Nz, grid.dy, grid.dz);
    transport_solver->setZeroYzInflow(phys.zero_yz_inflow);
    transport_solver->setTransportLimiter(
        phys.first_order_transport ? 1 : phys.transport_limiter);
    transport_solver->setLimiterBeta(phys.transport_limiter_beta);
    transport_solver->setTransportScheme(phys.transport_scheme);
    if (!phys.streaming_full && !phys.lite_memory && !phys.energy_only) {
        angle_solver_slope = std::make_unique<AngleDiffusionSolver>(
            grid.Nmu, grid.Nom, cublas_handle);
        transport_solver_slope = std::make_unique<SpatialTransportSolver>(
            grid.Ny, grid.Nz, grid.dy, grid.dz);
        transport_solver_slope->setZeroYzInflow(phys.zero_yz_inflow);
        transport_solver_slope->setTransportLimiter(
            phys.first_order_transport ? 1 : phys.transport_limiter);
        transport_solver_slope->setLimiterBeta(phys.transport_limiter_beta);
        transport_solver_slope->setTransportScheme(phys.transport_scheme);
    }
    energy_solver = std::make_unique<EnergyDepositionSolver>(
        Numerics::MAX_BATCH_SIZE, grid.Ng, cublas_handle);
    collision_solver = std::make_unique<CollisionIntegral>(
        grid.Nmu, grid.Nom, grid.Ng, cusparse_handle);

    allocateMemory();
}

BFPnSolver::~BFPnSolver() {
    cleanupStreamingStore();

    // 自动释放设备数组

    // 销毁流和事件
    for (int i = 0; i < 2; i++) {
        cudaStreamDestroy(stream_primary[i]);
    }
    cudaStreamDestroy(stream_secondary);
    cudaStreamDestroy(stream_collision);
    cudaEventDestroy(event_primary_ready);
    cudaEventDestroy(event_collision_done);

    // 销毁句柄
    cublasDestroy(cublas_handle);
    cusparseDestroy(cusparse_handle);
}

void BFPnSolver::allocateMemory() {
    preflightMemory();

    size_t nyz = (grid.Ny + 1) * (grid.Nz + 1);
    size_t n_angle = grid.Nmu * grid.Nom;
    size_t total_size = nyz * grid.Ng * n_angle;

    if (phys.streaming_full) {
        size_t lane_chunk = std::min(
            alignedLaneChunk(static_cast<size_t>(std::max(1, phys.streaming_lane_chunk)),
                             n_angle),
            nyz * n_angle);
        size_t energy_chunk = static_cast<size_t>(std::max(1, phys.streaming_energy_chunk));
        size_t energy_chunk_size = energy_chunk * nyz * n_angle;
        size_t lane_chunk_size = static_cast<size_t>(grid.Ng) * lane_chunk;
        size_t stream_size = std::max(energy_chunk_size, lane_chunk_size);

        d_stream_F.allocate(stream_size);
        d_stream_f_F.allocate(stream_size);
        d_stream_old_F.allocate(stream_size);
        d_stream_old_f_F.allocate(stream_size);
        if (!phys.primary_energy_loss_modal_kernel_path.empty()) {
            d_stream_modal_old_F.allocate(stream_size);
            d_stream_modal_old_f.allocate(stream_size);
        }
        d_stream_primary_energy_factors.allocate(static_cast<size_t>(20) * grid.Ng * n_angle);
        d_stream_secondary_energy_factors.allocate(static_cast<size_t>(20) * grid.Ng * n_angle);
        d_stream_carry_old_F.allocate(nyz * n_angle);
        d_stream_carry_old_f.allocate(nyz * n_angle);
        d_stream_carry_new_F.allocate(nyz * n_angle);
        d_stream_carry_new_f.allocate(nyz * n_angle);
        if (!phys.primary_only) {
            d_stream_F1.allocate(stream_size);
            d_stream_f_F1.allocate(stream_size);
            d_stream_primary_F.allocate(stream_size);
            d_stream_primary_f_F.allocate(stream_size);
        }
        d_energy_moments.allocate(static_cast<size_t>(grid.Ng) * 2);

        constexpr int reduction_block_size = 256;
        size_t reduction_blocks = (stream_size + reduction_block_size * 2 - 1) /
                                  (reduction_block_size * 2);
        d_reduction_sums.allocate(reduction_blocks);
        d_reduction_scratch.allocate(reduction_blocks);
        if (phys.save_eq10a_term_history) {
            const size_t diagnostic_groups = std::min(energy_chunk,
                                                      static_cast<size_t>(grid.Ng));
            const size_t diagnostic_state = (diagnostic_groups + 2) * nyz * n_angle;
            const size_t diagnostic_lane_blocks = (nyz * n_angle + 255) / 256;
            d_eq10a_state_F.allocate(diagnostic_state);
            d_eq10a_state_f.allocate(diagnostic_state);
            d_eq10a_term_partials.allocate(8 * diagnostic_groups * diagnostic_lane_blocks);
        }

        d_y.allocate(grid.Ny + 1);
        d_z.allocate(grid.Nz + 1);
        d_en.allocate(grid.Ng + 1);
        d_Omend.allocate(n_angle * 2);
        d_utemp.allocate(n_angle);
        d_vtemp.allocate(n_angle);

        d_mu.allocate(grid.Ng * 3);
        d_sigma_c.allocate(grid.Ng);
        d_sigma_source.allocate(grid.Ng);
        d_loss_dose_fraction.allocate(grid.Ng);
        d_loss_deposit_energy.allocate(grid.Ng);
        d_S_s.allocate(grid.Ng + 1);
        d_T_c.allocate(static_cast<size_t>(2) * grid.Ng + 1);
        d_primary_sigma_c.allocate(grid.Ng);
        d_primary_S_s.allocate(grid.Ng + 1);
        d_primary_T_c.allocate(static_cast<size_t>(2) * grid.Ng + 1);
        d_sig_trg.allocate(grid.Ng);
        if (!phys.primary_only && !phys.energy_only) {
            d_ker_e.allocate(grid.Ng * grid.Ng);
            d_ker_e1.allocate(grid.Ng * grid.Ng);
            d_ker_e2.allocate(grid.Ng * grid.Ng);
            d_ker_v_col_ptr.allocate(grid.Ng * (n_angle + 1));
        }
        return;
    }

    // 分布函数
    d_F.allocate(total_size);
    if (!phys.lite_memory) {
        d_f_F.allocate(total_size);
        d_F1.allocate(total_size);
        d_f_F1.allocate(total_size);
        d_full_strict_F_new.allocate(total_size);
        d_full_strict_f_new.allocate(total_size);
        d_full_primary_strict_factors.allocate(static_cast<size_t>(20) * grid.Ng * n_angle);
        d_full_secondary_strict_factors.allocate(static_cast<size_t>(20) * grid.Ng * n_angle);
        if (!phys.primary_only) {
            const bool centered_q1_source =
                phys.eq15_straggling && !phys.legacy_energy &&
                (phys.paper_strict || phys.secondary_source_q1_only);
            d_primary_stage_F.allocate(total_size);
            if(phys.projected_source_weak_form) d_full_secondary_source=DeviceArray<double>(d_primary_stage_F.data(),total_size);
            else d_full_secondary_source.allocate(total_size);
            if (!centered_q1_source || phys.projected_source_weak_form)
                d_primary_stage_f_F.allocate(total_size);
            if (!centered_q1_source)
                d_full_secondary_source_old.allocate(total_size);
        }
    }

    constexpr int reduction_block_size = 256;
    size_t reduction_blocks = (total_size + reduction_block_size * 2 - 1) /
                              (reduction_block_size * 2);
    d_reduction_sums.allocate(reduction_blocks);
    d_reduction_scratch.allocate(reduction_blocks);
    d_energy_moments.allocate(static_cast<size_t>(grid.Ng) * 2);

    // 网格数据
    d_y.allocate(grid.Ny + 1);
    d_z.allocate(grid.Nz + 1);
    d_en.allocate(grid.Ng + 1);
    d_Omend.allocate(n_angle * 2);
    d_utemp.allocate(n_angle);
    d_vtemp.allocate(n_angle);

    // 物理量
    d_mu.allocate(grid.Ng * 3);
    d_sigma_c.allocate(grid.Ng);
    d_sigma_source.allocate(grid.Ng);
    d_loss_dose_fraction.allocate(grid.Ng);
    d_loss_deposit_energy.allocate(grid.Ng);
    d_S_s.allocate(grid.Ng + 1);
    d_T_c.allocate(static_cast<size_t>(2) * grid.Ng + 1);
    d_primary_sigma_c.allocate(grid.Ng);
    d_primary_S_s.allocate(grid.Ng + 1);
    d_primary_T_c.allocate(static_cast<size_t>(2) * grid.Ng + 1);
    d_sig_trg.allocate(grid.Ng);

    if (!phys.lite_memory && !phys.primary_only && !phys.energy_only) {
        // 内核
        d_ker_e.allocate(grid.Ng * grid.Ng);
        d_ker_e1.allocate(grid.Ng * grid.Ng);
        d_ker_e2.allocate(grid.Ng * grid.Ng);
        // Full strict path consumes only the existing sparse angular source.
        d_ker_v_col_ptr.allocate(grid.Ng * (n_angle + 1));
    }
}

void BFPnSolver::preflightMemory() const {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

    const size_t nyz = checkedMul(static_cast<size_t>(grid.Ny + 1),
                                  static_cast<size_t>(grid.Nz + 1),
                                  "Ny*Nz");
    const size_t n_angle = checkedMul(static_cast<size_t>(grid.Nmu),
                                      static_cast<size_t>(grid.Nom),
                                      "Nmu*Nom");
    const size_t total_cells = checkedMul(checkedMul(nyz, static_cast<size_t>(grid.Ng), "phase space"),
                                          n_angle,
                                          "phase space");
    const size_t one_phase_array = checkedMul(total_cells, sizeof(double), "phase-space bytes");

    // Nine persistent DG/source states, cached energy factors, compact
    // spectral operator, per-energy transport scratch and sparse source budget.
    size_t estimated = (phys.projected_source_weak_form?8:9)*one_phase_array;
    estimated += 40*static_cast<size_t>(grid.Ng)*n_angle*sizeof(double);
    estimated += (2*n_angle*n_angle+grid.Ng*n_angle)*sizeof(double);
    estimated += 6*8*nyz*n_angle*sizeof(double);
    estimated += 512ULL*1024*1024; // sparse source, reductions, BLAS scratch
    const size_t safety_margin = 256ULL*1024*1024;
    const size_t required_with_margin = estimated + safety_margin;

    std::cout << "Memory estimate:" << std::endl;
    std::cout << "  Mode: "
              << (phys.lite_memory ? "lite-memory primary-only"
                  : (phys.streaming_full ? "streaming-full out-of-core" : "full"))
              << std::endl;
    std::cout << "  One phase-space double array: " << formatGiB(one_phase_array) << std::endl;
    std::cout << "  Estimated current peak: " << formatGiB(estimated)
              << " plus safety margin " << formatGiB(safety_margin) << std::endl;
    std::cout << "  GPU memory free/total: " << formatGiB(free_bytes)
              << " / " << formatGiB(total_bytes) << std::endl;

    if (required_with_margin > free_bytes) {
        std::ostringstream msg;
        msg << "Requested grid needs about " << formatGiB(required_with_margin)
            << " with the current full phase-space layout, but only "
            << formatGiB(free_bytes) << " is free.\n"
            << "Grid was Ny=" << grid.Ny << ", Nz=" << grid.Nz
            << ", Ng=" << grid.Ng << ", Nmu=" << grid.Nmu
            << ", Nom=" << grid.Nom << ".\n"
            << "On a 16 GB GPU, use for example:\n"
            << "  --ny 20 --nz 20 --nmu 20 --nom 20\n"
            << "or\n"
            << "  --ny 40 --nz 40 --nmu 11 --nom 11\n"
            << "For a memory-light primary-only paper-grid development run, add --lite-memory.\n"
            << "For out-of-core full-mode development, add --streaming-full.\n"
            << "A full paper-equivalent grid still requires a streaming/chunked implementation.";
        throw std::runtime_error(msg.str());
    }
}

void BFPnSolver::initialize(const std::string& data_path) {
    struct CrossSectionTables {
        std::vector<double> mu;
        std::vector<double> sigma;
        std::string mu_path;
        std::string sigma_path;
        std::string mu_load_note;
        std::string sigma_load_note;
        int raw_mu_file_rows = 0;
        int raw_mu_rows = 0;
        int sigma_rows = 0;
    };

    auto dataPathForMaterial = [&](const std::string& material) {
        if (material.empty() || material == phys.material_name) {
            return data_path;
        }
        const size_t slash = data_path.find_last_of("/\\");
        if (slash == std::string::npos) {
            return material;
        }
        return data_path.substr(0, slash + 1) + material;
    };

    auto loadTables = [&](const std::string& table_path) {
        CrossSectionTables tables;
        tables.mu.assign(static_cast<size_t>(grid.Ng) * 3, 0.0);
        tables.sigma.assign(grid.Ng, 0.0);

        tables.mu_path = table_path + "/data_cross.txt";
        std::ifstream mu_file(tables.mu_path);
        if (!mu_file) {
            const size_t slash = table_path.find_last_of("/\\");
            const std::string material =
                table_path.substr(slash == std::string::npos ? 0 : slash + 1);
            if (material == "bone" || material == "air") {
                tables.mu_path = table_path + "/data_" + material.substr(0, 1) + ".txt";
                mu_file.clear();
                mu_file.open(tables.mu_path);
            }
        }
        if (!mu_file) {
            throw std::runtime_error("Cannot open scattering data file in " + table_path);
        }

        std::vector<double> raw_mu;
        double mu0 = 0.0, mu1 = 0.0, mu2 = 0.0;
        while (mu_file >> mu0 >> mu1 >> mu2) {
            raw_mu.push_back(mu0);
            raw_mu.push_back(mu1);
            raw_mu.push_back(mu2);
        }
        tables.raw_mu_file_rows = static_cast<int>(raw_mu.size() / 3);
        tables.raw_mu_rows = tables.raw_mu_file_rows;
        if (tables.raw_mu_rows < 2) {
            throw std::runtime_error("Scattering data " + tables.mu_path +
                                     " has only " + std::to_string(tables.raw_mu_rows) +
                                     " rows; need at least 2");
        }
        if (phys.scattering_table_rows > 0) {
            if (phys.scattering_table_rows < 2 ||
                phys.scattering_table_rows > tables.raw_mu_rows) {
                throw std::runtime_error(
                    "Requested " + std::to_string(phys.scattering_table_rows) +
                    " scattering-table rows from " + tables.mu_path + ", which has " +
                    std::to_string(tables.raw_mu_rows));
            }
            tables.raw_mu_rows = phys.scattering_table_rows;
            raw_mu.resize(static_cast<size_t>(tables.raw_mu_rows) * 3);
        }

        tables.mu_load_note = "direct";
        if ((tables.raw_mu_rows == grid.Ng || tables.raw_mu_rows == grid.Ng - 1) &&
            std::abs(grid.energy_min - 1.0) < 1.0e-12) {
            const int rows_to_copy = std::min(tables.raw_mu_rows, grid.Ng);
            std::copy(raw_mu.begin(),
                      raw_mu.begin() + static_cast<size_t>(rows_to_copy) * 3,
                      tables.mu.begin());
        } else {
            const int source_groups = tables.raw_mu_rows + 1;
            const double source_dg = grid.Lg / source_groups;
            for (int ek = 0; ek < grid.Ng - 1; ++ek) {
                const double E = (ek + 0.5) * grid.dg + grid.energy_min;
                double pos = (E - 1.0) / source_dg - 0.5;
                pos = std::max(0.0,
                               std::min(pos, static_cast<double>(tables.raw_mu_rows - 1)));
                const int lo = static_cast<int>(std::floor(pos));
                const int hi = std::min(lo + 1, tables.raw_mu_rows - 1);
                const double frac = pos - lo;
                for (int c = 0; c < 3; ++c) {
                    const double a = raw_mu[lo * 3 + c];
                    const double b = raw_mu[hi * 3 + c];
                    tables.mu[ek * 3 + c] = (1.0 - frac) * a + frac * b;
                }
            }
            tables.mu_load_note = "resampled from " +
                                  std::to_string(tables.raw_mu_rows) +
                                  " rows to " + std::to_string(grid.Ng) + " rows";
        }

        tables.sigma_path = table_path + "/cross_total.txt";
        std::ifstream sigma_file(tables.sigma_path);
        if (!sigma_file) {
            throw std::runtime_error("Cannot open total cross-section file " +
                                     tables.sigma_path);
        }
        std::vector<double> raw_sigma_table;
        double sigma_value = 0.0;
        while (sigma_file >> sigma_value) {
            raw_sigma_table.push_back(sigma_value);
        }
        tables.sigma_rows = static_cast<int>(raw_sigma_table.size());
        if (tables.sigma_rows < 2) {
            throw std::runtime_error("Total cross-section data " + tables.sigma_path +
                                     " has " + std::to_string(tables.sigma_rows) +
                                     " rows; need at least 2");
        }
        tables.sigma_load_note = "direct";
        if (tables.sigma_rows == grid.Ng &&
            std::abs(grid.energy_min - 1.0) < 1.0e-12) {
            tables.sigma = raw_sigma_table;
        } else {
            const double source_dg = grid.Lg / tables.sigma_rows;
            for (int ek = 0; ek < grid.Ng; ++ek) {
                const double E = (ek + 0.5) * grid.dg + grid.energy_min;
                double pos = (E - 1.0) / source_dg - 0.5;
                pos = std::max(0.0,
                               std::min(pos, static_cast<double>(tables.sigma_rows - 1)));
                const int lo = static_cast<int>(std::floor(pos));
                const int hi = std::min(lo + 1, tables.sigma_rows - 1);
                tables.sigma[ek] = (1.0 - (pos - lo)) * raw_sigma_table[lo]
                                 + (pos - lo) * raw_sigma_table[hi];
            }
            tables.sigma_load_note = "resampled from " +
                                     std::to_string(tables.sigma_rows) +
                                     " rows to " + std::to_string(grid.Ng) + " rows";
        }
        return tables;
    };

    const std::string secondary_material =
        phys.secondary_material_name.empty()
            ? phys.material_name
            : phys.secondary_material_name;
    const std::string secondary_data_path =
        phys.secondary_data_path.empty()
            ? dataPathForMaterial(secondary_material)
            : phys.secondary_data_path;
    CrossSectionTables primary_tables = loadTables(data_path);
    CrossSectionTables source_tables =
        secondary_data_path == data_path ? primary_tables : loadTables(secondary_data_path);

    if (!phys.primary_only && !phys.energy_only && secondary_data_path == data_path) {
        std::cerr << "Warning: secondary/source tables are the same as "
                  << "primary/loss tables. Provide --secondary-data with an "
                  << "independently defined source table for physical validation."
                  << std::endl;
    }

    std::vector<double> h_mu = source_tables.mu;
    std::vector<double> h_sigma_c = primary_tables.sigma;
    std::vector<double> h_sigma_source_base = source_tables.sigma;

    auto printTables = [](const std::string& label, const CrossSectionTables& tables, int Ng) {
        const int zero_filled_mu_rows = tables.mu_load_note == "direct"
            ? Ng - std::min(tables.raw_mu_rows, Ng)
            : 0;
        std::cout << label << " scattering data: " << tables.mu_path << " ("
                  << tables.raw_mu_rows << " explicit rows, "
                  << zero_filled_mu_rows << " zero-filled, "
                  << tables.mu_load_note;
        if (tables.raw_mu_rows != tables.raw_mu_file_rows) {
            std::cout << ", prefix of " << tables.raw_mu_file_rows << " file rows";
        }
        std::cout << ")\n"
                  << label << " total cross sections: " << tables.sigma_path << " ("
                  << tables.sigma_rows << " rows, " << tables.sigma_load_note << ")"
                  << std::endl;
    };
    printTables("Primary/loss", primary_tables, grid.Ng);
    if (secondary_data_path != data_path) {
        printTables("Secondary/source", source_tables, grid.Ng);
        // Print representative high-energy P1/P2 values so candidate-table
        // runs can be verified from the solver log before comparing IDD.
        std::cout << "Secondary/source kernel probes:";
        for (double probe_energy : {200.0, 210.0, 220.0}) {
            const int probe_group = std::max(
                0, std::min(static_cast<int>((probe_energy - grid.energy_min) / grid.dg), grid.Ng - 1));
            const double probe_mid = (probe_group + 0.5) * grid.dg + grid.energy_min;
            std::cout << " E" << probe_energy << "(g" << probe_group
                      << ",mid=" << probe_mid << ")=[P2a="
                      << h_mu[static_cast<size_t>(probe_group) * 3]
                      << ",P2b=" << h_mu[static_cast<size_t>(probe_group) * 3 + 1]
                      << ",P1scale=" << h_mu[static_cast<size_t>(probe_group) * 3 + 2]
                      << "]";
        }
        std::cout << std::endl;
    }

    if (phys.scattering_smoothing_window > 0) {
        const int radius = phys.scattering_smoothing_window / 2;
        const std::vector<double> raw_mu_groups = h_mu;
        for (int group = 0; group < grid.Ng; ++group) {
            const int first = std::max(0, group - radius);
            const int last = std::min(grid.Ng - 1, group + radius);
            const int count = last - first + 1;
            for (int component = 0; component < 3; ++component) {
                double sum = 0.0;
                for (int sample = first; sample <= last; ++sample) {
                    sum += raw_mu_groups[static_cast<size_t>(sample) * 3 + component];
                }
                h_mu[static_cast<size_t>(group) * 3 + component] = sum / count;
            }
        }
        std::cout << "Secondary-kernel parameter smoothing: centred "
                  << phys.scattering_smoothing_window << "-group window" << std::endl;
    }

    const std::vector<double> raw_sigma_c = h_sigma_c;
    const std::vector<double> raw_sigma_source = h_sigma_source_base;
    if (phys.calibrate_cross_sections) {
        for (auto& s : h_sigma_c) s *= 0.9;
        for (auto& s : h_sigma_source_base) s *= 0.9;
        for (int i = 401; i < 444 && i < grid.Ng; i++) {
            h_sigma_c[i] -= 0.0002 * (0.5 + 0.5 * (i - 401));
            h_sigma_source_base[i] -= 0.0002 * (0.5 + 0.5 * (i - 401));
        }
    }
    if (phys.low_energy_cross_section_correction) {
        for (int i = 0; i < grid.Ng; ++i) {
            const double E_mid = (i + 0.5) * grid.dg + grid.energy_min;
            h_sigma_c[i] *= lowEnergyCrossSectionCorrection(E_mid);
            h_sigma_source_base[i] *= lowEnergyCrossSectionCorrection(E_mid);
        }
    }

    std::vector<double> h_sigma_loss =
        (phys.secondary_loss_from_secondary_data && secondary_data_path != data_path)
            ? h_sigma_source_base : h_sigma_c;
    std::vector<double> h_sigma_source = h_sigma_source_base;
    for (auto& s : h_sigma_loss) {
        s *= phys.sigma_loss_scale;
    }
    for (auto& s : h_sigma_source) {
        s *= phys.sigma_source_scale;
    }
    if (phys.low_energy_loss_correction) {
        for (int i = 0; i < grid.Ng; ++i) {
            const double E_mid = (i + 0.5) * grid.dg + grid.energy_min;
            h_sigma_loss[i] *= lowEnergyCrossSectionCorrection(E_mid);
        }
    }
    if (phys.loss_energy_ramp) {
        for (int i = 0; i < grid.Ng; ++i) {
            const double E_mid = (i + 0.5) * grid.dg + grid.energy_min;
            h_sigma_loss[i] *= energyRampScale(
                E_mid, phys.loss_ramp_low_energy, phys.loss_ramp_high_energy,
                phys.loss_ramp_low_scale, phys.loss_ramp_high_scale);
        }
    }
    if (phys.source_energy_ramp) {
        for (int i = 0; i < grid.Ng; ++i) {
            const double E_mid = (i + 0.5) * grid.dg + grid.energy_min;
            h_sigma_source[i] *= energyRampScale(
                E_mid, phys.source_ramp_low_energy, phys.source_ramp_high_energy,
                phys.source_ramp_low_scale, phys.source_ramp_high_scale);
        }
    }
    std::vector<double> h_sigma_primary = h_sigma_loss;
    if (!phys.primary_rangeout_removal_centers.empty()) {
        if (phys.primary_rangeout_removal_centers.size() !=
            static_cast<size_t>(grid.Ng)) {
            throw std::runtime_error("primary_rangeout_removal_centers size does not match Ng");
        }
        double max_sigma_range = 0.0;
        for (int i = 0; i < grid.Ng; ++i) {
            const double sigma_range =
                std::max(0.0, phys.primary_rangeout_removal_centers[static_cast<size_t>(i)]);
            h_sigma_primary[static_cast<size_t>(i)] += sigma_range;
            max_sigma_range = std::max(max_sigma_range, sigma_range);
        }
        std::cout << "Primary range-out removal enabled: max sigma_range="
                  << max_sigma_range
                  << " cm^-1; secondary source table unchanged" << std::endl;
    }

    const int beam_group = std::max(0, std::min(
        static_cast<int>((phys.beam_energy - grid.energy_min) / grid.dg), grid.Ng - 1));
    const double beam_group_energy = (beam_group + 0.5) * grid.dg + grid.energy_min;
    std::cout << "Beam-energy sigma_c: group=" << beam_group
              << ", E_mid=" << beam_group_energy << " MeV"
              << ", fitted=" << raw_sigma_c[beam_group]
              << ", base=" << h_sigma_c[beam_group]
              << ", loss=" << h_sigma_loss[beam_group]
              << ", primary_loss=" << h_sigma_primary[beam_group]
              << ", source=" << h_sigma_source[beam_group];
    if (secondary_data_path != data_path) {
        std::cout << " (source fitted=" << raw_sigma_source[beam_group]
                  << ", material=" << secondary_material << ")";
    }
    std::cout << std::endl;

    d_mu.copyFromHost(h_mu.data(), grid.Ng * 3);
    d_sigma_c.copyFromHost(h_sigma_loss.data(), grid.Ng);
    d_primary_sigma_c.copyFromHost(h_sigma_primary.data(), grid.Ng);
    d_sigma_source.copyFromHost(h_sigma_source.data(), grid.Ng);
    std::vector<double> h_loss_dose_fraction(grid.Ng, phys.loss_dose_fraction);
    if (!phys.loss_dose_fraction_table.empty()) {
        if (phys.loss_dose_fraction_table.size() != static_cast<size_t>(grid.Ng)) {
            throw std::runtime_error("loss_dose_fraction_table size does not match Ng");
        }
        h_loss_dose_fraction = phys.loss_dose_fraction_table;
    }
    d_loss_dose_fraction.copyFromHost(h_loss_dose_fraction.data(), grid.Ng);

    std::vector<double> h_loss_deposit_energy(grid.Ng);
    for (int i = 0; i < grid.Ng; ++i) {
        h_loss_deposit_energy[i] = (i + 0.5) * grid.dg + grid.energy_min;
    }
    if (!phys.loss_deposit_energy_table.empty()) {
        if (phys.loss_deposit_energy_table.size() != static_cast<size_t>(grid.Ng)) {
            throw std::runtime_error("loss_deposit_energy_table size does not match Ng");
        }
        h_loss_deposit_energy = phys.loss_deposit_energy_table;
        const auto minmax = std::minmax_element(h_loss_deposit_energy.begin(),
                                                h_loss_deposit_energy.end());
        std::cout << "Loaded catastrophic-loss local deposit energy table: min="
                  << *minmax.first << " MeV, max=" << *minmax.second << " MeV"
                  << std::endl;
    }
    d_loss_deposit_energy.copyFromHost(h_loss_deposit_energy.data(), grid.Ng);

    // 初始化网格
    std::vector<double> h_y(grid.Ny + 1), h_z(grid.Nz + 1), h_en(grid.Ng + 1);
    for (int i = 0; i <= grid.Ny; i++) h_y[i] = -0.5 * grid.Ly + i * grid.dy;
    for (int i = 0; i <= grid.Nz; i++) h_z[i] = -0.5 * grid.Lz + i * grid.dz;
    for (int i = 0; i <= grid.Ng; i++) h_en[i] = i * grid.dg + grid.energy_min;

    d_y.copyFromHost(h_y.data(), grid.Ny + 1);
    d_z.copyFromHost(h_z.data(), grid.Nz + 1);
    d_en.copyFromHost(h_en.data(), grid.Ng + 1);

    // 初始化角度方向
    int n_angle = grid.Nmu * grid.Nom;
    std::vector<double> h_Omend(n_angle * 2);
    std::vector<double> h_utemp(n_angle), h_vtemp(n_angle);
    std::vector<double> u(grid.Nom), v(grid.Nmu);

    for (int i = 0; i < grid.Nom; i++) u[i] = angleMeshNode(i+1,grid.Nom,grid.du);
    for (int j = 0; j < grid.Nmu; j++) v[j] = angleMeshNode(j+1,grid.Nmu,grid.dv);

    if (!u.empty() && !v.empty()) {
        std::cout << "Angular grid: zero-boundary interior nodes"
                  << ", u=[" << u.front() << ", " << u.back() << "]"
                  << ", v=[" << v.front() << ", " << v.back() << "]"
                  << ", du=" << grid.du << ", dv=" << grid.dv << std::endl;
    }

    for (int j = 0; j < grid.Nmu; j++) {
        for (int i = 0; i < grid.Nom; i++) {
            int idx = j * grid.Nom + i;
            h_Omend[idx*2] = u[i];
            h_Omend[idx*2+1] = v[j];
            h_utemp[idx] = 2.0 * cos(Physics::PI * (i + 1) / (grid.Nom + 1)) - 2.0;
            h_vtemp[idx] = 2.0 * cos(Physics::PI * (j + 1) / (grid.Nmu + 1)) - 2.0;
        }
    }

    double omega1_abs_center = std::numeric_limits<double>::max();
    double omega2_abs_center = std::numeric_limits<double>::max();
    for (int idx = 0; idx < n_angle; ++idx) {
        omega1_abs_center = std::min(omega1_abs_center, std::abs(h_Omend[idx * 2 + 0]));
        omega2_abs_center = std::min(omega2_abs_center, std::abs(h_Omend[idx * 2 + 1]));
    }
    std::cout << "Discrete beam angle center: |omega_y|=" << omega1_abs_center
              << ", |omega_z|=" << omega2_abs_center << std::endl;

    d_Omend.copyFromHost(h_Omend.data(), n_angle * 2);
    d_utemp.copyFromHost(h_utemp.data(), n_angle);
    d_vtemp.copyFromHost(h_vtemp.data(), n_angle);

    // 计算物理量
    computeStoppingPower();
    computeStraggling();
    computeTransportCrossSection();

    if (!phys.primary_energy_loss_modal_kernel_path.empty()) {
        initializePrimaryEnergyLossModalKernel();
    }

    if (!phys.lite_memory && !phys.primary_only && !phys.energy_only) {
        // 初始化内核
        initializeKernels();
    }

    // 初始化分布
    initializeDistribution();

    if (!phys.lite_memory) {
        // 初始化子求解器
        angle_solver->initializeDiffusionFactor(d_sig_trg.data(), grid.du, grid.dv, grid.dt,
                                                phys.density);
        if (angle_solver_slope) {
            angle_solver_slope->initializeDiffusionFactor(
                d_sig_trg.data(), grid.du, grid.dv, grid.dt, phys.density);
        }
    }
}

void BFPnSolver::computeStoppingPower() {
    std::vector<double> h_S_s(grid.Ng + 1);
    std::vector<double> h_primary_S_s(grid.Ng + 1);
    const auto composition = materialComposition(phys.material_name);

    for (int i = 0; i <= grid.Ng; i++) {
        double E = i * grid.dg + grid.energy_min;

        // Eq. (26) element stopping powers mixed by the Table 1 mass
        // fractions. betheStoppingElement includes the standard Z/A mass
        // normalization required by the stated MeV cm^2/g units.
        double weighted = 0.0;
        for (const auto& elem : composition) {
            weighted += elem.weight * betheStoppingElement(E, elem.Z);
        }

        double baseline_scale = 1.0;
        if (phys.bone_stopping_correction && phys.material_name == "bone") {
            baseline_scale *= boneStoppingCorrection(E);
        }
        if (phys.material_name == "bone") {
            baseline_scale *= lowEnergyMaterialRamp(
                E, phys.bone_low_energy_stopping_scale);
        }
        double primary_scale = 1.0;
        if (phys.primary_bone_stopping_correction &&
            phys.material_name == "bone") {
            primary_scale *= boneStoppingCorrection(E);
        }
        if (phys.material_name == "bone") {
            primary_scale *= lowEnergyMaterialRamp(
                E, phys.primary_bone_low_energy_stopping_scale);
        }
        if (!phys.primary_stopping_scale_faces.empty()) {
            if (phys.primary_stopping_scale_faces.size()
                    != static_cast<size_t>(grid.Ng) + 1) {
                throw std::runtime_error(
                    "primary_stopping_scale_faces size does not match Ng+1");
            }
            primary_scale *= phys.primary_stopping_scale_faces[static_cast<size_t>(i)];
        }
        h_S_s[i] = phys.stopping_power_scale * weighted * baseline_scale;
        h_primary_S_s[i] = phys.primary_stopping_power_scale
                         * weighted * primary_scale;
        if (!phys.stopping_absolute_mass_faces.empty()) {
            if (phys.stopping_absolute_mass_faces.size() != static_cast<size_t>(grid.Ng) + 1) {
                throw std::runtime_error("Absolute stopping table does not match Ng+1");
            }
            h_S_s[i] = phys.stopping_absolute_mass_faces[static_cast<size_t>(i)];
            h_primary_S_s[i] = h_S_s[i];
        }
    }

    if (!phys.stopping_absolute_mass_faces.empty()) {
        std::ofstream audit("stopping_faces_audit.csv");
        if (!audit) throw std::runtime_error("Cannot write stopping_faces_audit.csv");
        audit << "energy_MeV,primary_stopping_MeV_per_cm,secondary_stopping_MeV_per_cm" << std::endl;
        audit << std::setprecision(17);
        for (int i = 0; i <= grid.Ng; ++i) {
            audit << grid.energy_min + i * grid.dg << ","
                  << phys.energy_density * h_primary_S_s[i] << ","
                  << phys.energy_density * h_S_s[i] << std::endl;
        }
    }
    d_S_s.copyFromHost(h_S_s.data(), grid.Ng + 1);
    d_primary_S_s.copyFromHost(h_primary_S_s.data(), grid.Ng + 1);
}

void BFPnSolver::computeStraggling() {
    std::vector<double> h_T_c(static_cast<size_t>(2) * grid.Ng + 1);
    std::vector<double> h_primary_T_c(static_cast<size_t>(2) * grid.Ng + 1);
    const auto composition = materialComposition(phys.material_name);
    constexpr double electron_rest_mev = 0.51099895;
    constexpr double classical_electron_radius_cm = 2.8179403262e-13;
    constexpr double avogadro = 6.02214076e23;
    const double prefactor = 4.0 * Physics::PI
                           * std::pow(classical_electron_radius_cm
                                      * electron_rest_mev, 2)
                           * avogadro;
    auto straggling_at_energy = [&](double E, bool primary) {
        double beta2 = E * (E + 2.0 * 938.3)
                     / ((E + 938.3) * (E + 938.3));
        beta2 = std::max(beta2, Numerics::EPSILON);
        double weighted = 0.0;
        for (const auto& elem : composition) {
            const double I_mev = meanExcitationEV(elem.Z) * 1.0e-6;
            const double me_v2 = electron_rest_mev * beta2;
            const double log_arg = std::max(2.0 * me_v2 / I_mev,
                                            1.0 + Numerics::EPSILON);
            const double binding = 1.0
                                 + 4.0 * I_mev / (3.0 * me_v2)
                                 * std::log(log_arg);
            weighted += elem.weight
                      * (static_cast<double>(elem.Z) / atomicMassNumber(elem.Z))
                      * binding;
        }
        if (primary && !phys.primary_straggling_absolute_centers.empty()) {
            const double pos = (E - grid.energy_min) / grid.dg - 0.5;
            const int group = std::max(0, std::min(
                static_cast<int>(std::llround(pos)), grid.Ng - 1));
            return phys.primary_straggling_absolute_centers[
                static_cast<size_t>(group)];
        }
        double scale = primary ? phys.primary_straggling_scale
                               : phys.straggling_scale;
        const bool bone_correction = primary
            ? phys.primary_bone_straggling_correction
            : phys.bone_straggling_correction;
        const double low_energy_scale = primary
            ? phys.primary_bone_low_energy_straggling_scale
            : phys.bone_low_energy_straggling_scale;
        if (bone_correction && phys.material_name == "bone") {
            scale *= boneStragglingCorrection(E);
        }
        if (phys.material_name == "bone") {
            scale *= lowEnergyMaterialRamp(E, low_energy_scale);
        }
        if (primary && !phys.primary_straggling_scale_centers.empty()) {
            if (phys.primary_straggling_scale_centers.size()
                    != static_cast<size_t>(grid.Ng)) {
                throw std::runtime_error(
                    "primary_straggling_scale_centers size does not match Ng");
            }
            if (phys.primary_straggling_scale_faces.size()
                    != static_cast<size_t>(grid.Ng) + 1) {
                throw std::runtime_error(
                    "primary_straggling_scale_faces size does not match Ng+1");
            }
            const double pos = (E - grid.energy_min) / grid.dg - 0.5;
            const int group = std::max(0, std::min(
                static_cast<int>(std::llround(pos)), grid.Ng - 1));
            scale *= phys.primary_straggling_scale_centers[static_cast<size_t>(group)];
        }
        // Eq. (27), converted to MeV^2 cm^2/g. Density is applied in Eq. (15).
        return scale * prefactor * weighted;
    };
    for (int i = 0; i < grid.Ng; ++i) {
        const double E = (i + 0.5) * grid.dg + grid.energy_min;
        h_T_c[i] = straggling_at_energy(E, false);
        h_primary_T_c[i] = straggling_at_energy(E, true);
    }
    for (int i = 0; i <= grid.Ng; ++i) {
        const double E = i * grid.dg + grid.energy_min;
        h_T_c[grid.Ng + i] = straggling_at_energy(E, false);
        h_primary_T_c[grid.Ng + i] = straggling_at_energy(E, true);
        if (!phys.primary_straggling_scale_faces.empty()) {
            const double center_scale = phys.primary_straggling_scale_centers[
                static_cast<size_t>(std::max(0, std::min(i, grid.Ng - 1)))];
            if (center_scale > 0.0) {
                h_primary_T_c[grid.Ng + i] *=
                    phys.primary_straggling_scale_faces[static_cast<size_t>(i)]
                    / center_scale;
            }
        }
        if (!phys.primary_straggling_absolute_faces.empty()) {
            h_primary_T_c[grid.Ng + i] =
                phys.primary_straggling_absolute_faces[static_cast<size_t>(i)];
        }
    }

    d_T_c.copyFromHost(h_T_c.data(), h_T_c.size());
    d_primary_T_c.copyFromHost(h_primary_T_c.data(), h_primary_T_c.size());
}

void BFPnSolver::computeTransportCrossSection() {
    int flat=std::getenv("BFPN_ANGLE_AUDIT_FLAT_ENERGY")?1:0;
    CUDA_CHECK(cudaMemcpyToSymbol(angleAuditFlatEnergy,&flat,sizeof(int)));

    std::vector<double> h_sig_trg(grid.Ng);
    const auto composition = materialComposition(phys.material_name);
    constexpr double avogadro = 6.02214076e23;
    constexpr double vacuum_permittivity = 8.8541878128e-12;

    for (int i = 0; i < grid.Ng; i++) {
        double E = (i + 0.5) * grid.dg + grid.energy_min;
        const double beta2 = std::max(
            E * (E + 2.0 * 938.3) / ((E + 938.3) * (E + 938.3)),
            Numerics::EPSILON);
        const double gamma = 1.0 / std::sqrt(std::max(1.0 - beta2, Numerics::EPSILON));
        const double velocity = Physics::C_LIGHT * std::sqrt(beta2);
        const double momentum = gamma * Physics::MP * velocity;

        // Appendix A.3: screened Rutherford momentum-transfer cross section.
        // Each element contributes an atom cross section that is converted to
        // cm^2/g and mixed by the Table 1 mass fractions. The density factor is
        // applied later by the angular-diffusion operator.
        double mixture = 0.0;
        for (const auto& elem : composition) {
            const double target_mass = atomicMassNumber(elem.Z) * Physics::MP;
            const double reduced_mass = Physics::MP * target_mass / (Physics::MP + target_mass);
            const double screening = std::pow(static_cast<double>(elem.Z), 2.0 / 3.0)
                * std::pow(Physics::ALPHA * Physics::ME * Physics::C_LIGHT / momentum, 2);
            const double screened = std::max(screening, Numerics::EPSILON);
            const double logarithm = std::log((screened + 1.0) / screened)
                                 - 1.0 / (screened + 1.0);
            const double rutherford_length = static_cast<double>(elem.Z)
                * Physics::E_CHARGE * Physics::E_CHARGE
                / (4.0 * Physics::PI * vacuum_permittivity
                   * reduced_mass * velocity * velocity);
            const double sigma_atom_cm2 = 2.0 * Physics::PI
                * rutherford_length * rutherford_length * logarithm * 1.0e4;
            mixture += elem.weight * avogadro / atomicMassNumber(elem.Z) * sigma_atom_cm2;
        }
        h_sig_trg[i] = mixture;
    }

    d_sig_trg.copyFromHost(h_sig_trg.data(), grid.Ng);
}

void BFPnSolver::initializePrimaryEnergyLossModalKernel() {
    struct Entry {
        int input = -1;
        double k11 = 0.0;
        double k12 = 0.0;
        double k21 = 0.0;
        double k22 = 0.0;
    };

    auto load_kernel = [&](const std::string& path,
                           const char* label,
                           auto& d_ptr,
                           auto& d_in_idx,
                           auto& d_input_mask,
                           auto& d_survival,
                           auto& d_coeffs,
                           auto& d_out_energy_coeffs,
                           int& nnz,
                           double& dx) {
        std::ifstream file(path);
        if (!file) {
            throw std::runtime_error(std::string("Cannot open primary energy-loss modal kernel ") +
                                     path);
        }
        std::vector<std::vector<Entry>> by_output(grid.Ng);
        int header_ng = -1;
        double header_dg = std::numeric_limits<double>::quiet_NaN();
        double header_dx = std::numeric_limits<double>::quiet_NaN();
        std::string line;
        int raw_rows = 0;
        std::vector<int> input_mask(grid.Ng, 0);
        while (std::getline(file, line)) {
            if (line.empty()) continue;
            if (line[0] == '#') {
                std::istringstream meta(line.substr(1));
                std::string key;
                meta >> key;
                if (key == "ng") {
                    meta >> header_ng;
                } else if (key == "dg_mev") {
                    meta >> header_dg;
                } else if (key == "dx_cm") {
                    meta >> header_dx;
                }
                continue;
            }
            std::istringstream fields(line);
            int input = -1;
            int output = -1;
            Entry entry;
            if (!(fields >> input >> output >> entry.k11 >> entry.k12
                         >> entry.k21 >> entry.k22) ||
                input < 0 || input >= grid.Ng ||
                output < 0 || output >= grid.Ng ||
                !std::isfinite(entry.k11) || !std::isfinite(entry.k12) ||
                !std::isfinite(entry.k21) || !std::isfinite(entry.k22)) {
                throw std::runtime_error("Invalid primary energy-loss modal-kernel row in " +
                                         path + ": " + line);
            }
            entry.input = input;
            input_mask[input] = 1;
            by_output[output].push_back(entry);
            ++raw_rows;
        }
        if (raw_rows == 0) {
            throw std::runtime_error("Primary energy-loss modal kernel has no rows: " + path);
        }
        if (header_ng >= 0 && header_ng != grid.Ng) {
            throw std::runtime_error("Primary energy-loss modal kernel Ng does not match solver grid");
        }
        if (std::isfinite(header_dg) && std::abs(header_dg - grid.dg) > 1.0e-8) {
            throw std::runtime_error("Primary energy-loss modal kernel dg does not match solver grid");
        }
        dx = std::isfinite(header_dx) ? header_dx : 0.0;

        std::vector<int> ptr(grid.Ng + 1, 0);
        std::vector<int> in_idx;
        std::vector<double> coeffs;
        std::vector<double> out_energy_coeffs(static_cast<size_t>(2) * grid.Ng, 0.0);
        std::vector<double> survival(grid.Ng, 1.0);
        const size_t slash = path.find_last_of("/\\");
        const std::string survival_path =
            (slash == std::string::npos ? std::string() : path.substr(0, slash + 1)) +
            "primary_energy_loss_pair_survival.csv";
        std::ifstream survival_file(survival_path);
        if (survival_file) {
            std::string header;
            std::getline(survival_file, header);
            std::string row;
            int loaded = 0;
            while (std::getline(survival_file, row)) {
                if (row.empty()) continue;
                std::vector<std::string> fields;
                std::istringstream stream(row);
                std::string field;
                while (std::getline(stream, field, ',')) fields.push_back(field);
                if (fields.size() < 5) continue;
                const int input = static_cast<int>(std::stod(fields[0]));
                const double value = std::stod(fields[4]);
                if (input >= 0 && input < grid.Ng && std::isfinite(value)) {
                    survival[input] = std::max(0.0, std::min(value, 1.0));
                    ++loaded;
                }
            }
            std::cout << label << " primary energy-loss survival table: "
                      << survival_path << " (" << loaded << " rows)" << std::endl;
        } else {
            std::cout << label << " primary energy-loss survival table not found; "
                      << "using unit range survival" << std::endl;
        }

        int output_groups = 0;
        for (int out = 0; out < grid.Ng; ++out) {
            ptr[out] = static_cast<int>(in_idx.size());
            if (!by_output[out].empty()) ++output_groups;
            std::sort(by_output[out].begin(), by_output[out].end(),
                      [](const Entry& a, const Entry& b) { return a.input < b.input; });
            for (const Entry& entry : by_output[out]) {
                in_idx.push_back(entry.input);
                coeffs.push_back(entry.k11);
                coeffs.push_back(entry.k12);
                coeffs.push_back(entry.k21);
                coeffs.push_back(entry.k22);
                const double E_out = grid.energy_min +
                    (static_cast<double>(out) + 0.5) * grid.dg;
                out_energy_coeffs[2 * entry.input + 0] +=
                    E_out * entry.k11 * grid.dg
                    + entry.k21 * grid.dg * grid.dg / 6.0;
                out_energy_coeffs[2 * entry.input + 1] +=
                    E_out * entry.k12 * grid.dg
                    + entry.k22 * grid.dg * grid.dg / 6.0;
            }
        }
        ptr[grid.Ng] = static_cast<int>(in_idx.size());
        nnz = static_cast<int>(in_idx.size());
        d_ptr.allocate(ptr.size());
        d_in_idx.allocate(in_idx.size());
        d_input_mask.allocate(input_mask.size());
        d_survival.allocate(survival.size());
        d_coeffs.allocate(coeffs.size());
        d_out_energy_coeffs.allocate(out_energy_coeffs.size());
        d_ptr.copyFromHost(ptr.data(), ptr.size());
        d_in_idx.copyFromHost(in_idx.data(), in_idx.size());
        d_input_mask.copyFromHost(input_mask.data(), input_mask.size());
        d_survival.copyFromHost(survival.data(), survival.size());
        d_coeffs.copyFromHost(coeffs.data(), coeffs.size());
        d_out_energy_coeffs.copyFromHost(out_energy_coeffs.data(),
                                         out_energy_coeffs.size());
        const int input_groups = static_cast<int>(
            std::count(input_mask.begin(), input_mask.end(), 1));
        std::cout << label << " primary energy-loss modal kernel: " << path
                  << " (" << raw_rows << " rows, " << nnz
                  << " CSR entries, " << output_groups << "/" << grid.Ng
                  << " output groups, " << input_groups << "/" << grid.Ng
                  << " input groups";
        if (dx > 0.0) std::cout << ", dx=" << dx << " cm";
        std::cout << ")" << std::endl;
    };

    load_kernel(phys.primary_energy_loss_modal_kernel_path, "Base",
                d_primary_loss_modal_ptr,
                d_primary_loss_modal_in_idx,
                d_primary_loss_modal_input_mask,
                d_primary_loss_modal_survival,
                d_primary_loss_modal_coeffs,
                d_primary_loss_modal_out_energy_coeffs,
                primary_loss_modal_nnz,
                primary_loss_modal_dx);
    if (!phys.primary_energy_loss_modal_kernel_after_path.empty()) {
        load_kernel(phys.primary_energy_loss_modal_kernel_after_path, "After-depth",
                    d_primary_loss_modal_after_ptr,
                    d_primary_loss_modal_after_in_idx,
                    d_primary_loss_modal_after_input_mask,
                    d_primary_loss_modal_after_survival,
                    d_primary_loss_modal_after_coeffs,
                    d_primary_loss_modal_after_out_energy_coeffs,
                    primary_loss_modal_after_nnz,
                    primary_loss_modal_after_dx);
        std::cout << "Primary energy-loss modal kernel depth switch: x >= "
                  << phys.primary_energy_loss_modal_kernel_switch_depth
                  << " cm uses after-depth kernel" << std::endl;
    }
}

void BFPnSolver::initializeKernels() {
    std::vector<double> h_ker_e(grid.Ng * grid.Ng, 0.0);

    std::vector<double> h_mu(grid.Ng * 3);
    std::vector<double> h_sigma(grid.Ng);
    std::vector<double> h_sigma_loss(grid.Ng);
    d_mu.copyToHost(h_mu.data(), grid.Ng * 3);
    d_sigma_source.copyToHost(h_sigma.data(), grid.Ng);
    d_sigma_c.copyToHost(h_sigma_loss.data(), grid.Ng);
    for (double& value : h_sigma_loss) {
        if (!std::isfinite(value) || value < 0.0) {
            value = 0.0;
        }
    }

    std::vector<double> initial_ker_e(grid.Ng * grid.Ng, 0.0);
    for (int j = 0; j < grid.Ng - 1; j++) {
        const double energy_scale = h_mu[j * 3 + 2];
        for (int i = 0; i < grid.Ng - 1; i++) {
            if (!std::isfinite(energy_scale) || energy_scale <= 0.0) {
                initial_ker_e[i*grid.Ng + j] = 0.0;
            } else if (i < j) {
                initial_ker_e[i*grid.Ng + j] = 0.0;
            } else {
                // Integrate the exponential loss law over the destination
                // energy bin.  Sampling its density at the bin centre loses
                // probability in a grid-dependent way.
                const double loss_bin = static_cast<double>(i - j);
                const double leading = std::exp(-loss_bin * grid.dg / energy_scale);
                initial_ker_e[i * grid.Ng + j] =
                    leading * (-std::expm1(-grid.dg / energy_scale));
            }
        }
    }

    std::vector<double> shifted(grid.Ng * grid.Ng, 0.0);
    for (int j = 0; j < grid.Ng - 1; ++j) {
        for (int i = 0; i < grid.Ng; ++i) {
            if (i == j) {
                shifted[i * grid.Ng + j] = 0.0;
            } else if (i < j) {
                shifted[i * grid.Ng + j] = initial_ker_e[i * grid.Ng + j];
            } else {
                shifted[i * grid.Ng + j] = initial_ker_e[(i - 1) * grid.Ng + j];
            }
        }
    }

    // A fitted daughter-energy histogram can replace only the P1 energy law.
    // P2 remains loaded from data_cross.txt, so historical runs remain bitwise
    // on the exponential path unless this explicit option is supplied.
    std::vector<double> explicit_energy_kernel;
    std::vector<int> explicit_energy_columns;
    if (!phys.secondary_energy_kernel_path.empty()) {
        std::ifstream kernel_file(phys.secondary_energy_kernel_path);
        if (!kernel_file) {
            throw std::runtime_error("Cannot open secondary energy kernel " +
                                     phys.secondary_energy_kernel_path);
        }
        explicit_energy_kernel.assign(static_cast<size_t>(grid.Ng) * grid.Ng, 0.0);
        explicit_energy_columns.assign(grid.Ng, 0);
        std::string line;
        int row_count = 0;
        while (std::getline(kernel_file, line)) {
            if (line.empty() || line[0] == '#') {
                continue;
            }
            std::istringstream fields(line);
            int input_group = -1;
            int output_group = -1;
            double probability = 0.0;
            if (!(fields >> input_group >> output_group >> probability) ||
                input_group < 0 || input_group >= grid.Ng ||
                output_group < 0 || output_group >= grid.Ng ||
                output_group > input_group || !std::isfinite(probability) ||
                probability < 0.0) {
                throw std::runtime_error("Invalid secondary energy-kernel row in " +
                                         phys.secondary_energy_kernel_path + ": " + line);
            }
            explicit_energy_kernel[static_cast<size_t>(output_group) * grid.Ng + input_group] += probability;
            explicit_energy_columns[input_group] = 1;
            ++row_count;
        }
        const int column_count = static_cast<int>(std::count(explicit_energy_columns.begin(),
                                                               explicit_energy_columns.end(), 1));
        if (row_count == 0 || column_count == 0) {
            throw std::runtime_error("Secondary energy kernel has no usable rows: " +
                                     phys.secondary_energy_kernel_path);
        }
        std::cout << "Secondary energy kernel: " << phys.secondary_energy_kernel_path
                  << " (" << row_count << " rows, " << column_count
                  << "/" << grid.Ng << " explicit input groups; exponential fallback elsewhere)"
                  << std::endl;
    }

    std::vector<double> energy_probability_sum(grid.Ng, 0.0);
    std::vector<double> energy_raw_mass(grid.Ng, 0.0);
    std::vector<double> energy_directional_mass(grid.Ng, 0.0);
    std::vector<double> energy_retained_mass(grid.Ng, 0.0);
    std::vector<double> energy_mean_output(grid.Ng, 0.0);
    std::vector<int> energy_active(grid.Ng, 0);
    int energy_nonfinite_or_negative = 0;
    int energy_zero_columns = 0;
    double max_energy_closure_error = 0.0;
    for (int row = 0; row < grid.Ng; ++row) {
        for (int col = 0; col < grid.Ng; ++col) {
            double value = (!explicit_energy_columns.empty() && explicit_energy_columns[col])
                ? explicit_energy_kernel[static_cast<size_t>(row) * grid.Ng + col]
                : shifted[(grid.Ng - 1 - row) * grid.Ng + (grid.Ng - 1 - col)];
            if (!std::isfinite(value) || value < 0.0) {
                ++energy_nonfinite_or_negative;
                value = 0.0;
            }
            energy_raw_mass[col] += value;
            if (row <= col) {
                energy_directional_mass[col] += value;
                if (value >= Numerics::SPARSE_THRESHOLD) {
                    energy_retained_mass[col] += value;
                }
            }
            // After the legacy shift/reversal, a secondary particle can only
            // occupy a lower energy group than its primary source group.
            if (row > col || value < Numerics::SPARSE_THRESHOLD) {
                value = 0.0;
            }
            h_ker_e[row * grid.Ng + col] = value;
            energy_probability_sum[col] += value;
        }
    }
    for (int col = 0; col < grid.Ng; ++col) {
        const double mass = energy_probability_sum[col];
        if (mass <= Numerics::EPSILON) {
            ++energy_zero_columns;
            continue;
        }
        energy_active[col] = 1;
        for (int row = 0; row <= col; ++row) {
            h_ker_e[row * grid.Ng + col] /= mass;
        }
        double post_normalization_mass = 0.0;
        for (int row = 0; row <= col; ++row) {
            post_normalization_mass += h_ker_e[row * grid.Ng + col];
        }
        energy_probability_sum[col] = post_normalization_mass;
        max_energy_closure_error = std::max(max_energy_closure_error,
                                            std::abs(post_normalization_mass - 1.0));
        double mean_output = 0.0;
        for (int row = 0; row <= col; ++row) {
            mean_output += ((row + 0.5) * grid.dg + grid.energy_min) *
                           h_ker_e[row * grid.Ng + col];
        }
        energy_mean_output[col] = mean_output;
    }
    int source_sigma_invalid = 0;
    for (int col = 0; col < grid.Ng; ++col) {
        if (!std::isfinite(h_sigma[col]) || h_sigma[col] < 0.0) {
            ++source_sigma_invalid;
            h_sigma[col] = 0.0;
        }
    }

    if (phys.catastrophic_loss_local_deposit_energy &&
        phys.loss_deposit_energy_table.empty()) {
        std::vector<double> h_loss_deposit_energy(grid.Ng, 0.0);
        double min_deposit = std::numeric_limits<double>::max();
        double max_deposit = 0.0;
        double max_carried_fraction = 0.0;
        for (int col = 0; col < grid.Ng; ++col) {
            const double E_in = (col + 0.5) * grid.dg + grid.energy_min;
            double carried = 0.0;
            for (int row = 0; row <= col; ++row) {
                const double E_out = (row + 0.5) * grid.dg + grid.energy_min;
                carried += E_out * h_ker_e[row * grid.Ng + col];
            }
            double deposited = E_in - carried;
            if (!std::isfinite(deposited) || deposited < 0.0) {
                deposited = 0.0;
            }
            h_loss_deposit_energy[col] = deposited;
            min_deposit = std::min(min_deposit, deposited);
            max_deposit = std::max(max_deposit, deposited);
            max_carried_fraction = std::max(max_carried_fraction,
                                            carried / std::max(E_in, Numerics::EPSILON));
        }
        d_loss_deposit_energy.copyFromHost(h_loss_deposit_energy.data(), grid.Ng);
        std::cout << "Catastrophic-loss local deposit energy enabled: min="
                  << min_deposit << " MeV, max=" << max_deposit
                  << " MeV, max secondary-carried fraction="
                  << max_carried_fraction << std::endl;
    }

    for (int row = 0; row < grid.Ng; ++row) {
        for (int col = 0; col < grid.Ng; ++col) {
            h_ker_e[row * grid.Ng + col] *= h_sigma[col];
        }
    }

    d_ker_e.copyFromHost(h_ker_e.data(), grid.Ng * grid.Ng);

    std::vector<double> h_ker_e1(grid.Ng * grid.Ng, 0.0);
    std::vector<double> h_ker_e2(grid.Ng * grid.Ng, 0.0);
    for (int row = 0; row < grid.Ng; ++row) {
        for (int col = 0; col < grid.Ng; ++col) {
            const double cur = h_ker_e[row * grid.Ng + col];
            const double next = (row + 1 < grid.Ng) ? h_ker_e[(row + 1) * grid.Ng + col] : 0.0;
            h_ker_e1[row * grid.Ng + col] = 0.5 * (cur + next);
            h_ker_e2[row * grid.Ng + col] = 0.5 * (-cur + next);
            if (row > col &&
                (h_ker_e1[row * grid.Ng + col] != 0.0 ||
                 h_ker_e2[row * grid.Ng + col] != 0.0)) {
                stream_source_energy_nonincreasing = false;
            }
        }
    }
    if (phys.projected_source_weak_form) {
        std::vector<double> input_mu(grid.Ng);
        // File convention: P2 columns ascend, P1 loss-scale column descends.
        for (int j=0;j<grid.Ng;++j) input_mu[j]=h_mu[(grid.Ng-1-j)*3+2];
        auto weak=projected_source::energyKernel(grid.Ng,grid.energy_min,grid.dg,
                                                h_sigma,input_mu);
        h_ker_e1=std::move(weak.mean);
        h_ker_e2=std::move(weak.slope);
        std::ofstream audit("weak_source_energy_audit.csv");
        audit << "input_group,sigma,mu_MeV,mean_mass,slope_mass,mean_output_MeV\n";
        for (int j=0;j<grid.Ng;++j) {
            double mass=0,slope=0,moment=0;
            for (int i=0;i<grid.Ng;++i) {
                const size_t k=static_cast<size_t>(i)*grid.Ng+j;
                mass+=h_ker_e1[k];slope+=h_ker_e2[k]/3;
                moment+=(grid.energy_min+(i+.5)*grid.dg)*h_ker_e1[k];
            }
            energy_probability_sum[j]=h_sigma[j]>0 ? mass/h_sigma[j] : 0;
            energy_mean_output[j]=mass>0 ? moment/mass : 0;
            energy_active[j]=mass>0;
            audit << std::setprecision(17) << j << ',' << h_sigma[j] << ',' << input_mu[j]
                  << ',' << mass << ',' << slope << ',' << energy_mean_output[j] << '\n';
        }
        std::cout << "Projected source: incoming-cell Gauss weak projection, self-bin allowed, input slope included; Q2=0" << std::endl;
    }

    if (!phys.secondary_source_q1_kernel_path.empty()) {
        std::ifstream kernel_file(phys.secondary_source_q1_kernel_path);
        if (!kernel_file) {
            throw std::runtime_error("Cannot open secondary Q1 source kernel " +
                                     phys.secondary_source_q1_kernel_path);
        }
        std::fill(h_ker_e1.begin(), h_ker_e1.end(), 0.0);
        std::string line;
        int rows = 0;
        while (std::getline(kernel_file, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream fields(line);
            int input_group = -1;
            int output_group = -1;
            double coefficient = 0.0;
            if (!(fields >> input_group >> output_group >> coefficient) ||
                input_group < 0 || input_group >= grid.Ng ||
                output_group < 0 || output_group > input_group ||
                !std::isfinite(coefficient) || coefficient < 0.0) {
                throw std::runtime_error("Invalid secondary Q1 source-kernel row in " +
                                         phys.secondary_source_q1_kernel_path + ": " + line);
            }
            h_ker_e1[static_cast<size_t>(output_group) * grid.Ng + input_group] += coefficient;
            ++rows;
        }
        if (rows == 0) {
            throw std::runtime_error("Secondary Q1 source kernel has no usable rows: " +
                                     phys.secondary_source_q1_kernel_path);
        }
        std::cout << "Secondary Q1 source kernel: " << phys.secondary_source_q1_kernel_path
                  << " (" << rows << " rows)" << std::endl;
    }
    d_ker_e1.copyFromHost(h_ker_e1.data(), grid.Ng * grid.Ng);
    d_ker_e2.copyFromHost(h_ker_e2.data(), grid.Ng * grid.Ng);

    std::vector<int> h_ker_e_begin(grid.Ng, grid.Ng);
    std::vector<int> h_ker_e_end(grid.Ng, 0);
    for (int row = 0; row < grid.Ng; ++row) {
        for (int col = 0; col < grid.Ng; ++col) {
            const double e1 = h_ker_e1[row * grid.Ng + col];
            const double e2 = h_ker_e2[row * grid.Ng + col];
            if (e1 != 0.0 || e2 != 0.0) {
                h_ker_e_begin[row] = std::min(h_ker_e_begin[row], col);
                h_ker_e_end[row] = std::max(h_ker_e_end[row], col + 1);
            }
        }
        if (h_ker_e_begin[row] == grid.Ng) {
            h_ker_e_begin[row] = 0;
            h_ker_e_end[row] = 0;
        }
    }
    d_ker_e_begin.allocate(grid.Ng);
    d_ker_e_end.allocate(grid.Ng);
    d_ker_e_begin.copyFromHost(h_ker_e_begin.data(), grid.Ng);
    d_ker_e_end.copyFromHost(h_ker_e_end.data(), grid.Ng);

    std::vector<int> h_ker_e_ptr(grid.Ng + 1, 0);
    std::vector<int> h_ker_e_in_idx;
    for (int row = 0; row < grid.Ng; ++row) {
        h_ker_e_ptr[row] = static_cast<int>(h_ker_e_in_idx.size());
        for (int col = 0; col < grid.Ng; ++col) {
            if (h_ker_e1[static_cast<size_t>(row) * grid.Ng + col] != 0.0 ||
                h_ker_e2[static_cast<size_t>(row) * grid.Ng + col] != 0.0) {
                h_ker_e_in_idx.push_back(col);
            }
        }
    }
    h_ker_e_ptr[grid.Ng] = static_cast<int>(h_ker_e_in_idx.size());
    d_ker_e_ptr.allocate(grid.Ng + 1);
    d_ker_e_ptr.copyFromHost(h_ker_e_ptr.data(), grid.Ng + 1);
    d_ker_e_in_idx.allocate(h_ker_e_in_idx.size());
    d_ker_e_in_idx.copyFromHost(h_ker_e_in_idx.data(), h_ker_e_in_idx.size());
    // Match the output tile used by the source kernel.  A wider tile reuses
    // each angular convolution across more output-energy groups.
    constexpr int source_energy_tile = 64;
    const int energy_tile_count = (grid.Ng + source_energy_tile - 1) / source_energy_tile;
    std::vector<int> h_ker_e_tile_ptr(energy_tile_count + 1, 0);
    std::vector<int> h_ker_e_tile_in_idx;
    std::vector<unsigned char> present(grid.Ng, 0);
    for (int tile = 0; tile < energy_tile_count; ++tile) {
        h_ker_e_tile_ptr[tile] = static_cast<int>(h_ker_e_tile_in_idx.size());
        std::fill(present.begin(), present.end(), 0);
        const int first = tile * source_energy_tile;
        const int last = std::min(grid.Ng, first + source_energy_tile);
        for (int row = first; row < last; ++row) {
            for (int entry = h_ker_e_ptr[row]; entry < h_ker_e_ptr[row + 1]; ++entry) {
                present[h_ker_e_in_idx[entry]] = 1;
            }
        }
        for (int col = 0; col < grid.Ng; ++col) {
            if (present[col]) h_ker_e_tile_in_idx.push_back(col);
        }
    }
    h_ker_e_tile_ptr[energy_tile_count] = static_cast<int>(h_ker_e_tile_in_idx.size());
    d_ker_e_tile_ptr.allocate(energy_tile_count + 1);
    d_ker_e_tile_ptr.copyFromHost(h_ker_e_tile_ptr.data(), energy_tile_count + 1);
    d_ker_e_tile_in_idx.allocate(h_ker_e_tile_in_idx.size());
    d_ker_e_tile_in_idx.copyFromHost(h_ker_e_tile_in_idx.data(), h_ker_e_tile_in_idx.size());
    std::cout << "Secondary energy CSR: " << h_ker_e_in_idx.size()
              << " nonzero Q1/Q2 entries, " << h_ker_e_tile_in_idx.size()
              << " tile-union entries" << std::endl;

    const int n_angle = grid.Nmu * grid.Nom;
    std::vector<double> h_omega(n_angle * 2);
    d_Omend.copyToHost(h_omega.data(), n_angle * 2);

    // The streaming source operator consumes P2 by output-angle columns.
    // Keep an externally supplied P2 in that same CSR layout while reading
    // it: a 23x23 table is far too large to materialize as Ng*Nangle^2.
    std::vector<int> h_ker_v_col_ptr(static_cast<size_t>(grid.Ng) * (n_angle + 1), 0);
    std::vector<int> h_ker_v_in_idx;
    std::vector<double> h_ker_v_sparse_values;
    std::vector<double> external_row_mass;
    bool has_explicit_angle_kernel = false;
    if (!phys.secondary_angle_kernel_path.empty()) {
        std::ifstream angle_file(phys.secondary_angle_kernel_path);
        if (!angle_file) {
            throw std::runtime_error("Cannot open secondary angle kernel " +
                                     phys.secondary_angle_kernel_path);
        }
        has_explicit_angle_kernel = true;
        external_row_mass.assign(static_cast<size_t>(grid.Ng) * n_angle, 0.0);
        std::vector<std::vector<std::pair<int, double>>> output_columns(n_angle);
        int current_group = -1;
        int completed_group = 0;
        auto flush_empty_group = [&](int group) {
            const size_t ptr_base = static_cast<size_t>(group) * (n_angle + 1);
            const int offset = static_cast<int>(h_ker_v_sparse_values.size());
            for (int out = 0; out <= n_angle; ++out) {
                h_ker_v_col_ptr[ptr_base + out] = offset;
            }
        };
        auto flush_group = [&]() {
            if (current_group < 0) return;
            const size_t ptr_base = static_cast<size_t>(current_group) * (n_angle + 1);
            for (int out = 0; out < n_angle; ++out) {
                h_ker_v_col_ptr[ptr_base + out] =
                    static_cast<int>(h_ker_v_sparse_values.size());
                for (const auto& entry : output_columns[out]) {
                    h_ker_v_in_idx.push_back(entry.first);
                    h_ker_v_sparse_values.push_back(entry.second);
                }
                output_columns[out].clear();
            }
            h_ker_v_col_ptr[ptr_base + n_angle] =
                static_cast<int>(h_ker_v_sparse_values.size());
            completed_group = current_group + 1;
        };
        std::string line;
        int row_count = 0;
        while (std::getline(angle_file, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream fields(line);
            int group = -1;
            int input_angle = -1;
            int output_angle = -1;
            double probability = 0.0;
            if (!(fields >> group >> input_angle >> output_angle >> probability) ||
                group < 0 || group >= grid.Ng || input_angle < 0 ||
                input_angle >= n_angle || output_angle < 0 ||
                output_angle >= n_angle || !std::isfinite(probability) ||
                probability < 0.0) {
                throw std::runtime_error("Invalid secondary angle-kernel row in " +
                                         phys.secondary_angle_kernel_path + ": " + line);
            }
            if (group < current_group) {
                throw std::runtime_error(
                    "External secondary angle kernel must be ordered by input_group: " +
                    phys.secondary_angle_kernel_path);
            }
            if (group != current_group) {
                flush_group();
                for (int empty = completed_group; empty < group; ++empty) {
                    flush_empty_group(empty);
                }
                current_group = group;
            }
            output_columns[output_angle].emplace_back(input_angle, probability);
            external_row_mass[static_cast<size_t>(group) * n_angle + input_angle] += probability;
            ++row_count;
        }
        flush_group();
        for (int empty = completed_group; empty < grid.Ng; ++empty) {
            flush_empty_group(empty);
        }
        if (row_count == 0) {
            throw std::runtime_error("Secondary angle kernel has no usable rows: " +
                                     phys.secondary_angle_kernel_path);
        }
        std::cout << "Secondary angle kernel: " << phys.secondary_angle_kernel_path
                  << " (" << row_count << " rows; external row mass retained)"
                  << std::endl;
    }

    std::vector<double> angle_area(n_angle);
    for(int a=0;a<n_angle;++a)angle_area[a]=angleMeshAreaRatio(a,grid.Nom,grid.Nmu,grid.du,grid.dv);
    if(!phys.secondary_angle_kernel_path.empty() || phys.legacy_secondary_angle_kernel)
        throw std::runtime_error("Nonuniform full model uses native forward conditional P2 only");
    std::vector<double> angles(n_angle * n_angle, 0.0);
    for (int out = 0; out < n_angle; ++out) {
        const double out_y = h_omega[out * 2 + 0];
        const double out_z = h_omega[out * 2 + 1];
        const double out_norm = std::sqrt(1.0 + out_y * out_y + out_z * out_z);
        for (int in = 0; in < n_angle; ++in) {
            const double in_y = h_omega[in * 2 + 0];
            const double in_z = h_omega[in * 2 + 1];
            const double in_norm = std::sqrt(1.0 + in_y * in_y + in_z * in_z);
            double cos_theta = (1.0 + in_y * out_y + in_z * out_z) /
                               std::max(in_norm * out_norm, Numerics::EPSILON);
            cos_theta = std::max(-1.0, std::min(1.0, cos_theta));
            angles[in * n_angle + out] = std::abs(std::acos(cos_theta) * 180.0 / Physics::PI);
        }
    }

    const bool build_dense_angle_kernel = false; // no dense consumers in strict full path
    std::vector<double> h_ker_v;
    if (build_dense_angle_kernel) {
        h_ker_v.assign(static_cast<size_t>(grid.Ng) * n_angle * n_angle, 0.0);
    }
    std::vector<double> h_ker_v_matrix(static_cast<size_t>(n_angle) * n_angle, 0.0);
    std::vector<double> h_ker_v_row(n_angle, 0.0);
    std::vector<double> angular_probability_min(grid.Ng, 0.0);
    std::vector<double> angular_probability_max(grid.Ng, 0.0);
    // The P2 fits can be narrower than one angular cell.  Sampling that PDF
    // only at cell centres gives it an artificial O(h_angle) width.  Record
    // the fitted and represented second moments so that this is auditable.
    std::vector<double> angular_target_m2_deg2(grid.Ng, 0.0);
    std::vector<double> angular_discrete_m2_deg2(grid.Ng, 0.0);
    std::vector<int> angular_subcell_rows(grid.Ng, 0);
    std::vector<int> angular_fallback_rows(grid.Ng, 0);
    int angular_nonfinite_or_negative = 0;
    double max_angular_closure_error = 0.0;
    for (int ek = 0; ek < grid.Ng - 1; ++ek) {
        if (has_explicit_angle_kernel) {
            double kernel_min = std::numeric_limits<double>::max();
            double kernel_max = 0.0;
            for (int in = 0; in < n_angle; ++in) {
                const double row_mass = external_row_mass[static_cast<size_t>(ek) * n_angle + in];
                kernel_min = std::min(kernel_min, row_mass);
                kernel_max = std::max(kernel_max, row_mass);
            }
            angular_probability_min[ek] = kernel_min;
            angular_probability_max[ek] = kernel_max;
            continue;
        }
        if (h_mu[ek * 3 + 0] == 0.0 || h_mu[ek * 3 + 1] == 0.0) {
            const size_t ptr_base = static_cast<size_t>(ek) * (n_angle + 1);
            const int offset = static_cast<int>(h_ker_v_sparse_values.size());
            for (int out = 0; out <= n_angle; ++out) {
                h_ker_v_col_ptr[ptr_base + out] = offset;
            }
            continue;
        }

        double kernel_min = std::numeric_limits<double>::max();
        double kernel_max = 0.0;
        const size_t ptr_base = static_cast<size_t>(ek) * (n_angle + 1);
        std::fill(h_ker_v_matrix.begin(), h_ker_v_matrix.end(), 0.0);
        if (phys.legacy_secondary_angle_kernel) {
            for (int out = 0; out < n_angle; ++out) {
                double col_sum = 0.0;
                for (int in = 0; in < n_angle; ++in) {
                    const double in_y = h_omega[in * 2 + 0];
                    const double in_z = h_omega[in * 2 + 1];
                    const double theta = angles[in * n_angle + out];
                    double value = std::pow(theta, h_mu[ek * 3 + 0] - 1.0)
                                 * std::exp(-theta / h_mu[ek * 3 + 1])
                                 * std::pow(1.0 + in_y * in_y + in_z * in_z, -1.5);
                    if (!std::isfinite(value) || value < 0.0) {
                        ++angular_nonfinite_or_negative;
                        value = 0.0;
                    }
                    h_ker_v_row[in] = value;
                    col_sum += value;
                }

                int best_in = out;
                double best_value = 0.0;
                if (col_sum > Numerics::EPSILON) {
                    for (int in = 0; in < n_angle; ++in) {
                        double& value = h_ker_v_row[in];
                        value /= col_sum;
                        if (value > best_value) {
                            best_value = value;
                            best_in = in;
                        }
                        if (value < Numerics::KERNEL_THRESHOLD) {
                            value = 0.0;
                        }
                    }
                } else {
                    std::fill(h_ker_v_row.begin(), h_ker_v_row.end(), 0.0);
                    h_ker_v_row[best_in] = 1.0;
                    ++angular_fallback_rows[ek];
                }

                double truncated_sum = 0.0;
                for (int in = 0; in < n_angle; ++in) {
                    truncated_sum += h_ker_v_row[in];
                }
                if (truncated_sum > Numerics::EPSILON) {
                    for (int in = 0; in < n_angle; ++in) {
                        h_ker_v_row[in] /= truncated_sum;
                    }
                } else {
                    std::fill(h_ker_v_row.begin(), h_ker_v_row.end(), 0.0);
                    h_ker_v_row[best_in] = 1.0;
                    ++angular_fallback_rows[ek];
                }

                double post_normalization_sum = 0.0;
                for (int in = 0; in < n_angle; ++in) {
                    const double value = h_ker_v_row[in];
                    h_ker_v_matrix[static_cast<size_t>(in) * n_angle + out] = value;
                    post_normalization_sum += value;
                }
                kernel_min = std::min(kernel_min, post_normalization_sum);
                kernel_max = std::max(kernel_max, post_normalization_sum);
                max_angular_closure_error = std::max(
                    max_angular_closure_error, std::abs(post_normalization_sum - 1.0));
            }
        } else for (int in = 0; in < n_angle; ++in) {
            const double in_y = h_omega[in * 2 + 0];
            const double in_z = h_omega[in * 2 + 1];
            const double shape = h_mu[ek * 3 + 0];
            const double scale_deg = h_mu[ek * 3 + 1];
            const double target_m2_deg2 = shape * (shape + 1.0)
                                         * scale_deg * scale_deg;
            angular_target_m2_deg2[ek] = target_m2_deg2;

            // For an unresolved P2, deposit a centre mass plus symmetric
            // nearest-neighbour masses.  This is the lowest-order positive
            // stencil that preserves both particle number and the fitted
            // angular second moment without turning a sub-cell P2 into a
            // grid-width distribution.
            std::array<int, 4> neighbours{};
            int neighbour_count = 0;
            const int iu = in % grid.Nom;
            const int iv = in / grid.Nom;
            auto add_neighbour = [&](int candidate) {
                if (candidate >= 0 && candidate < n_angle) {
                    neighbours[neighbour_count++] = candidate;
                }
            };
            if (iu > 0) add_neighbour(in - 1);
            if (iu + 1 < grid.Nom) add_neighbour(in + 1);
            if (iv > 0) add_neighbour(in - grid.Nom);
            if (iv + 1 < grid.Nmu) add_neighbour(in + grid.Nom);

            std::array<double,4> neighbour_weights{};
            double weight_sum=0.;
            for(int k=0;k<neighbour_count;++k){
                const int out=neighbours[k];
                const double distance=std::abs(h_omega[2*out]-in_y)+std::abs(h_omega[2*out+1]-in_z);
                neighbour_weights[k]=angleMeshAlpha()==0.?1.:1./distance;
                weight_sum+=neighbour_weights[k];
            }
            for(int k=0;k<neighbour_count;++k)neighbour_weights[k]/=weight_sum;
            double neighbour_m2_deg2 = 0.0;
            for (int index = 0; index < neighbour_count; ++index) {
                const double theta = angles[in * n_angle + neighbours[index]];
                neighbour_m2_deg2 += neighbour_weights[index] * theta * theta;
            }
            if (neighbour_count > 0) {
                // weights already normalized
            }
            const bool use_subcell_projection =
                std::isfinite(target_m2_deg2) && target_m2_deg2 > 0.0 &&
                neighbour_m2_deg2 > target_m2_deg2;

            double row_sum = 0.0;
            if (use_subcell_projection) {
                const double neighbour_mass = target_m2_deg2 / neighbour_m2_deg2;
                std::fill(h_ker_v_row.begin(), h_ker_v_row.end(), 0.0);
                h_ker_v_row[in] = 1.0 - neighbour_mass;
                for (int index = 0; index < neighbour_count; ++index) {
                    h_ker_v_row[neighbours[index]] = neighbour_mass * neighbour_weights[index];
                }
                row_sum = 1.0;
                ++angular_subcell_rows[ek];
            } else {
                for (int out = 0; out < n_angle; ++out) {
                    const double theta = angles[in * n_angle + out];
                    double value = std::pow(theta, shape - 1.0)
                                 * std::exp(-theta / scale_deg)
                                 * std::pow(1.0 + in_y * in_y + in_z * in_z, -1.5) * angle_area[out];
                    if (!std::isfinite(value) || value < 0.0) {
                        ++angular_nonfinite_or_negative;
                        value = 0.0;
                    }
                    h_ker_v_row[out] = value;
                    row_sum += value;
                }
            }

            int best_out = in;
            double best_value = 0.0;
            if (row_sum > Numerics::EPSILON) {
                for (int out = 0; out < n_angle; ++out) {
                    double& value = h_ker_v_row[out];
                    value /= row_sum;
                    if (value > best_value) {
                        best_value = value;
                        best_out = out;
                    }
                    // The sub-cell stencil may deliberately carry less than
                    // the generic sparse threshold on each neighbour.  Those
                    // entries encode the fitted second moment, so dropping
                    // them would collapse the distribution back to a delta.
                    if (!use_subcell_projection && value < Numerics::KERNEL_THRESHOLD) {
                        value = 0.0;
                    }
                }
            } else {
                std::fill(h_ker_v_row.begin(), h_ker_v_row.end(), 0.0);
                h_ker_v_row[best_out] = 1.0;
                ++angular_fallback_rows[ek];
            }

            // Thresholding defines the sparse angular kernel.  Re-normalize
            // that actual kernel so each input-angle row conserves the
            // source angular probability used by the GPU source operator:
            // source(out) += sum_in primary(in) * P(in -> out).
            double truncated_sum = 0.0;
            for (int out = 0; out < n_angle; ++out) {
                truncated_sum += h_ker_v_row[out];
            }
            if (truncated_sum > Numerics::EPSILON) {
                for (int out = 0; out < n_angle; ++out) {
                    h_ker_v_row[out] /= truncated_sum;
                }
            } else {
                std::fill(h_ker_v_row.begin(), h_ker_v_row.end(), 0.0);
                h_ker_v_row[best_out] = 1.0;
                ++angular_fallback_rows[ek];
            }
            double post_normalization_sum = 0.0;
            double row_m2_deg2 = 0.0;
            for (int out = 0; out < n_angle; ++out) {
                const double value = h_ker_v_row[out];
                h_ker_v_matrix[static_cast<size_t>(in) * n_angle + out] = value;
                post_normalization_sum += value;
                const double theta = angles[in * n_angle + out];
                row_m2_deg2 += value * theta * theta;
            }
            angular_discrete_m2_deg2[ek] += row_m2_deg2 / n_angle;
            kernel_min = std::min(kernel_min, post_normalization_sum);
            kernel_max = std::max(kernel_max, post_normalization_sum);
            max_angular_closure_error = std::max(
                max_angular_closure_error, std::abs(post_normalization_sum - 1.0));
        }

        for (int out = 0; out < n_angle; ++out) {
            h_ker_v_col_ptr[ptr_base + out] = static_cast<int>(h_ker_v_sparse_values.size());
            for (int in = 0; in < n_angle; ++in) {
                const double probability=h_ker_v_matrix[static_cast<size_t>(in) * n_angle + out];
                const double value=probability*angle_area[in]/angle_area[out];
                if (build_dense_angle_kernel) {
                    h_ker_v[(static_cast<size_t>(ek) * n_angle + in) * n_angle + out] = value;
                }
                if (value != 0.0) {
                    h_ker_v_in_idx.push_back(in);
                    h_ker_v_sparse_values.push_back(value);
                }
            }
        }
        if (kernel_min != std::numeric_limits<double>::max()) {
            angular_probability_min[ek] = kernel_min;
            angular_probability_max[ek] = kernel_max;
        }
        h_ker_v_col_ptr[ptr_base + n_angle] = static_cast<int>(h_ker_v_sparse_values.size());
    }
    if (!has_explicit_angle_kernel) {
        const size_t last_ptr_base = static_cast<size_t>(grid.Ng - 1) * (n_angle + 1);
        const int last_offset = static_cast<int>(h_ker_v_sparse_values.size());
        for (int out = 0; out <= n_angle; ++out) {
            h_ker_v_col_ptr[last_ptr_base + out] = last_offset;
        }
    }

    if (build_dense_angle_kernel) {
        d_ker_v.copyFromHost(h_ker_v.data(), static_cast<size_t>(grid.Ng) * n_angle * n_angle);
    }
    if(std::getenv("BFPN_DUMP_NONUNIFORM_SOURCE")){
        auto dump=[](const char* name,const auto& v){std::ofstream f(name,std::ios::binary);f.write((const char*)v.data(),v.size()*sizeof(v[0]));};
        dump("angle_source_ptr.bin",h_ker_v_col_ptr);dump("angle_source_idx.bin",h_ker_v_in_idx);
        dump("angle_source_values.bin",h_ker_v_sparse_values);dump("angle_area_ratio.bin",angle_area);
        dump("angle_physical_nodes.bin",h_omega);
    }
    d_ker_v_col_ptr.copyFromHost(h_ker_v_col_ptr.data(), h_ker_v_col_ptr.size());
    d_ker_v_in_idx.allocate(h_ker_v_in_idx.size());
    d_ker_v_sparse_values.allocate(h_ker_v_sparse_values.size());
    if (!h_ker_v_in_idx.empty()) {
        d_ker_v_in_idx.copyFromHost(h_ker_v_in_idx.data(), h_ker_v_in_idx.size());
        d_ker_v_sparse_values.copyFromHost(h_ker_v_sparse_values.data(),
                                           h_ker_v_sparse_values.size());
    }

    std::ofstream audit("secondary_kernel_audit.csv");
    if (!audit) {
        std::cerr << "Warning: cannot write secondary kernel audit CSV" << std::endl;
    } else {
        audit << std::setprecision(17)
              << "source_group,E_mid_MeV,energy_probability_sum,energy_raw_mass,"
              << "energy_directional_mass,energy_retained_mass,mean_output_energy_MeV,"
              << "angular_row_probability_min,angular_row_probability_max,"
              << "p2_target_m2_deg2,p2_discrete_m2_deg2,p2_subcell_rows,"
              << "source_sigma_cm2_per_g,source_to_loss_sigma_ratio,active\n";
        for (int group = 0; group < grid.Ng; ++group) {
            const int active = energy_active[group] &&
                               angular_probability_max[group] > Numerics::EPSILON;
            const double loss_sigma = h_sigma_loss[group];
            const double sigma_ratio = loss_sigma > Numerics::EPSILON
                ? h_sigma[group] / loss_sigma : 0.0;
            audit << group << ',' << ((group + 0.5) * grid.dg + grid.energy_min) << ','
                  << energy_probability_sum[group] << ','
                  << energy_raw_mass[group] << ','
                  << energy_directional_mass[group] << ','
                  << energy_retained_mass[group] << ','
                  << energy_mean_output[group] << ','
                  << angular_probability_min[group] << ','
                  << angular_probability_max[group] << ','
                  << angular_target_m2_deg2[group] << ','
                  << angular_discrete_m2_deg2[group] << ','
                  << angular_subcell_rows[group] << ','
                  << h_sigma[group] << ','
                  << sigma_ratio << ','
                  << active << '\n';
        }
    }

    std::cout << "Secondary kernel audit: energy active="
              << (grid.Ng - energy_zero_columns) << '/' << grid.Ng
              << ", energy invalid=" << energy_nonfinite_or_negative
              << ", source sigma invalid=" << source_sigma_invalid
              << ", max energy closure error=" << max_energy_closure_error
              << ", angular fallback rows=";
    int total_angular_fallback_rows = 0;
    for (int count : angular_fallback_rows) total_angular_fallback_rows += count;
    std::cout << total_angular_fallback_rows
              << ", angular invalid=" << angular_nonfinite_or_negative
              << ", max angular closure error=" << max_angular_closure_error
              << ", audit=secondary_kernel_audit.csv" << std::endl;
}

void BFPnSolver::initializeDistribution() {
    size_t nyz = (grid.Ny + 1) * (grid.Nz + 1);
    size_t n_angle = grid.Nmu * grid.Nom;
    double omega1_abs_center = std::numeric_limits<double>::max();
    double omega2_abs_center = std::numeric_limits<double>::max();
    for (int j = 0; j < grid.Nmu; ++j) {
        double v = angleMeshNode(j+1,grid.Nmu,grid.dv);
        omega1_abs_center = std::min(omega1_abs_center, std::abs(v));
    }
    for (int i = 0; i < grid.Nom; ++i) {
        double u = angleMeshNode(i+1,grid.Nom,grid.du);
        omega2_abs_center = std::min(omega2_abs_center, std::abs(u));
    }

    int omega1_center_count = 0;
    int omega2_center_count = 0;
    double angular_mass = 0.0;
    for (int j = 0; j < grid.Nmu; ++j) {
        double v = angleMeshNode(j+1,grid.Nmu,grid.dv);
        double delta = std::abs(v) - omega1_abs_center;
        if (std::abs(delta) < 0.25 * grid.dv) {
            ++omega1_center_count;
        }
        for (int i = 0; i < grid.Nom; ++i) {
            double u = angleMeshNode(i+1,grid.Nom,grid.du);
            double delta_u = std::abs(u) - omega2_abs_center;
            const double q0 = 1.0 + u * u + v * v;
            angular_mass += std::exp(-phys.a_2 * (delta * delta + delta_u * delta_u))
                          * std::pow(q0, -1.5) * grid.du * grid.dv * angleMeshAreaRatio(j*grid.Nom+i,grid.Nom,grid.Nmu,grid.du,grid.dv);
        }
    }
    for (int i = 0; i < grid.Nom; ++i) {
        double u = angleMeshNode(i+1,grid.Nom,grid.du);
        if (std::abs(std::abs(u) - omega2_abs_center) < 0.25 * grid.du) {
            ++omega2_center_count;
        }
    }
    if (phys.discrete_angle_delta) {
        angular_mass = 1.0;
    }

    double spatial_mass = 0.0;
    for (int j = 0; j <= grid.Nz; ++j) {
        double z = -0.5 * grid.Lz + j * grid.dz;
        double wz = phys.trapezoidal_yz && (j == 0 || j == grid.Nz) ? 0.5 : 1.0;
        for (int i = 0; i <= grid.Ny; ++i) {
            double y = -0.5 * grid.Ly + i * grid.dy;
            double wy = phys.trapezoidal_yz && (i == 0 || i == grid.Ny) ? 0.5 : 1.0;
            spatial_mass += wy * wz * std::exp(-phys.a_1 * (y * y + z * z));
        }
    }
    spatial_mass *= grid.dy * grid.dz;

    double energy_mass = 0.0;
    for (int ek = 0; ek < grid.Ng; ++ek) {
        double E = (ek + 0.5) * grid.dg + grid.energy_min;
        energy_mass += initialEnergyDensity(
            E, phys.sig_E, phys.beam_energy, phys.energy_tail_fraction,
            phys.energy_tail_offset, phys.energy_tail_sigma);
    }
    energy_mass *= grid.dg;

    double initial_mass = spatial_mass * angular_mass * energy_mass;
    if (!(initial_mass > 0.0) || !std::isfinite(initial_mass)) {
        throw std::runtime_error("Initial beam has invalid discrete phase-space mass");
    }
    double initial_scale = phys.normalize_initial_mass ? 1.0 / initial_mass : 1.0;
    std::cout << "Initial discrete masses: spatial=" << spatial_mass
              << ", angular=" << angular_mass << ", energy=" << energy_mass
              << ", scale=" << initial_scale << std::endl;

    if (phys.lite_memory) {
        size_t total = nyz * grid.Ng * n_angle;
        constexpr int block_size = 256;
        int grid_size = static_cast<int>((total + block_size - 1) / block_size);
        initializeLiteDistributionKernel<<<grid_size, block_size>>>(
            d_F.data(),
            d_Omend.data(),
            grid.Ny,
            grid.Nz,
            grid.Ng,
            static_cast<int>(n_angle),
            grid.Ly,
            grid.Lz,
            grid.dy,
            grid.dz,
            grid.dg,
            grid.energy_min,
            phys.a_1,
            phys.a_2,
            phys.sig_E,
            phys.beam_energy,
            phys.energy_tail_fraction,
            phys.energy_tail_offset,
            phys.energy_tail_sigma,
            omega1_abs_center,
            omega2_abs_center,
            omega1_center_count,
            omega2_center_count,
            grid.du,
            grid.dv,
            phys.discrete_angle_delta,
            initial_scale
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        return;
    }

    if (phys.streaming_full) {
        initializeStreamingStore();

        int energy_chunk = std::max(1, phys.streaming_energy_chunk);
        int max_active_energy = -1;
        constexpr int block_size = 256;
        for (int e0 = 0; e0 < grid.Ng; e0 += energy_chunk) {
            int ecount = std::min(energy_chunk, grid.Ng - e0);
            size_t chunk_size = static_cast<size_t>(ecount) * nyz * n_angle;
            int grid_size = static_cast<int>((chunk_size + block_size - 1) / block_size);
            initializeStreamingDistributionKernel<<<grid_size, block_size>>>(
                d_stream_F.data(),
                d_stream_f_F.data(),
                d_Omend.data(),
                grid.Ny,
                grid.Nz,
                grid.Ng,
                e0,
                ecount,
                static_cast<int>(n_angle),
                grid.Ly,
                grid.Lz,
                grid.dy,
                grid.dz,
                grid.dg,
                grid.energy_min,
                phys.a_1,
                phys.a_2,
                phys.sig_E,
                phys.beam_energy,
                phys.energy_tail_fraction,
                phys.energy_tail_offset,
                phys.energy_tail_sigma,
                omega1_abs_center,
                omega2_abs_center,
                omega1_center_count,
                omega2_center_count,
                grid.du,
                grid.dv,
                phys.discrete_angle_delta,
                initial_scale,
                phys.initial_energy_dg_projection
            );
            CUDA_CHECK(cudaGetLastError());
            size_t host_offset = static_cast<size_t>(e0) * nyz * n_angle;
            std::vector<double> h_chunk(chunk_size);
            CUDA_CHECK(cudaMemcpy(h_chunk.data(),
                                  d_stream_F.data(),
                                  chunk_size * sizeof(double),
                                  cudaMemcpyDeviceToHost));
            const size_t per_energy = nyz * n_angle;
            for (int local_e = 0; local_e < ecount; ++local_e) {
                const double* begin = h_chunk.data() + static_cast<size_t>(local_e) * per_energy;
                const double* end = begin + per_energy;
                if (std::any_of(begin, end, [](double value) { return value != 0.0; })) {
                    max_active_energy = e0 + local_e;
                }
            }
            writeStore(stream_F_path, host_offset, h_chunk.data(), chunk_size);
            CUDA_CHECK(cudaMemcpy(h_chunk.data(),
                                  d_stream_f_F.data(),
                                  chunk_size * sizeof(double),
                                  cudaMemcpyDeviceToHost));
            writeStore(stream_f_F_path, host_offset, h_chunk.data(), chunk_size);
        }
        stream_max_active_energy[stream_F_path] = max_active_energy;
        stream_max_active_energy[stream_F1_path] = -1;
        return;
    }

    std::vector<double> h_F(nyz * grid.Ng * n_angle, 0.0);
    std::vector<double> h_f_F(nyz * grid.Ng * n_angle, 0.0);
    std::vector<double> h_Omend(n_angle * 2);
    d_Omend.copyToHost(h_Omend.data(), n_angle * 2);

    // 初始化f_1 (空间-角度)
    for (int k = 0; k < n_angle; k++) {
        double omega1 = h_Omend[k * 2 + 0];
        double omega2 = h_Omend[k * 2 + 1];

        for (int j = 0; j <= grid.Nz; j++) {
            for (int i = 0; i <= grid.Ny; i++) {
                double y = -0.5 * grid.Ly + i * grid.dy;
                double z = -0.5 * grid.Lz + j * grid.dz;

                double domega1 = std::abs(omega1) - omega1_abs_center;
                double domega2 = std::abs(omega2) - omega2_abs_center;
                double angular = std::exp(-phys.a_2
                    * (domega1 * domega1 + domega2 * domega2));
                if (phys.discrete_angle_delta) {
                    bool selected = std::abs(domega1) < 0.25 * grid.dv
                                 && std::abs(domega2) < 0.25 * grid.du;
                    angular = selected
                        ? 1.0 / (omega1_center_count * omega2_center_count
                                 * grid.du * grid.dv)
                        : 0.0;
                }
                double f1 = initial_scale
                          * std::exp(-phys.a_1 * (y * y + z * z)) * angular;

                // 初始化能量分布 (高斯)
                for (int ek = 0; ek < grid.Ng; ek++) {
                    double E = (ek + 0.5) * grid.dg + grid.energy_min;
                    double f2 = 0.0;
                    double f2_slope = 0.0;
                    initialEnergyDgCoefficients(
                        E, grid.dg, phys.sig_E, phys.beam_energy,
                        phys.energy_tail_fraction, phys.energy_tail_offset,
                        phys.energy_tail_sigma, phys.initial_energy_dg_projection,
                        f2, f2_slope);

                    int idx = (ek * nyz + j * (grid.Ny+1) + i) * n_angle + k;
                    h_F[idx] = f1 * f2;
                    h_f_F[idx] = f1 * f2_slope;
                }
            }
        }
    }

    d_F.copyFromHost(h_F.data(), nyz * grid.Ng * n_angle);
    if (!phys.lite_memory) {
        d_f_F.copyFromHost(h_f_F.data(), nyz * grid.Ng * n_angle);
        d_F1.setZero();
        d_f_F1.setZero();
    }
}

void BFPnSolver::initializeStreamingStore() {
    const size_t nyz = static_cast<size_t>(grid.Ny + 1) * (grid.Nz + 1);
    const size_t n_angle = static_cast<size_t>(grid.Nmu) * grid.Nom;
    const size_t total = nyz * static_cast<size_t>(grid.Ng) * n_angle;
    const size_t bytes = total * sizeof(double);

    std::string dir = phys.streaming_dir.empty() ? std::string("/tmp") : phys.streaming_dir;
    if (!dir.empty() && dir.back() == '/') {
        dir.pop_back();
    }
    if (mkdir(dir.c_str(), 0777) != 0 && errno != EEXIST) {
        throw std::runtime_error("Cannot create streaming directory: " + dir);
    }
    std::string prefix = "bfpn_stream_" + std::to_string(static_cast<long long>(getpid())) + "_";
    stream_F_path = dir + "/" + prefix + "F.bin";
    stream_f_F_path = dir + "/" + prefix + "f_F.bin";
    stream_F1_path = dir + "/" + prefix + "F1.bin";
    stream_f_F1_path = dir + "/" + prefix + "f_F1.bin";
    stream_primary_stage_F_path = dir + "/" + prefix + "primary_stage_F.bin";
    stream_primary_stage_f_F_path = dir + "/" + prefix + "primary_stage_f_F.bin";

    // Scheme A source recomputation is faster than a source.bin write/read pass.
    const bool needs_source_cache = false;
    if (needs_source_cache) {
        stream_source_path = dir + "/" + prefix + "source.bin";
    }

    size_t file_count = phys.primary_only ? 2 : (needs_source_cache ? 7 : 6);
    std::cout << "Streaming backing store: " << formatGiB(bytes * file_count)
              << " across " << file_count << " files in " << dir << std::endl;

    auto create_zero_file = [bytes](const std::string& path) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("Cannot create streaming file: " + path);
        }
        if (bytes > 0) {
            out.seekp(static_cast<std::streamoff>(bytes - 1));
            char zero = 0;
            out.write(&zero, 1);
        }
        if (!out) {
            throw std::runtime_error("Cannot size streaming file: " + path);
        }
    };

    create_zero_file(stream_F_path);
    create_zero_file(stream_f_F_path);
    if (!phys.primary_only) {
        create_zero_file(stream_F1_path);
        create_zero_file(stream_f_F1_path);
        create_zero_file(stream_primary_stage_F_path);
        create_zero_file(stream_primary_stage_f_F_path);
        if (needs_source_cache) {
            create_zero_file(stream_source_path);
        }
    }
}

void BFPnSolver::cleanupStreamingStore() {
    for (auto& item : stream_fds) {
        if (item.second >= 0) {
            close(item.second);
        }
    }
    stream_fds.clear();

    auto remove_if_present = [](const std::string& path) {
        if (!path.empty()) {
            std::remove(path.c_str());
        }
    };
    remove_if_present(stream_F_path);
    remove_if_present(stream_f_F_path);
    remove_if_present(stream_F1_path);
    remove_if_present(stream_f_F1_path);
    remove_if_present(stream_primary_stage_F_path);
    remove_if_present(stream_primary_stage_f_F_path);
    remove_if_present(stream_source_path);
}

int BFPnSolver::getStoreFd(const std::string& path) const {
    auto it = stream_fds.find(path);
    if (it != stream_fds.end()) {
        return it->second;
    }
    int fd = open(path.c_str(), O_RDWR);
    if (fd < 0) {
        throw std::runtime_error("Cannot open streaming backing file: " + path);
    }
    stream_fds[path] = fd;
    return fd;
}

void BFPnSolver::readStore(const std::string& path,
                           size_t element_offset,
                           double* dst,
                           size_t count) const {
    int fd = getStoreFd(path);
    readStoreFd(fd, path, element_offset, dst, count);
}

void BFPnSolver::writeStore(const std::string& path,
                            size_t element_offset,
                            const double* src,
                            size_t count) const {
    int fd = getStoreFd(path);
    writeStoreFd(fd, path, element_offset, src, count);
}

const double* BFPnSolver::reduceDevicePartials(size_t count, cudaStream_t stream) {
    if (count == 0) {
        return nullptr;
    }
    constexpr int block_size = 256;
    const double* input = d_reduction_sums.data();
    double* output = d_reduction_scratch.data();
    size_t remaining = count;
    while (remaining > 1) {
        size_t blocks = (remaining + block_size * 2 - 1) / (block_size * 2);
        reduceSumKernel<<<static_cast<int>(blocks), block_size,
                          block_size * sizeof(double), stream>>>(
            input, output, remaining
        );
        CUDA_CHECK(cudaGetLastError());
        remaining = blocks;
        const double* next_input = output;
        output = (output == d_reduction_scratch.data())
               ? d_reduction_sums.data() : d_reduction_scratch.data();
        input = next_input;
    }
    return input;
}

double BFPnSolver::reducePartialsToHost(size_t count, cudaStream_t stream) {
    const double* scalar = reduceDevicePartials(count, stream);
    if (!scalar) return 0.0;
    double value = 0.0;
    CUDA_CHECK(cudaMemcpyAsync(&value, scalar, sizeof(double),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return value;
}

void BFPnSolver::solve(double tFinal) {
    if (phys.streaming_full) {
        solveStreamingFull(tFinal);
        return;
    }

    if (phys.save_eq10a_term_history) {
        throw std::runtime_error("--save-eq10a-term-history requires --streaming-full");
    }
    if (!phys.uv_dose_depths.empty() &&
        (phys.lite_memory || phys.primary_only || phys.energy_only)) {
        throw std::runtime_error("--uv-dose-depths requires full primary and secondary states");
    }

    std::vector<double> idd_history;
    std::vector<double> total_idd_history;
    std::vector<double> angle_idd_history;
    std::vector<double> total_angle_idd_history;
    std::vector<double> idd_plus_angle_history;
    std::vector<double> total_idd_plus_angle_history;
    std::vector<double> proxy_history;
    std::vector<double> energy_moment_history;
    std::vector<char> spot_saved(phys.spot_depths.size(), 0);
    std::vector<char> uv_dose_saved(phys.uv_dose_depths.size(), 0);
    double t = 0.0;
    int step = 0;
    int max_steps = static_cast<int>(std::ceil(tFinal / grid.dt - 1e-12));
    StepProfile profile;

    std::cout << "Starting BFPn solver..." << std::endl;
    std::cout << "Grid: " << grid.Nx << "x" << grid.Ny << "x" << grid.Nz
              << ", Energy: " << grid.Ng << ", Angle: " << grid.Nmu << "x" << grid.Nom << std::endl;
    if (phys.lite_memory) {
        std::cout << "Mode: lite-memory primary-only (no secondary, no DG slope, no YZ/angular transport)" << std::endl;
    }

    while (step < max_steps) {
        auto step_start = Clock::now();
        if (phys.lite_memory) {
            auto phase_start = Clock::now();
            stepLitePrimary();
            profile.energy_seconds += secondsSince(phase_start);

            phase_start = Clock::now();
            double idd = computeIntegratedDepthDoseLite();
            profile.diagnostics_seconds += secondsSince(phase_start);
            idd_history.push_back(idd);
            proxy_history.push_back(0.0);

            t += grid.dt;
            step++;

            if (step % 100 == 0) {
                std::cout << "Step " << step << ", t = " << t << "/" << tFinal
                          << ", IDD = " << idd << std::endl;
            }
            profile.total_seconds += secondsSince(step_start);
            profile.steps++;
            continue;
        }

        if (phys.energy_only) {
            stepPrimaryEnergyOnly(phys.profile_steps ? &profile : nullptr);
        } else if (!phys.primary_only) {
            stepCoupled(phys.profile_steps ? &profile : nullptr);
        } else {
            stepPrimary(0, t, phys.profile_steps ? &profile : nullptr);
        }

        auto diagnostics_start = Clock::now();
        double idd = computeIntegratedDepthDose();
        double total_idd = idd;
        if (!phys.primary_only && !phys.energy_only &&
            phys.eq15_straggling && !phys.legacy_energy) {
            total_idd = computeIntegratedDepthDose(true);
        }
        double primary_angle_idd = 0.0;
        double total_angle_idd = 0.0;
        if (!phys.no_angle) {
            const int nyz = (grid.Ny + 1) * (grid.Nz + 1);
            primary_angle_idd = angle_solver->computeIntegratedAngularEnergyMoment(
                d_F.data(), d_f_F.data(), d_sig_trg.data(), d_en.data(),
                nyz, grid.Ng, grid.Ny, grid.Nz, grid.dg, grid.dy, grid.dz,
                phys.density, phys.trapezoidal_yz);
            total_angle_idd = primary_angle_idd;
            if (!phys.primary_only && !phys.energy_only) {
                total_angle_idd += angle_solver->computeIntegratedAngularEnergyMoment(
                    d_F1.data(), d_f_F1.data(), d_sig_trg.data(), d_en.data(),
                    nyz, grid.Ng, grid.Ny, grid.Nz, grid.dg, grid.dy, grid.dz,
                    phys.density, phys.trapezoidal_yz);
            }
        }
        double proxy = computeScalarDoseProxy();
        idd_history.push_back(idd);
        total_idd_history.push_back(total_idd);
        angle_idd_history.push_back(primary_angle_idd);
        total_angle_idd_history.push_back(total_angle_idd);
        idd_plus_angle_history.push_back(idd + primary_angle_idd);
        total_idd_plus_angle_history.push_back(total_idd + total_angle_idd);
        proxy_history.push_back(proxy);
        if (phys.save_energy_moments) {
            std::vector<double> moments = computeEnergyMoments();
            energy_moment_history.insert(energy_moment_history.end(),
                                         moments.begin(),
                                         moments.end());
        }
        profile.diagnostics_seconds += secondsSince(diagnostics_start);

        t += grid.dt;
        step++;
        profile.total_seconds += secondsSince(step_start);
        profile.steps++;

        for (size_t i = 0; i < phys.spot_depths.size(); ++i) {
            if (!spot_saved[i] && t + 0.5 * grid.dt >= phys.spot_depths[i]) {
                saveSpotPlane(phys.spot_depths[i], t);
                spot_saved[i] = 1;
            }
        }
        for (size_t i = 0; i < phys.uv_dose_depths.size(); ++i) {
            if (!uv_dose_saved[i] && t + 0.5 * grid.dt >= phys.uv_dose_depths[i]) {
                saveUvDosePlane(phys.uv_dose_depths[i], t, idd, total_idd);
                uv_dose_saved[i] = 1;
            }
        }

        if (step % 100 == 0) {
            std::cout << "Step " << step << ", t = " << t << "/" << tFinal
                      << ", IDD = " << idd << std::endl;
        }
    }

    saveResults(idd_history, "idd_output.txt");
    saveResults(angle_idd_history, "idd_angle_102a_output.txt");
    saveResults(idd_plus_angle_history, "idd_102_plus_102a_output.txt");
    if (phys.primary_idd_rangeout_kernel) {
        savePrimaryRangeoutIdd(idd_history);
    }
    if (!phys.primary_only && !phys.energy_only) {
        saveResults(total_idd_history, "idd_total_output.txt");
        saveResults(total_angle_idd_history, "idd_total_angle_102a_output.txt");
        saveResults(total_idd_plus_angle_history, "idd_total_102_plus_102a_output.txt");
    }
    saveResults(proxy_history, "dose_output.txt");
    if (phys.save_energy_moments) {
        saveEnergyMoments(energy_moment_history, "energy_moments.txt");
    }
    std::cout << "Solver completed. Primary Eq.24 IDD saved to idd_output.txt" << std::endl;
    std::cout << "Eq. (102a) angular moment saved to idd_angle_102a_output.txt" << std::endl;
    std::cout << "Eq. (102)+(102a) saved to idd_102_plus_102a_output.txt" << std::endl;
    std::cout << "Diagnostic scalar proxy saved to dose_output.txt" << std::endl;
    if (phys.profile_steps) {
        printStepProfile(profile);
    }
}

void BFPnSolver::streamingEnergyStep(const std::string& F_path,
                                     const std::string& f_F_path,
                                     const std::string* primary_F_path,
                                     const std::string* primary_f_F_path,
                                     bool is_secondary,
                                     double dt,
                                     double* idd_accum,
                                     bool reuse_secondary_source,
                                     const std::string* secondary_source_cache_path,
                                     bool read_cached_secondary_source,
                                     bool write_cached_secondary_source,
                                     EnergyTiming* timing,
                                     const std::string* primary_old_F_path,
                                     const std::string* primary_old_f_F_path,
                                     const std::string* snapshot_F_path,
                                     const std::string* snapshot_f_F_path,
                                     double* total_primary_idd_accum,
                                     double modal_step_start_depth,
                                     bool modal_apply_full_step) {
    const size_t nyz = static_cast<size_t>(grid.Ny + 1) * (grid.Nz + 1);
    const size_t n_angle = static_cast<size_t>(grid.Nmu) * grid.Nom;
    const size_t n_per_E = nyz * n_angle;
    const size_t requested_lane_chunk = static_cast<size_t>(std::max(1, phys.streaming_lane_chunk));
    const size_t lane_chunk = alignedLaneChunk(requested_lane_chunk, n_angle);

    constexpr int block_size = 256;
    const size_t max_lanes = std::min(lane_chunk, n_per_E);
    const size_t max_chunk_size = static_cast<size_t>(grid.Ng) * max_lanes;
    h_stream_lane.resize(max_chunk_size);
    h_stream_f_lane.resize(max_chunk_size);
    h_stream_chunk.resize(max_chunk_size);
    h_stream_f_chunk.resize(max_chunk_size);
    if (is_secondary && primary_F_path && primary_f_F_path) {
        h_stream_primary_lane.resize(max_chunk_size);
        h_stream_primary_f_lane.resize(max_chunk_size);
        if (primary_old_F_path && primary_old_f_F_path) {
            h_stream_primary_old_lane.resize(max_chunk_size);
            h_stream_primary_old_f_lane.resize(max_chunk_size);
        }
    }
    cudaStream_t stream = stream_primary[0];
    const int F_fd = getStoreFd(F_path);
    const int f_F_fd = getStoreFd(f_F_path);
    const int primary_F_fd = primary_F_path ? getStoreFd(*primary_F_path) : -1;
    const int primary_f_F_fd = primary_f_F_path ? getStoreFd(*primary_f_F_path) : -1;
    const int primary_old_F_fd = primary_old_F_path ? getStoreFd(*primary_old_F_path) : -1;
    const int primary_old_f_F_fd = primary_old_f_F_path ? getStoreFd(*primary_old_f_F_path) : -1;
    const int snapshot_F_fd = snapshot_F_path ? getStoreFd(*snapshot_F_path) : -1;
    const int snapshot_f_F_fd = snapshot_f_F_path ? getStoreFd(*snapshot_f_F_path) : -1;
    const int source_cache_fd = secondary_source_cache_path
                              ? getStoreFd(*secondary_source_cache_path) : -1;
    double* host_F[2] = {h_stream_lane.data(), h_stream_chunk.data()};
    double* host_f[2] = {h_stream_f_lane.data(), h_stream_f_chunk.data()};
    std::future<double> pending_write[2];
    bool write_pending[2] = {false, false};
    const bool pipeline_writes = !write_cached_secondary_source;
    cudaEvent_t copy_begin = nullptr, copy_end = nullptr;
    cudaEvent_t source_io_begin = nullptr, source_io_end = nullptr;
    cudaEvent_t source_begin = nullptr, source_end = nullptr;
    cudaEvent_t recurrence_begin = nullptr, recurrence_end = nullptr;
    if (timing) {
        CUDA_CHECK(cudaEventCreate(&copy_begin));
        CUDA_CHECK(cudaEventCreate(&copy_end));
        CUDA_CHECK(cudaEventCreate(&source_io_begin));
        CUDA_CHECK(cudaEventCreate(&source_io_end));
        CUDA_CHECK(cudaEventCreate(&source_begin));
        CUDA_CHECK(cudaEventCreate(&source_end));
        CUDA_CHECK(cudaEventCreate(&recurrence_begin));
        CUDA_CHECK(cudaEventCreate(&recurrence_end));
    }
    auto stored_bound = [&](const std::string& path) {
        auto it = stream_max_active_energy.find(path);
        return it == stream_max_active_energy.end() ? grid.Ng - 1 : it->second;
    };
    int output_max_active_energy = stored_bound(F_path);
    if (is_secondary) {
        if (primary_F_path && stream_source_energy_nonincreasing) {
            output_max_active_energy = std::max(output_max_active_energy,
                                                stored_bound(*primary_F_path));
        } else {
            output_max_active_energy = grid.Ng - 1;
        }
    }
    const bool primary_modal_candidate =
        !is_secondary && !phys.primary_energy_loss_modal_kernel_path.empty() &&
        modal_step_start_depth >=
            phys.primary_energy_loss_modal_kernel_start_depth - 1.0e-12 &&
        modal_step_start_depth <
            phys.primary_energy_loss_modal_kernel_end_depth - 1.0e-12;
    bool primary_modal_loss = primary_modal_candidate;
    bool primary_modal_identity = false;
    bool primary_modal_after_loss = false;
    double modal_transition_dt = dt;
    if (primary_modal_candidate) {
        if (primary_loss_modal_nnz <= 0) {
            throw std::runtime_error("Primary energy-loss modal kernel was not initialized");
        }
        const bool use_after_kernel =
            primary_loss_modal_after_nnz > 0 &&
            modal_step_start_depth >= phys.primary_energy_loss_modal_kernel_switch_depth - 1.0e-12;
        const double modal_dx = use_after_kernel
                              ? primary_loss_modal_after_dx
                              : primary_loss_modal_dx;
        const bool modal_full_step = modal_dx > 0.0 &&
                                     std::abs(dt - modal_dx) <= 1.0e-10;
        const bool modal_half_step = modal_dx > 0.0 &&
                                     std::abs(2.0 * dt - modal_dx) <= 1.0e-10;
        if (!modal_full_step && !modal_half_step) {
            std::ostringstream error;
            error << "--primary-energy-loss-modal-kernel requires energy step dt="
                  << modal_dx << " cm, got " << dt
                  << " cm. Use a grid/substep choice whose full or half step matches the kernel.";
            throw std::runtime_error(error.str());
        }
        if (modal_half_step) {
            // A full-depth conditional transition replaces both local energy
            // half-steps for its input groups.
            primary_modal_loss = modal_apply_full_step;
            primary_modal_identity = !modal_apply_full_step;
            modal_transition_dt = modal_dx;
        }
        primary_modal_after_loss = use_after_kernel;
        output_max_active_energy = grid.Ng - 1;
    }
    const double* energy_S_s = is_secondary ? d_S_s.data() : d_primary_S_s.data();
    const double* energy_sigma_c = is_secondary
        ? d_sigma_c.data() : d_primary_sigma_c.data();
    const double* energy_T_c = is_secondary ? d_T_c.data() : d_primary_T_c.data();
    double* strict_factors = is_secondary
        ? d_stream_secondary_energy_factors.data()
        : d_stream_primary_energy_factors.data();
    bool& strict_factors_valid = is_secondary
        ? stream_secondary_strict_factors_valid
        : stream_primary_strict_factors_valid;
    // The strict CN straggling solve is elliptic in energy: every group is
    // coupled through the block solve, so an active-front truncation is invalid.
    if (phys.eq15_straggling) output_max_active_energy = grid.Ng - 1;
    const int active_energy_groups = phys.no_zero_chunk_skip
                                   ? grid.Ng
                                   : std::max(1, output_max_active_energy + 1);

    const bool strict_straggling = phys.eq15_straggling && !phys.legacy_energy;
    if (strict_straggling) {
        const bool factors_match =
            strict_factors_valid &&
            stream_strict_factors_groups == active_energy_groups &&
            stream_strict_factors_dt == dt &&
            stream_strict_factors_dg == grid.dg &&
            stream_strict_factors_density == phys.energy_density &&
            stream_strict_factors_t_weighted_penalty == phys.t_weighted_sipg_penalty &&
            stream_strict_factors_t_noflux_boundary == phys.strict_t_noflux_boundary;
        if (!phys.cache_strict_energy_factors || !factors_match) {
            factorStrictStreamingEnergyKernel<<<static_cast<unsigned int>(n_angle), 1, 0, stream>>>(
                strict_factors,
                energy_S_s, energy_sigma_c, energy_T_c,
                active_energy_groups, dt, grid.dg, phys.energy_density,
                phys.t_weighted_sipg_penalty,
                phys.strict_t_noflux_boundary, static_cast<int>(n_angle));
            CUDA_CHECK(cudaGetLastError());
            if (phys.cache_strict_energy_factors) {
                strict_factors_valid = true;
                stream_strict_factors_groups = active_energy_groups;
                stream_strict_factors_dt = dt;
                stream_strict_factors_dg = grid.dg;
                stream_strict_factors_density = phys.energy_density;
                stream_strict_factors_t_weighted_penalty = phys.t_weighted_sipg_penalty;
                stream_strict_factors_t_noflux_boundary = phys.strict_t_noflux_boundary;
            }
        }
    }

    int chunk_index = 0;
    for (size_t lane0 = 0; lane0 < n_per_E;
         lane0 += lane_chunk, ++chunk_index) {
        int lanes = static_cast<int>(std::min(lane_chunk, n_per_E - lane0));
        size_t chunk_size = static_cast<size_t>(active_energy_groups) * lanes;
        const bool full_lane_chunk = lane0 == 0 && static_cast<size_t>(lanes) == n_per_E;
        int slot = chunk_index & 1;
        if (write_pending[slot]) {
            double write_seconds = pending_write[slot].get();
            if (timing) timing->copy_out_seconds += write_seconds;
            write_pending[slot] = false;
        }
        auto read_lane_chunk = [&](int fd, const std::string& path, double* dst) {
            if (full_lane_chunk) {
                readStoreFd(fd, path, 0, dst, chunk_size);
            } else {
                for (int ek = 0; ek < active_energy_groups; ++ek) {
                    size_t src = static_cast<size_t>(ek) * n_per_E + lane0;
                    size_t out = static_cast<size_t>(ek) * lanes;
                    readStoreFd(fd, path, src, dst + out, lanes);
                }
            }
        };
        auto write_lane_chunk = [&](int fd, const std::string& path, const double* src) {
            if (full_lane_chunk) {
                writeStoreFd(fd, path, 0, src, chunk_size);
            } else {
                for (int ek = 0; ek < active_energy_groups; ++ek) {
                    size_t in = static_cast<size_t>(ek) * lanes;
                    size_t dst = static_cast<size_t>(ek) * n_per_E + lane0;
                    writeStoreFd(fd, path, dst, src + in, lanes);
                }
            }
        };

        auto timing_start = Clock::now();
        auto f_read = std::async(std::launch::async, [&] {
            read_lane_chunk(f_F_fd, f_F_path, host_f[slot]);
        });
        read_lane_chunk(F_fd, F_path, host_F[slot]);
        f_read.get();
        if (snapshot_F_path && snapshot_f_F_path) {
            auto snapshot_f_write = std::async(std::launch::async, [&] {
                write_lane_chunk(snapshot_f_F_fd, *snapshot_f_F_path, host_f[slot]);
            });
            write_lane_chunk(snapshot_F_fd, *snapshot_F_path, host_F[slot]);
            snapshot_f_write.get();
        }
        if (timing) {
            timing->copy_in_seconds += secondsSince(timing_start);
            CUDA_CHECK(cudaEventRecord(copy_begin, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_stream_old_F.data(),
                                   host_F[slot],
                                   chunk_size * sizeof(double),
                                   cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(d_stream_old_f_F.data(),
                                   host_f[slot],
                                   chunk_size * sizeof(double),
                                   cudaMemcpyHostToDevice,
                                   stream));
        if (primary_modal_loss || primary_modal_identity) {
            CUDA_CHECK(cudaMemcpyAsync(d_stream_modal_old_F.data(),
                                       d_stream_old_F.data(),
                                       chunk_size * sizeof(double),
                                       cudaMemcpyDeviceToDevice,
                                       stream));
            CUDA_CHECK(cudaMemcpyAsync(d_stream_modal_old_f.data(),
                                       d_stream_old_f_F.data(),
                                       chunk_size * sizeof(double),
                                       cudaMemcpyDeviceToDevice,
                                       stream));
            const int modal_mask_blocks =
                static_cast<int>((chunk_size + block_size - 1) / block_size);
            zeroPrimaryModalInputGroupsKernel<<<modal_mask_blocks, block_size, 0, stream>>>(
                d_stream_old_F.data(),
                d_stream_old_f_F.data(),
                primary_modal_after_loss
                    ? d_primary_loss_modal_after_input_mask.data()
                    : d_primary_loss_modal_input_mask.data(),
                active_energy_groups,
                lanes);
            CUDA_CHECK(cudaGetLastError());
        }
        if (timing) {
            CUDA_CHECK(cudaEventRecord(copy_end, stream));
        }

        const bool source_time_centered = is_secondary && primary_old_F_path &&
                                          primary_old_f_F_path;
        const bool can_reuse_source = is_secondary && !source_time_centered &&
                                      reuse_secondary_source &&
                                      !phys.strict_secondary_source_slope &&
                                      primary_F_path && primary_f_F_path &&
                                      full_lane_chunk &&
                                      chunk_size <= d_stream_primary_F.getSize();
        const bool can_read_cached_source = is_secondary && !can_reuse_source &&
                                            read_cached_secondary_source &&
                                            secondary_source_cache_path;
        const bool can_write_cached_source = is_secondary && !can_reuse_source &&
                                             write_cached_secondary_source &&
                                             secondary_source_cache_path;
        if (can_read_cached_source) {
            timing_start = Clock::now();
            read_lane_chunk(source_cache_fd, *secondary_source_cache_path,
                            h_stream_primary_lane.data());
            if (timing) {
                timing->secondary_source_io_seconds += secondsSince(timing_start);
                CUDA_CHECK(cudaEventRecord(source_io_begin, stream));
            }
            CUDA_CHECK(cudaMemcpyAsync(d_stream_primary_F.data(),
                                       h_stream_primary_lane.data(),
                                       chunk_size * sizeof(double),
                                       cudaMemcpyHostToDevice,
                                       stream));
            if (timing) {
                CUDA_CHECK(cudaEventRecord(source_io_end, stream));
            }
        } else if (is_secondary && primary_F_path && primary_f_F_path && !can_reuse_source) {
            timing_start = Clock::now();
            auto primary_f_read = std::async(std::launch::async, [&] {
                read_lane_chunk(primary_f_F_fd, *primary_f_F_path,
                                h_stream_primary_f_lane.data());
            });
            read_lane_chunk(primary_F_fd, *primary_F_path, h_stream_primary_lane.data());
            primary_f_read.get();
            if (source_time_centered) {
                auto primary_old_f_read = std::async(std::launch::async, [&] {
                    read_lane_chunk(primary_old_f_F_fd, *primary_old_f_F_path,
                                    h_stream_primary_old_f_lane.data());
                });
                read_lane_chunk(primary_old_F_fd, *primary_old_F_path,
                                h_stream_primary_old_lane.data());
                primary_old_f_read.get();
            }
            if (timing) {
                timing->secondary_source_io_seconds += secondsSince(timing_start);
                CUDA_CHECK(cudaEventRecord(source_io_begin, stream));
            }
            CUDA_CHECK(cudaMemcpyAsync(d_stream_F1.data(),
                                       h_stream_primary_lane.data(),
                                       chunk_size * sizeof(double),
                                       cudaMemcpyHostToDevice,
                                       stream));
            CUDA_CHECK(cudaMemcpyAsync(d_stream_primary_f_F.data(),
                                       source_time_centered
                                           ? h_stream_primary_old_f_lane.data()
                                           : h_stream_primary_f_lane.data(),
                                       chunk_size * sizeof(double),
                                       cudaMemcpyHostToDevice,
                                       stream));
            if (source_time_centered) {
                CUDA_CHECK(cudaMemcpyAsync(d_stream_f_F1.data(),
                                           h_stream_primary_f_lane.data(),
                                           chunk_size * sizeof(double),
                                           cudaMemcpyHostToDevice,
                                           stream));
                CUDA_CHECK(cudaMemcpyAsync(d_stream_primary_F.data(),
                                           h_stream_primary_old_lane.data(),
                                           chunk_size * sizeof(double),
                                           cudaMemcpyHostToDevice,
                                           stream));
            } else {
                CUDA_CHECK(cudaMemsetAsync(d_stream_primary_F.data(), 0,
                                           chunk_size * sizeof(double),
                                           stream));
            }
            if (timing) {
                CUDA_CHECK(cudaEventRecord(source_io_end, stream));
                CUDA_CHECK(cudaEventRecord(source_begin, stream));
            }

            constexpr int source_out_tile = 64;
            dim3 source_grid(
                static_cast<unsigned int>((lanes + block_size - 1) / block_size),
                static_cast<unsigned int>((active_energy_groups + source_out_tile - 1) /
                                          source_out_tile)
            );
            streamingSecondarySourceTiledEnergyKernel<source_out_tile><<<source_grid, block_size, 0, stream>>>(
                d_stream_F1.data(),
                source_time_centered ? d_stream_f_F1.data() : d_stream_primary_f_F.data(),
                source_time_centered ? d_stream_F.data() : d_stream_primary_F.data(),
                phys.strict_secondary_source_slope ? d_stream_f_F.data() : nullptr,
                d_ker_e1.data(),
                d_ker_e2.data(),
                d_ker_v_col_ptr.data(),
                d_ker_v_in_idx.data(),
                d_ker_v_sparse_values.data(),
                d_ker_e_begin.data(),
                d_ker_e_end.data(),
                d_ker_e_ptr.data(),
                d_ker_e_in_idx.data(),
                d_ker_e_tile_ptr.data(),
                d_ker_e_tile_in_idx.data(),
                grid.Ng,
                active_energy_groups,
                lanes,
                lane0,
                static_cast<int>(n_angle),
                grid.dg,
                phys.paper_strict || phys.secondary_source_q1_only,
                phys.legacy_secondary_source_dg
            );
            CUDA_CHECK(cudaGetLastError());
            if (source_time_centered) {
                // The kernel above consumed the post-energy primary state.  Its
                // input buffers now hold the pre-energy endpoint, so build the
                // second source and average both endpoint sources for CN.
                streamingSecondarySourceTiledEnergyKernel<source_out_tile><<<source_grid, block_size, 0, stream>>>(
                    d_stream_primary_F.data(),
                    d_stream_primary_f_F.data(),
                    d_stream_F1.data(),
                    phys.strict_secondary_source_slope ? d_stream_f_F1.data() : nullptr,
                    d_ker_e1.data(), d_ker_e2.data(), d_ker_v_col_ptr.data(),
                    d_ker_v_in_idx.data(), d_ker_v_sparse_values.data(),
                    d_ker_e_begin.data(), d_ker_e_end.data(), d_ker_e_ptr.data(), d_ker_e_in_idx.data(), d_ker_e_tile_ptr.data(), d_ker_e_tile_in_idx.data(), grid.Ng,
                    active_energy_groups, lanes, lane0, static_cast<int>(n_angle),
                    grid.dg, phys.paper_strict || phys.secondary_source_q1_only,
                    phys.legacy_secondary_source_dg
                );
                CUDA_CHECK(cudaGetLastError());
                const int source_blocks = static_cast<int>((chunk_size + block_size - 1) /
                                                           block_size);
                averageSecondarySourceKernel<<<source_blocks, block_size, 0, stream>>>(
                    d_stream_F.data(), d_stream_F1.data(), chunk_size);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaMemcpyAsync(d_stream_primary_F.data(), d_stream_F.data(),
                                           chunk_size * sizeof(double),
                                           cudaMemcpyDeviceToDevice, stream));
                if (phys.strict_secondary_source_slope) {
                    averageSecondarySourceKernel<<<source_blocks, block_size, 0, stream>>>(
                        d_stream_f_F.data(), d_stream_f_F1.data(), chunk_size);
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaMemcpyAsync(d_stream_primary_f_F.data(),
                                               d_stream_f_F.data(),
                                               chunk_size * sizeof(double),
                                               cudaMemcpyDeviceToDevice, stream));
                }
            }
            if (timing) {
                CUDA_CHECK(cudaEventRecord(source_end, stream));
            }
        }

        if (timing) CUDA_CHECK(cudaEventRecord(recurrence_begin, stream));
        int grid_size = static_cast<int>((lanes + block_size - 1) / block_size);
        if (strict_straggling) {
            strictStreamingEnergyDgCnKernel<<<grid_size, block_size, 0, stream>>>(
                d_stream_old_F.data(), d_stream_old_f_F.data(),
                d_stream_F.data(), d_stream_f_F.data(),
                is_secondary ? d_stream_primary_F.data() : nullptr,
                (is_secondary && phys.strict_secondary_source_slope)
                    ? d_stream_f_F.data() : nullptr,
                strict_factors,
                active_energy_groups, lanes, dt, is_secondary, static_cast<int>(n_angle));
        } else {
            streamingEnergyDgCnKernel<<<grid_size, block_size, 0, stream>>>(
                d_stream_old_F.data(),
                d_stream_old_f_F.data(),
                d_stream_F.data(),
                d_stream_f_F.data(),
                is_secondary ? d_stream_primary_F.data() : nullptr,
                energy_S_s,
                energy_sigma_c,
                energy_T_c,
                active_energy_groups,
                lanes,
                dt,
                grid.dg,
                phys.energy_density,
                phys.legacy_energy,
                phys.eq15_straggling,
                is_secondary
            );
        }
        CUDA_CHECK(cudaGetLastError());
        if (is_secondary && phys.secondary_outflow_slope_reconstruction) {
            reconstructLowEnergyOutflowSlopeKernel<<<grid_size, block_size, 0, stream>>>(
                d_stream_F.data(), d_stream_f_F.data(), active_energy_groups, lanes);
            CUDA_CHECK(cudaGetLastError());
        }
        if (primary_modal_identity) {
            const int modal_blocks = static_cast<int>((chunk_size + block_size - 1) /
                                                       block_size);
            restorePrimaryModalInputGroupsKernel<<<modal_blocks, block_size, 0, stream>>>(
                d_stream_modal_old_F.data(), d_stream_modal_old_f.data(),
                d_stream_F.data(), d_stream_f_F.data(),
                primary_modal_after_loss
                    ? d_primary_loss_modal_after_input_mask.data()
                    : d_primary_loss_modal_input_mask.data(),
                active_energy_groups, lanes);
            CUDA_CHECK(cudaGetLastError());
        }
        auto add_primary_modal_state = [&]() {
            if (!primary_modal_loss) return;
            const size_t modal_total = static_cast<size_t>(active_energy_groups) * lanes;
            const int modal_blocks = static_cast<int>((modal_total + block_size - 1) /
                                                      block_size);
            primaryEnergyLossModalAddKernel<<<modal_blocks, block_size, 0, stream>>>(
                d_stream_modal_old_F.data(),
                d_stream_modal_old_f.data(),
                d_stream_F.data(),
                d_stream_f_F.data(),
                primary_modal_after_loss
                    ? d_primary_loss_modal_after_ptr.data()
                    : d_primary_loss_modal_ptr.data(),
                primary_modal_after_loss
                    ? d_primary_loss_modal_after_in_idx.data()
                    : d_primary_loss_modal_in_idx.data(),
                primary_modal_after_loss
                    ? d_primary_loss_modal_after_coeffs.data()
                    : d_primary_loss_modal_coeffs.data(),
                primary_modal_after_loss
                    ? d_primary_loss_modal_after_survival.data()
                    : d_primary_loss_modal_survival.data(),
                energy_sigma_c,
                active_energy_groups,
                lanes,
                modal_transition_dt);
            CUDA_CHECK(cudaGetLastError());
        };
        if (timing) {
            CUDA_CHECK(cudaEventRecord(recurrence_end, stream));
        }

        timing_start = Clock::now();
        if (idd_accum || total_primary_idd_accum) {
            size_t num_blocks = (chunk_size + block_size * 2 - 1) / (block_size * 2);
            if (num_blocks > d_reduction_sums.getSize()) {
                throw std::runtime_error("Streaming energy IDD reduction buffer is too small");
            }
            auto reduce_idd = [&](bool include_loss_terms, bool include_source_energy,
                                  double& chunk_idd) {
                if (strict_straggling) {
                    strictEnergyDepositionLaneKernel<<<static_cast<int>(num_blocks),
                                                       block_size,
                                                       block_size * sizeof(double),
                                                       stream>>>(
                        d_stream_F.data(), d_stream_f_F.data(),
                        is_secondary ? d_stream_primary_F.data() : nullptr,
                        (is_secondary && phys.secondary_eq24_formula)
                            ? d_stream_F1.data() : nullptr,
                        (is_secondary && phys.secondary_eq24_formula)
                            ? d_stream_f_F1.data() : nullptr,
                        (is_secondary && phys.secondary_eq24_formula)
                            ? d_primary_sigma_c.data() : nullptr,
                        energy_S_s, energy_sigma_c, energy_T_c, d_en.data(),
                        d_reduction_sums.data(), active_energy_groups, lanes,
                        static_cast<int>(lane0), static_cast<int>(nyz),
                        static_cast<int>(n_angle), grid.Ny, grid.Nz,
                        grid.dg, phys.density,
                        grid.du * grid.dv * grid.dy * grid.dz,
                        phys.trapezoidal_yz,
                        !is_secondary && (phys.subtract_secondary_source_energy
                                          || phys.catastrophic_loss_source_ledger),
                        is_secondary && include_source_energy &&
                            !phys.secondary_source_energy_exclude,
                        is_secondary && phys.secondary_eq13_formula,
                        is_secondary && phys.secondary_dose_slope_only,
                        phys.t_weighted_sipg_penalty,
                        !phys.strict_dose_omit_t,
                        include_loss_terms &&
                            !(is_secondary && phys.secondary_dose_exclude_loss),
                        phys.strict_t_noflux_boundary,
                        d_loss_dose_fraction.data(),
                        phys.catastrophic_loss_local_deposit_energy
                            ? d_loss_deposit_energy.data() : nullptr,
                        chunk_size);
                } else {
                    pairDepthDoseLaneKernel<<<static_cast<int>(num_blocks),
                                              block_size,
                                              block_size * sizeof(double),
                                              stream>>>(
                        d_stream_F.data(), d_stream_f_F.data(),
                        energy_S_s, energy_sigma_c, d_en.data(),
                        d_reduction_sums.data(), active_energy_groups, lanes,
                        static_cast<int>(lane0), static_cast<int>(nyz),
                        static_cast<int>(n_angle), grid.Ny, grid.Nz,
                        grid.dg, phys.density,
                        grid.du * grid.dv * grid.dy * grid.dz,
                        phys.trapezoidal_yz, include_loss_terms,
                        d_loss_dose_fraction.data(),
                        phys.catastrophic_loss_local_deposit_energy
                            ? d_loss_deposit_energy.data() : nullptr,
                        chunk_size);
                }
                CUDA_CHECK(cudaGetLastError());
                const double* reduced = reduceDevicePartials(num_blocks, stream);
                CUDA_CHECK(cudaMemcpyAsync(&chunk_idd, reduced, sizeof(double),
                                           cudaMemcpyDeviceToHost, stream));
            };
            auto reduce_modal_deposit = [&](bool include_loss_terms, double& chunk_idd) {
                if (!primary_modal_loss) return;
                primaryEnergyLossModalDepositLaneKernel<<<static_cast<int>(num_blocks),
                                                          block_size,
                                                          block_size * sizeof(double),
                                                          stream>>>(
                    d_stream_modal_old_F.data(),
                    d_stream_modal_old_f.data(),
                    primary_modal_after_loss
                        ? d_primary_loss_modal_after_input_mask.data()
                        : d_primary_loss_modal_input_mask.data(),
                    primary_modal_after_loss
                        ? d_primary_loss_modal_after_survival.data()
                        : d_primary_loss_modal_survival.data(),
                    primary_modal_after_loss
                        ? d_primary_loss_modal_after_out_energy_coeffs.data()
                        : d_primary_loss_modal_out_energy_coeffs.data(),
                    energy_sigma_c,
                    d_loss_dose_fraction.data(),
                    d_reduction_sums.data(),
                    active_energy_groups,
                    lanes,
                    static_cast<int>(lane0),
                    static_cast<int>(nyz),
                    static_cast<int>(n_angle),
                    grid.Ny,
                    grid.Nz,
                    grid.energy_min,
                    grid.dg,
                    phys.density,
                    grid.du * grid.dv * grid.dy * grid.dz,
                    phys.trapezoidal_yz,
                    include_loss_terms,
                    modal_transition_dt,
                    chunk_size);
                CUDA_CHECK(cudaGetLastError());
                const double* reduced = reduceDevicePartials(num_blocks, stream);
                double modal_idd = 0.0;
                CUDA_CHECK(cudaMemcpyAsync(&modal_idd, reduced, sizeof(double),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                chunk_idd += modal_idd;
            };
            const bool primary_output_excludes_loss =
                !is_secondary && phys.primary_dose_exclude_loss;
            const bool output_include_loss =
                phys.dose_catastrophic_loss && !primary_output_excludes_loss;
            double chunk_idd = 0.0;
            double chunk_total_primary_idd = 0.0;
            double secondary_no_loss_idd = 0.0;
            double secondary_no_loss_for_delta = 0.0;
            double secondary_with_loss_idd = 0.0;
            bool combine_secondary_loss = false;
            if (idd_accum) {
                if (is_secondary) {
                    reduce_idd(false, true, secondary_no_loss_idd);
                    if ((output_include_loss || phys.secondary_eq24_formula) &&
                        !phys.secondary_dose_exclude_loss) {
                        // Keep the source-bearing no-loss functional as the
                        // final Eq.(24) term, and form the loss correction from
                        // two source-free evaluations.  Reusing
                        // secondary_no_loss_idd here would subtract the
                        // source-energy term and make Eq. (7) and Eq. (9)
                        // numerically identical.
                        reduce_idd(false, false, secondary_no_loss_for_delta);
                        reduce_idd(true, false, secondary_with_loss_idd);
                        combine_secondary_loss = true;
                    }
                } else {
                    reduce_idd(output_include_loss, false, chunk_idd);
                    reduce_modal_deposit(output_include_loss, chunk_idd);
                }
            }
            if (total_primary_idd_accum) {
                if (phys.total_primary_dose_exclude_loss) {
                    reduce_idd(false, false, chunk_total_primary_idd);
                    reduce_modal_deposit(false,
                                         chunk_total_primary_idd);
                } else if (idd_accum && !phys.primary_dose_exclude_loss) {
                    chunk_total_primary_idd = chunk_idd;
                } else {
                    reduce_idd(phys.dose_catastrophic_loss, false, chunk_total_primary_idd);
                    reduce_modal_deposit(phys.dose_catastrophic_loss,
                                         chunk_total_primary_idd);
                }
            }
            add_primary_modal_state();
            CUDA_CHECK(cudaMemcpyAsync(host_F[slot],
                                       d_stream_F.data(),
                                       chunk_size * sizeof(double),
                                       cudaMemcpyDeviceToHost,
                                       stream));
            CUDA_CHECK(cudaMemcpyAsync(host_f[slot],
                                       d_stream_f_F.data(),
                                       chunk_size * sizeof(double),
                                       cudaMemcpyDeviceToHost,
                                       stream));
            if (can_write_cached_source) {
                CUDA_CHECK(cudaMemcpyAsync(h_stream_primary_lane.data(),
                                           d_stream_primary_F.data(),
                                           chunk_size * sizeof(double),
                                           cudaMemcpyDeviceToHost,
                                           stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (idd_accum) {
                if (is_secondary) {
                    chunk_idd = secondary_no_loss_idd;
                    if (combine_secondary_loss) {
                        chunk_idd += phys.secondary_loss_dose_scale *
                                     (secondary_with_loss_idd -
                                      secondary_no_loss_for_delta);
                    }
                    chunk_idd *= phys.secondary_dose_scale;
                }
                *idd_accum += chunk_idd;
            }
            if (total_primary_idd_accum) {
                *total_primary_idd_accum += chunk_total_primary_idd;
            }
        } else {
            add_primary_modal_state();
            CUDA_CHECK(cudaMemcpyAsync(host_F[slot],
                                       d_stream_F.data(),
                                       chunk_size * sizeof(double),
                                       cudaMemcpyDeviceToHost,
                                       stream));
            CUDA_CHECK(cudaMemcpyAsync(host_f[slot],
                                       d_stream_f_F.data(),
                                       chunk_size * sizeof(double),
                                       cudaMemcpyDeviceToHost,
                                       stream));
            if (can_write_cached_source) {
                CUDA_CHECK(cudaMemcpyAsync(h_stream_primary_lane.data(),
                                           d_stream_primary_F.data(),
                                           chunk_size * sizeof(double),
                                           cudaMemcpyDeviceToHost,
                                           stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        if (timing) {
            auto add_elapsed = [](double& target, cudaEvent_t begin, cudaEvent_t end) {
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
                target += 1e-3 * ms;
            };
            add_elapsed(timing->copy_in_seconds, copy_begin, copy_end);
            if (can_read_cached_source ||
                (is_secondary && primary_F_path && primary_f_F_path && !can_reuse_source)) {
                add_elapsed(timing->secondary_source_io_seconds,
                            source_io_begin, source_io_end);
            }
            if (is_secondary && primary_F_path && primary_f_F_path &&
                !can_reuse_source && !can_read_cached_source) {
                add_elapsed(timing->secondary_source_seconds, source_begin, source_end);
            }
            add_elapsed(timing->recurrence_seconds, recurrence_begin, recurrence_end);
        }
        double source_write_seconds = 0.0;
        if (can_write_cached_source) {
            auto source_io_start = Clock::now();
            write_lane_chunk(source_cache_fd, *secondary_source_cache_path,
                             h_stream_primary_lane.data());
            if (timing) {
                source_write_seconds = secondsSince(source_io_start);
                timing->secondary_source_io_seconds += source_write_seconds;
            }
        }
        if (pipeline_writes) {
            if (timing) {
                timing->copy_out_seconds += secondsSince(timing_start) - source_write_seconds;
            }
            const size_t write_lane0 = lane0;
            const int write_lanes = lanes;
            const size_t write_count = chunk_size;
            const bool write_full = full_lane_chunk;
            double* write_F = host_F[slot];
            double* write_f = host_f[slot];
            pending_write[slot] = std::async(std::launch::async,
                [=] {
                    auto start = Clock::now();
                    auto write_one = [&](int fd, const std::string& path,
                                         const double* src) {
                        if (write_full) {
                            writeStoreFd(fd, path, 0, src, write_count);
                        } else {
                            for (int ek = 0; ek < active_energy_groups; ++ek) {
                                size_t in = static_cast<size_t>(ek) * write_lanes;
                                size_t dst = static_cast<size_t>(ek) * n_per_E + write_lane0;
                                writeStoreFd(fd, path, dst, src + in, write_lanes);
                            }
                        }
                    };
                    auto f_write = std::async(std::launch::async, [&] {
                        write_one(f_F_fd, f_F_path, write_f);
                    });
                    write_one(F_fd, F_path, write_F);
                    f_write.get();
                    return secondsSince(start);
                });
            write_pending[slot] = true;
        } else {
            auto f_write = std::async(std::launch::async, [&] {
                write_lane_chunk(f_F_fd, f_F_path, host_f[slot]);
            });
            write_lane_chunk(F_fd, F_path, host_F[slot]);
            f_write.get();
            if (timing) {
                timing->copy_out_seconds += secondsSince(timing_start) - source_write_seconds;
            }
        }
    }
    for (int slot = 0; slot < 2; ++slot) {
        if (write_pending[slot]) {
            double write_seconds = pending_write[slot].get();
            if (timing) timing->copy_out_seconds += write_seconds;
        }
    }
    stream_max_active_energy[F_path] = output_max_active_energy;
    if (timing) {
        CUDA_CHECK(cudaEventDestroy(copy_begin));
        CUDA_CHECK(cudaEventDestroy(copy_end));
        CUDA_CHECK(cudaEventDestroy(source_io_begin));
        CUDA_CHECK(cudaEventDestroy(source_io_end));
        CUDA_CHECK(cudaEventDestroy(source_begin));
        CUDA_CHECK(cudaEventDestroy(source_end));
        CUDA_CHECK(cudaEventDestroy(recurrence_begin));
        CUDA_CHECK(cudaEventDestroy(recurrence_end));
    }
}

void BFPnSolver::streamingTransportStep(const std::string& F_path, double dt, bool preserve_sign) {
    const size_t nyz = static_cast<size_t>(grid.Ny + 1) * (grid.Nz + 1);
    const size_t n_angle = static_cast<size_t>(grid.Nmu) * grid.Nom;
    const size_t per_energy = nyz * n_angle;
    const int energy_chunk = std::max(1, phys.streaming_energy_chunk);
    const size_t max_chunk_size = static_cast<size_t>(std::min(energy_chunk, grid.Ng)) * per_energy;
    h_stream_chunk.resize(max_chunk_size);
    cudaStream_t stream = stream_primary[0];

    for (int e0 = 0; e0 < grid.Ng; e0 += energy_chunk) {
        int ecount = std::min(energy_chunk, grid.Ng - e0);
        size_t chunk_size = static_cast<size_t>(ecount) * per_energy;
        size_t offset = static_cast<size_t>(e0) * per_energy;

        readStore(F_path, offset, h_stream_chunk.data(), chunk_size);
        CUDA_CHECK(cudaMemcpyAsync(d_stream_F.data(),
                                   h_stream_chunk.data(),
                                   chunk_size * sizeof(double),
                                   cudaMemcpyHostToDevice,
                                   stream));
        transport_solver->solve(d_stream_F.data(),
                                d_Omend.data(),
                                ecount,
                                static_cast<int>(n_angle),
                                dt,
                                stream,
                                preserve_sign);
        CUDA_CHECK(cudaMemcpyAsync(h_stream_chunk.data(),
                                   d_stream_F.data(),
                                   chunk_size * sizeof(double),
                                   cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        writeStore(F_path, offset, h_stream_chunk.data(), chunk_size);
    }
}

void BFPnSolver::streamingTransportPairStep(const std::string& F_path,
                                            const std::string& f_F_path,
                                            double dt) {
    const size_t nyz = static_cast<size_t>(grid.Ny + 1) * (grid.Nz + 1);
    const size_t n_angle = static_cast<size_t>(grid.Nmu) * grid.Nom;
    const size_t per_energy = nyz * n_angle;
    const int energy_chunk = std::max(1, phys.streaming_energy_chunk);
    const size_t max_chunk_size = static_cast<size_t>(std::min(energy_chunk, grid.Ng)) * per_energy;
    h_stream_chunk.resize(max_chunk_size);
    h_stream_f_lane.resize(max_chunk_size);
    cudaStream_t stream = stream_primary[0];

    for (int e0 = 0; e0 < grid.Ng; e0 += energy_chunk) {
        int ecount = std::min(energy_chunk, grid.Ng - e0);
        size_t chunk_size = static_cast<size_t>(ecount) * per_energy;
        size_t offset = static_cast<size_t>(e0) * per_energy;

        readStore(F_path, offset, h_stream_chunk.data(), chunk_size);
        readStore(f_F_path, offset, h_stream_f_lane.data(), chunk_size);
        CUDA_CHECK(cudaMemcpyAsync(d_stream_F.data(),
                                   h_stream_chunk.data(),
                                   chunk_size * sizeof(double),
                                   cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(d_stream_f_F.data(),
                                   h_stream_f_lane.data(),
                                   chunk_size * sizeof(double),
                                   cudaMemcpyHostToDevice,
                                   stream));
        transport_solver->solve(d_stream_F.data(),
                                d_Omend.data(),
                                ecount,
                                static_cast<int>(n_angle),
                                dt,
                                stream,
                                phys.no_spatial_clipping);
        transport_solver->solve(d_stream_f_F.data(),
                                d_Omend.data(),
                                ecount,
                                static_cast<int>(n_angle),
                                dt,
                                stream,
                                true);
        CUDA_CHECK(cudaMemcpyAsync(h_stream_chunk.data(),
                                   d_stream_F.data(),
                                   chunk_size * sizeof(double),
                                   cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(h_stream_f_lane.data(),
                                   d_stream_f_F.data(),
                                   chunk_size * sizeof(double),
                                   cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        writeStore(F_path, offset, h_stream_chunk.data(), chunk_size);
        writeStore(f_F_path, offset, h_stream_f_lane.data(), chunk_size);
    }
}

void BFPnSolver::streamingAngleStep(const std::string& F_path, double dt) {
    const size_t nyz = static_cast<size_t>(grid.Ny + 1) * (grid.Nz + 1);
    const size_t n_angle = static_cast<size_t>(grid.Nmu) * grid.Nom;
    const size_t per_energy = nyz * n_angle;
    const int energy_chunk = std::max(1, phys.streaming_energy_chunk);
    const size_t max_chunk_size = static_cast<size_t>(std::min(energy_chunk, grid.Ng)) * per_energy;
    h_stream_chunk.resize(max_chunk_size);
    cudaStream_t stream = stream_primary[0];

    for (int e0 = 0; e0 < grid.Ng; e0 += energy_chunk) {
        int ecount = std::min(energy_chunk, grid.Ng - e0);
        size_t chunk_size = static_cast<size_t>(ecount) * per_energy;
        size_t offset = static_cast<size_t>(e0) * per_energy;

        readStore(F_path, offset, h_stream_chunk.data(), chunk_size);
        CUDA_CHECK(cudaMemcpyAsync(d_stream_F.data(),
                                   h_stream_chunk.data(),
                                   chunk_size * sizeof(double),
                                   cudaMemcpyHostToDevice,
                                   stream));
        angle_solver->solve(d_stream_F.data(),
                            d_sig_trg.data() + e0,
                            static_cast<int>(nyz),
                            ecount,
                            dt,
                            phys.density,
                            stream);
        CUDA_CHECK(cudaMemcpyAsync(h_stream_chunk.data(),
                                   d_stream_F.data(),
                                   chunk_size * sizeof(double),
                                   cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        writeStore(F_path, offset, h_stream_chunk.data(), chunk_size);
    }
}

void BFPnSolver::streamingAnglePairStep(const std::string& F_path,
                                        const std::string& f_F_path,
                                        double dt) {
    const size_t nyz = static_cast<size_t>(grid.Ny + 1) * (grid.Nz + 1);
    const size_t n_angle = static_cast<size_t>(grid.Nmu) * grid.Nom;
    const size_t per_energy = nyz * n_angle;
    const int energy_chunk = std::max(1, phys.streaming_energy_chunk);
    const size_t max_chunk_size = static_cast<size_t>(std::min(energy_chunk, grid.Ng)) * per_energy;
    h_stream_chunk.resize(max_chunk_size);
    h_stream_f_lane.resize(max_chunk_size);
    cudaStream_t stream = stream_primary[0];

    for (int e0 = 0; e0 < grid.Ng; e0 += energy_chunk) {
        int ecount = std::min(energy_chunk, grid.Ng - e0);
        size_t chunk_size = static_cast<size_t>(ecount) * per_energy;
        size_t offset = static_cast<size_t>(e0) * per_energy;

        readStore(F_path, offset, h_stream_chunk.data(), chunk_size);
        readStore(f_F_path, offset, h_stream_f_lane.data(), chunk_size);
        CUDA_CHECK(cudaMemcpyAsync(d_stream_F.data(),
                                   h_stream_chunk.data(),
                                   chunk_size * sizeof(double),
                                   cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(d_stream_f_F.data(),
                                   h_stream_f_lane.data(),
                                   chunk_size * sizeof(double),
                                   cudaMemcpyHostToDevice,
                                   stream));
        angle_solver->solve(d_stream_F.data(),
                            d_sig_trg.data() + e0,
                            static_cast<int>(nyz),
                            ecount,
                            dt,
                            phys.density,
                            stream);
        angle_solver->solve(d_stream_f_F.data(),
                            d_sig_trg.data() + e0,
                            static_cast<int>(nyz),
                            ecount,
                            dt,
                            phys.density,
                            stream);
        CUDA_CHECK(cudaMemcpyAsync(h_stream_chunk.data(),
                                   d_stream_F.data(),
                                   chunk_size * sizeof(double),
                                   cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(h_stream_f_lane.data(),
                                   d_stream_f_F.data(),
                                   chunk_size * sizeof(double),
                                   cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        writeStore(F_path, offset, h_stream_chunk.data(), chunk_size);
        writeStore(f_F_path, offset, h_stream_f_lane.data(), chunk_size);
    }
}

void BFPnSolver::streamingTransportAngleTransportPairStep(const std::string& F_path,
                                                          const std::string& f_F_path,
                                                          double transport_dt,
                                                          double angle_dt,
                                                          StepProfile* profile,
                                                          bool fuse_energy,
                                                          double energy_dt,
                                                          double* idd_accum,
                                                          double* total_primary_idd_accum) {
    const size_t nyz = static_cast<size_t>(grid.Ny + 1) * (grid.Nz + 1);
    const size_t n_angle = static_cast<size_t>(grid.Nmu) * grid.Nom;
    const size_t per_energy = nyz * n_angle;
    const int energy_chunk = std::max(1, phys.streaming_energy_chunk);
    const size_t max_chunk_size = static_cast<size_t>(std::min(energy_chunk, grid.Ng)) * per_energy;
    h_stream_chunk.resize(max_chunk_size);
    h_stream_f_lane.resize(max_chunk_size);
    h_stream_lane.resize(max_chunk_size);
    h_stream_f_chunk.resize(max_chunk_size);
    cudaStream_t stream = stream_primary[0];
    const int F_fd = getStoreFd(F_path);
    const int f_F_fd = getStoreFd(f_F_path);
    cudaEvent_t transport_begin = nullptr;
    cudaEvent_t transport_first_done = nullptr;
    cudaEvent_t angle_done = nullptr;
    cudaEvent_t transport_done = nullptr;
    cudaEvent_t energy_done = nullptr;
    if (profile) {
        CUDA_CHECK(cudaEventCreate(&transport_begin));
        CUDA_CHECK(cudaEventCreate(&transport_first_done));
        CUDA_CHECK(cudaEventCreate(&angle_done));
        CUDA_CHECK(cudaEventCreate(&transport_done));
        CUDA_CHECK(cudaEventCreate(&energy_done));
    }
    double* host_F[2] = {h_stream_chunk.data(), h_stream_lane.data()};
    double* host_f[2] = {h_stream_f_lane.data(), h_stream_f_chunk.data()};
    std::future<void> pending_write[2];
    bool write_pending[2] = {false, false};
    int max_active_energy = grid.Ng - 1;
    auto active_it = stream_max_active_energy.find(F_path);
    if (active_it != stream_max_active_energy.end()) {
        max_active_energy = active_it->second;
    }
    if (fuse_energy) {
        if (phys.eq15_straggling) {
            throw std::runtime_error("Fused transport/energy path does not support straggling");
        }
        CUDA_CHECK(cudaMemsetAsync(d_stream_carry_old_F.data(), 0,
                                   per_energy * sizeof(double), stream));
        CUDA_CHECK(cudaMemsetAsync(d_stream_carry_old_f.data(), 0,
                                   per_energy * sizeof(double), stream));
        CUDA_CHECK(cudaMemsetAsync(d_stream_carry_new_F.data(), 0,
                                   per_energy * sizeof(double), stream));
        CUDA_CHECK(cudaMemsetAsync(d_stream_carry_new_f.data(), 0,
                                   per_energy * sizeof(double), stream));
    }

    int chunk_index = 0;
    const int first_e0 = fuse_energy
                       ? (std::max(0, max_active_energy) / energy_chunk) * energy_chunk
                       : 0;
    for (int e0 = first_e0;
         fuse_energy ? (e0 >= 0) : (e0 < grid.Ng);
         e0 += fuse_energy ? -energy_chunk : energy_chunk, ++chunk_index) {
        int ecount = fuse_energy
                   ? std::min(energy_chunk, max_active_energy - e0 + 1)
                   : std::min(energy_chunk, grid.Ng - e0);
        size_t chunk_size = static_cast<size_t>(ecount) * per_energy;
        size_t offset = static_cast<size_t>(e0) * per_energy;
        int slot = chunk_index & 1;
        if (profile) ++profile->streaming_chunks_total;
        if (!phys.no_zero_chunk_skip && e0 > max_active_energy) {
            if (profile) ++profile->streaming_chunks_skipped;
            continue;
        }
        if (write_pending[slot]) {
            pending_write[slot].get();
            write_pending[slot] = false;
        }

        auto f_read = std::async(std::launch::async, [&] {
            readStoreFd(f_F_fd, f_F_path, offset, host_f[slot], chunk_size);
        });
        readStoreFd(F_fd, F_path, offset, host_F[slot], chunk_size);
        f_read.get();
        CUDA_CHECK(cudaMemcpyAsync(d_stream_F.data(),
                                   host_F[slot],
                                   chunk_size * sizeof(double),
                                   cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(d_stream_f_F.data(),
                                   host_f[slot],
                                   chunk_size * sizeof(double),
                                   cudaMemcpyHostToDevice,
                                   stream));
        if (profile) CUDA_CHECK(cudaEventRecord(transport_begin, stream));
        transport_solver->solve(d_stream_F.data(),
                                d_Omend.data(),
                                ecount,
                                static_cast<int>(n_angle),
                                transport_dt,
                                stream,
                                phys.no_spatial_clipping);
        transport_solver->solve(d_stream_f_F.data(),
                                d_Omend.data(),
                                ecount,
                                static_cast<int>(n_angle),
                                transport_dt,
                                stream,
                                true);
        if (profile) CUDA_CHECK(cudaEventRecord(transport_first_done, stream));

        angle_solver->solve(d_stream_F.data(),
                            d_sig_trg.data() + e0,
                            static_cast<int>(nyz),
                            ecount,
                            angle_dt,
                            phys.density,
                            stream);
        angle_solver->solve(d_stream_f_F.data(),
                            d_sig_trg.data() + e0,
                            static_cast<int>(nyz),
                            ecount,
                            angle_dt,
                            phys.density,
                            stream);
        if (profile) CUDA_CHECK(cudaEventRecord(angle_done, stream));

        transport_solver->solve(d_stream_F.data(),
                                d_Omend.data(),
                                ecount,
                                static_cast<int>(n_angle),
                                transport_dt,
                                stream,
                                phys.no_spatial_clipping);
        transport_solver->solve(d_stream_f_F.data(),
                                d_Omend.data(),
                                ecount,
                                static_cast<int>(n_angle),
                                transport_dt,
                                stream,
                                true);
        if (profile) CUDA_CHECK(cudaEventRecord(transport_done, stream));

        const double* output_F = d_stream_F.data();
        const double* output_f = d_stream_f_F.data();
        if (fuse_energy) {
            const int energy_grid = static_cast<int>((per_energy + 255) / 256);
            streamingEnergyDgCnChunkKernel<<<energy_grid, 256, 0, stream>>>(
                d_stream_F.data(), d_stream_f_F.data(),
                d_stream_old_F.data(), d_stream_old_f_F.data(),
                d_primary_S_s.data(), d_primary_sigma_c.data(),
                e0, ecount, static_cast<int>(per_energy),
                energy_dt, grid.dg, phys.energy_density, phys.legacy_energy,
                d_stream_carry_old_F.data(), d_stream_carry_old_f.data(),
                d_stream_carry_new_F.data(), d_stream_carry_new_f.data()
            );
            CUDA_CHECK(cudaGetLastError());
            if (profile) CUDA_CHECK(cudaEventRecord(energy_done, stream));
            output_F = d_stream_old_F.data();
            output_f = d_stream_old_f_F.data();
        }

        double chunk_idd = 0.0;
        double chunk_total_primary_idd = 0.0;
        if (fuse_energy && (idd_accum || total_primary_idd_accum)) {
            constexpr int reduction_block_size = 256;
            const size_t num_blocks = (chunk_size + reduction_block_size * 2 - 1) /
                                      (reduction_block_size * 2);
            auto reduce_idd = [&](bool include_loss_terms, double& target) {
                pairDepthDoseLaneKernel<<<static_cast<int>(num_blocks),
                                          reduction_block_size,
                                          reduction_block_size * sizeof(double), stream>>>(
                    output_F, output_f, d_primary_S_s.data() + e0,
                    d_primary_sigma_c.data() + e0, d_en.data() + e0,
                    d_reduction_sums.data(), ecount, static_cast<int>(per_energy),
                    0, static_cast<int>(nyz), static_cast<int>(n_angle),
                    grid.Ny, grid.Nz,
                    grid.dg, phys.density,
                    grid.du * grid.dv * grid.dy * grid.dz,
                    phys.trapezoidal_yz, include_loss_terms,
                    d_loss_dose_fraction.data() + e0,
                    phys.catastrophic_loss_local_deposit_energy
                        ? d_loss_deposit_energy.data() + e0 : nullptr,
                    chunk_size
                );
                CUDA_CHECK(cudaGetLastError());
                const double* reduced = reduceDevicePartials(num_blocks, stream);
                CUDA_CHECK(cudaMemcpyAsync(&target, reduced, sizeof(double),
                                           cudaMemcpyDeviceToHost, stream));
            };
            const bool output_include_loss =
                phys.dose_catastrophic_loss && !phys.primary_dose_exclude_loss;
            if (idd_accum) {
                reduce_idd(output_include_loss, chunk_idd);
            }
            if (total_primary_idd_accum) {
                if (phys.total_primary_dose_exclude_loss) {
                    reduce_idd(false, chunk_total_primary_idd);
                } else if (idd_accum && !phys.primary_dose_exclude_loss) {
                    chunk_total_primary_idd = chunk_idd;
                } else {
                    reduce_idd(phys.dose_catastrophic_loss, chunk_total_primary_idd);
                }
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(host_F[slot],
                                   output_F,
                                   chunk_size * sizeof(double),
                                   cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(host_f[slot],
                                   output_f,
                                   chunk_size * sizeof(double),
                                   cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (fuse_energy && idd_accum) {
            *idd_accum += chunk_idd;
        }
        if (fuse_energy && total_primary_idd_accum) {
            *total_primary_idd_accum += chunk_total_primary_idd;
        }
        if (profile) {
            float first_ms = 0.0f;
            float angle_ms = 0.0f;
            float second_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&first_ms, transport_begin,
                                            transport_first_done));
            CUDA_CHECK(cudaEventElapsedTime(&angle_ms, transport_first_done, angle_done));
            CUDA_CHECK(cudaEventElapsedTime(&second_ms, angle_done, transport_done));
            profile->transport_seconds += 1e-3 * (first_ms + second_ms);
            profile->angle_seconds += 1e-3 * angle_ms;
            if (fuse_energy) {
                float energy_ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&energy_ms, transport_done, energy_done));
                profile->energy_seconds += 1e-3 * energy_ms;
                profile->primary_energy_solve_seconds += 1e-3 * energy_ms;
                profile->energy_timing.recurrence_seconds += 1e-3 * energy_ms;
            }
        }
        const size_t write_offset = offset;
        const size_t write_count = chunk_size;
        double* write_F = host_F[slot];
        double* write_f = host_f[slot];
        pending_write[slot] = std::async(std::launch::async,
            [F_fd, f_F_fd, F_path, f_F_path, write_offset, write_count,
             write_F, write_f] {
                auto f_write = std::async(std::launch::async, [&] {
                    writeStoreFd(f_F_fd, f_F_path, write_offset, write_f, write_count);
                });
                writeStoreFd(F_fd, F_path, write_offset, write_F, write_count);
                f_write.get();
            });
        write_pending[slot] = true;
    }
    for (int slot = 0; slot < 2; ++slot) {
        if (write_pending[slot]) pending_write[slot].get();
    }
    if (profile) {
        CUDA_CHECK(cudaEventDestroy(transport_begin));
        CUDA_CHECK(cudaEventDestroy(transport_first_done));
        CUDA_CHECK(cudaEventDestroy(angle_done));
        CUDA_CHECK(cudaEventDestroy(transport_done));
        CUDA_CHECK(cudaEventDestroy(energy_done));
    }
}

void BFPnSolver::solveStreamingFull(double tFinal) {
    if (phys.save_eq10a_term_history && (phys.legacy_energy || !phys.eq15_straggling ||
                                         phys.no_angle)) {
        throw std::runtime_error(
            "--save-eq10a-term-history requires active Eq.15 energy and angular operators");
    }
    std::vector<std::pair<double, double>> idd_history;
    std::vector<std::pair<double, double>> total_idd_history;
    std::vector<std::pair<double, double>> substep_idd_history;
    std::vector<std::pair<double, double>> substep_total_idd_history;
    std::vector<std::pair<double, double>> proxy_history;
    std::vector<std::pair<double, double>> local_stopping_idd_history;
    std::vector<std::pair<double, std::vector<double>>> energy_flux_history;
    std::vector<std::pair<double, std::vector<double>>> energy_component_history;
    // Flux-derived IDD is opt-in; the default remains the Eq. (24) operator.
    double previous_primary_flux = 0.0;
    double previous_secondary_flux = 0.0;
    double previous_primary_boundary_flux = 0.0;
    double previous_secondary_boundary_flux = 0.0;
    double previous_flux_depth = 0.0;
    bool have_previous_flux = false;
    std::vector<std::pair<double, std::vector<double>>> energy_summary_history;
    std::vector<char> spot_saved(phys.spot_depths.size(), 0);
    const int depth_substeps = std::max(1, phys.depth_substeps);
    const double substep_dt = grid.dt / depth_substeps;
    const double half_substep_dt = 0.5 * substep_dt;
    int max_steps = static_cast<int>(std::ceil(tFinal / grid.dt - 1e-12));
    int idd_stride = std::max(1, phys.idd_stride);
    const size_t n_angle = static_cast<size_t>(grid.Nmu) * grid.Nom;
    const size_t effective_lane_chunk = alignedLaneChunk(
        static_cast<size_t>(std::max(1, phys.streaming_lane_chunk)),
        n_angle);
    const bool strict_operator_idd = phys.eq15_straggling && !phys.legacy_energy;
    // Recompute the deterministic tiled source for the second half-step and
    // avoid a complete source-cache backing-store pass.
    StepProfile profile;
    std::ofstream psi_history;
    auto append_psi_history = [&](double x) {
        if (!phys.save_psi_depth_history) return;
        std::vector<double> primary = computePsiHistoryIntegralStreaming(
            stream_F_path, stream_f_F_path);
        std::vector<double> secondary(static_cast<size_t>(2) * grid.Ng, 0.0);
        if (!phys.primary_only && !phys.energy_only) {
            secondary = computePsiHistoryIntegralStreaming(stream_F1_path, stream_f_F1_path);
        }
        psi_history.write(reinterpret_cast<const char*>(&x), sizeof(x));
        psi_history.write(reinterpret_cast<const char*>(primary.data()),
                          static_cast<std::streamsize>(primary.size() * sizeof(double)));
        psi_history.write(reinterpret_cast<const char*>(secondary.data()),
                          static_cast<std::streamsize>(secondary.size() * sizeof(double)));
        if (!psi_history) throw std::runtime_error("Cannot write psi_depth_history.bin");
    };
    if (phys.save_psi_depth_history) {
        psi_history.open("psi_depth_history.bin", std::ios::binary | std::ios::trunc);
        if (!psi_history) throw std::runtime_error("Cannot open psi_depth_history.bin");
        const char magic[8] = {'B', 'F', 'P', 'P', 'S', 'I', '1', '\0'};
        const std::uint32_t version = 1;
        const std::uint32_t groups = static_cast<std::uint32_t>(grid.Ng);
        psi_history.write(magic, sizeof(magic));
        psi_history.write(reinterpret_cast<const char*>(&version), sizeof(version));
        psi_history.write(reinterpret_cast<const char*>(&groups), sizeof(groups));
    }
    std::ofstream eq10a_term_history;
    auto append_eq10a_term_history = [&](double x) {
        if (!phys.save_eq10a_term_history) return;
        const std::vector<double> terms = computeEq10aTermIntegralStreaming(
            stream_F_path, stream_f_F_path);
        eq10a_term_history.write(reinterpret_cast<const char*>(&x), sizeof(x));
        eq10a_term_history.write(reinterpret_cast<const char*>(terms.data()),
                                 static_cast<std::streamsize>(terms.size() * sizeof(double)));
        if (!eq10a_term_history) {
            throw std::runtime_error("Cannot write eq10a_term_history.bin");
        }
    };
    if (phys.save_eq10a_term_history) {
        eq10a_term_history.open("eq10a_term_history.bin", std::ios::binary | std::ios::trunc);
        if (!eq10a_term_history) {
            throw std::runtime_error("Cannot open eq10a_term_history.bin");
        }
        const char magic[8] = {'B', 'F', 'P', 'E', '1', '0', 'A', '\0'};
        const std::uint32_t version = 1;
        const std::uint32_t groups = static_cast<std::uint32_t>(grid.Ng);
        const std::uint32_t terms = 4;
        eq10a_term_history.write(magic, sizeof(magic));
        eq10a_term_history.write(reinterpret_cast<const char*>(&version), sizeof(version));
        eq10a_term_history.write(reinterpret_cast<const char*>(&groups), sizeof(groups));
        eq10a_term_history.write(reinterpret_cast<const char*>(&terms), sizeof(terms));
    }

    std::cout << "Starting BFPn solver..." << std::endl;
    std::cout << "Grid: " << grid.Nx << "x" << grid.Ny << "x" << grid.Nz
              << ", Energy: " << grid.Ng << ", Angle: " << grid.Nmu << "x" << grid.Nom << std::endl;
    std::cout << "Mode: streaming-full out-of-core"
              << ", lane chunk " << effective_lane_chunk
              << " (requested " << std::max(1, phys.streaming_lane_chunk) << ")"
              << ", energy chunk " << std::max(1, phys.streaming_energy_chunk)
              << ", IDD stride " << idd_stride
              << ", depth substeps " << depth_substeps
              << ", IDD definition "
              << (strict_operator_idd ? "Eq.24 discrete energy operator"
                                      : "local deposition")
              << (phys.flux_idd ? ", flux-derivative IDD enabled" : "")
              << (phys.conservative_idd ? ", lateral boundary correction enabled" : "")
              << (phys.ledger_idd ? ", tracked-energy ledger IDD enabled" : "")
              << ", secondary source time centering "
              << (!phys.primary_only && !phys.energy_only ? "on" : "not applicable")
              << std::endl;

    if (phys.flux_idd) {
        previous_primary_flux =
            computeEnergyFluxStreaming(stream_F_path, stream_f_F_path);
        if (!phys.primary_only && !phys.energy_only) {
            previous_secondary_flux =
                computeEnergyFluxStreaming(stream_F1_path, stream_f_F1_path);
        }
        have_previous_flux = true;
    }
    if (phys.conservative_idd) {
        previous_primary_boundary_flux =
            computeLateralEnergyFluxStreaming(stream_F_path, stream_f_F_path);
        if (!phys.primary_only && !phys.energy_only) {
            previous_secondary_boundary_flux =
                computeLateralEnergyFluxStreaming(stream_F1_path, stream_f_F1_path);
        }
        if (!have_previous_flux) {
            previous_primary_flux =
                computeEnergyFluxStreaming(stream_F_path, stream_f_F_path);
            if (!phys.primary_only && !phys.energy_only) {
                previous_secondary_flux =
                    computeEnergyFluxStreaming(stream_F1_path, stream_f_F1_path);
            }
            have_previous_flux = true;
        }
    }

    for (int step = 0; step < max_steps; ++step) {
        auto step_start = Clock::now();
        bool compute_idd = ((step + 1) % idd_stride == 0) || (step + 1 == max_steps);
        double idd = 0.0;
        double total_idd = 0.0;
        for (int substep = 0; substep < depth_substeps; ++substep) {
            const double substep_start_depth =
                (step + static_cast<double>(substep) / depth_substeps) * grid.dt;
            const double first_energy_depth = substep_start_depth;
            const double second_energy_depth = substep_start_depth + half_substep_dt;
            const bool final_substep = substep + 1 == depth_substeps;
            const bool save_micro_idd = phys.save_substep_idd ||
                                        (compute_idd && final_substep);
            double micro_primary_idd = 0.0;
            double micro_primary_total_idd = 0.0;
            double micro_secondary_idd = 0.0;
            double* substep_idd = save_micro_idd ? &micro_primary_idd : nullptr;
            double* substep_primary_total_idd =
                (save_micro_idd && phys.primary_dose_exclude_loss)
                    ? &micro_primary_total_idd
                    : nullptr;
            double* substep_secondary_idd =
                (save_micro_idd && !phys.energy_only && !phys.primary_only)
                    ? &micro_secondary_idd
                    : nullptr;
            EnergyTiming* energy_timing = phys.profile_steps ? &profile.energy_timing : nullptr;
            auto phase_start = Clock::now();
            streamingEnergyStep(stream_F_path, stream_f_F_path, nullptr, nullptr, false,
                                half_substep_dt, nullptr, false, nullptr, false, false,
                                energy_timing, nullptr, nullptr,
                                !phys.energy_only && !phys.primary_only
                                    ? &stream_primary_stage_F_path : nullptr,
                                !phys.energy_only && !phys.primary_only
                                    ? &stream_primary_stage_f_F_path : nullptr,
                                nullptr,
                                first_energy_depth,
                                false);
            double phase_seconds = secondsSince(phase_start);
            profile.energy_seconds += phase_seconds;
            profile.primary_energy_solve_seconds += phase_seconds;
            if (!phys.energy_only && !phys.primary_only) {
                // Advance the coupled secondary energy half-step from the
                // primary energy endpoints before its T/A/T substeps.
                phase_start = Clock::now();
                streamingEnergyStep(stream_F1_path, stream_f_F1_path,
                                    &stream_F_path, &stream_f_F_path, true,
                                    half_substep_dt, nullptr, false, nullptr, false, false,
                                    energy_timing,
                                    &stream_primary_stage_F_path,
                                    &stream_primary_stage_f_F_path);
                profile.energy_seconds += secondsSince(phase_start);
                if (!phys.no_transport && !phys.no_angle) {
                    streamingTransportAngleTransportPairStep(
                        stream_F1_path, stream_f_F1_path, half_substep_dt, substep_dt,
                        phys.profile_steps ? &profile : nullptr);
                } else {
                    if (!phys.no_transport) {
                        phase_start = Clock::now();
                        streamingTransportPairStep(stream_F1_path, stream_f_F1_path,
                                                   half_substep_dt);
                        profile.transport_seconds += secondsSince(phase_start);
                    }
                    if (!phys.no_angle) {
                        phase_start = Clock::now();
                        streamingAnglePairStep(stream_F1_path, stream_f_F1_path, substep_dt);
                        profile.angle_seconds += secondsSince(phase_start);
                    }
                    if (!phys.no_transport) {
                        phase_start = Clock::now();
                        streamingTransportPairStep(stream_F1_path, stream_f_F1_path,
                                                   half_substep_dt);
                        profile.transport_seconds += secondsSince(phase_start);
                    }
                }
            }
            if (phys.energy_only) {
                phase_start = Clock::now();
                streamingEnergyStep(stream_F_path, stream_f_F_path, nullptr, nullptr,
                                    false, half_substep_dt, substep_idd,
                                    false, nullptr, false, false, energy_timing,
                                    nullptr, nullptr, nullptr, nullptr,
                                    substep_primary_total_idd,
                                    second_energy_depth,
                                    true);
                phase_seconds = secondsSince(phase_start);
                profile.energy_seconds += phase_seconds;
                profile.primary_energy_solve_seconds += phase_seconds;
            } else {
                const bool fuse_primary_boundary = phys.primary_only && !phys.eq15_straggling &&
                                                   !phys.no_fused_stream_boundary;
                if (fuse_primary_boundary && !phys.no_transport && !phys.no_angle) {
                    streamingTransportAngleTransportPairStep(
                        stream_F_path, stream_f_F_path,
                        half_substep_dt, substep_dt,
                        phys.profile_steps ? &profile : nullptr,
                        true, half_substep_dt, substep_idd,
                        substep_primary_total_idd);
                } else if (!phys.no_transport && !phys.no_angle) {
                    streamingTransportAngleTransportPairStep(
                        stream_F_path, stream_f_F_path, half_substep_dt, substep_dt,
                        phys.profile_steps ? &profile : nullptr);
                    phase_start = Clock::now();
                    streamingEnergyStep(stream_F_path, stream_f_F_path, nullptr, nullptr,
                                        false, half_substep_dt, substep_idd,
                                        false, nullptr, false, false, energy_timing,
                                        nullptr, nullptr,
                                    !phys.primary_only ? &stream_primary_stage_F_path : nullptr,
                                    !phys.primary_only ? &stream_primary_stage_f_F_path : nullptr,
                                    substep_primary_total_idd,
                                    second_energy_depth,
                                    true);
                    phase_seconds = secondsSince(phase_start);
                    profile.energy_seconds += phase_seconds;
                    profile.primary_energy_solve_seconds += phase_seconds;
                } else {
                    if (!phys.no_transport) {
                        phase_start = Clock::now();
                        streamingTransportPairStep(stream_F_path, stream_f_F_path,
                                                   half_substep_dt);
                        profile.transport_seconds += secondsSince(phase_start);
                    }
                    if (!phys.no_angle) {
                        phase_start = Clock::now();
                        streamingAnglePairStep(stream_F_path, stream_f_F_path, substep_dt);
                        profile.angle_seconds += secondsSince(phase_start);
                    }
                    if (!phys.no_transport) {
                        phase_start = Clock::now();
                        streamingTransportPairStep(stream_F_path, stream_f_F_path,
                                                   half_substep_dt);
                        profile.transport_seconds += secondsSince(phase_start);
                    }
                    phase_start = Clock::now();
                    streamingEnergyStep(stream_F_path, stream_f_F_path, nullptr, nullptr,
                                        false, half_substep_dt, substep_idd,
                                        false, nullptr, false, false, energy_timing,
                                        nullptr, nullptr,
                                        !phys.primary_only ? &stream_primary_stage_F_path : nullptr,
                                        !phys.primary_only ? &stream_primary_stage_f_F_path : nullptr,
                                        substep_primary_total_idd,
                                        second_energy_depth,
                                        true);
                    phase_seconds = secondsSince(phase_start);
                    profile.energy_seconds += phase_seconds;
                    profile.primary_energy_solve_seconds += phase_seconds;
                }
            }

            if (!phys.energy_only && !phys.primary_only) {
                phase_start = Clock::now();
                streamingEnergyStep(stream_F1_path, stream_f_F1_path,
                                    &stream_F_path, &stream_f_F_path,
                                    true, half_substep_dt,
                                    substep_secondary_idd,
                                    false,
                                    nullptr,
                                    false,
                                    false,
                                    energy_timing,
                                    &stream_primary_stage_F_path,
                                    &stream_primary_stage_f_F_path);
                profile.energy_seconds += secondsSince(phase_start);
            }
            append_psi_history(
                (step + static_cast<double>(substep + 1) / depth_substeps) * grid.dt);
            append_eq10a_term_history(
                (step + static_cast<double>(substep + 1) / depth_substeps) * grid.dt);
            if (phys.save_substep_idd) {
                const double substep_x =
                    (step + static_cast<double>(substep + 1) / depth_substeps) * grid.dt;
                const double primary_for_total = phys.total_primary_dose_exclude_loss
                                               ? micro_primary_total_idd
                                               : micro_primary_idd;
                substep_idd_history.emplace_back(substep_x, micro_primary_idd);
                substep_total_idd_history.emplace_back(
                    substep_x, primary_for_total + micro_secondary_idd);
            }
            if (compute_idd && final_substep) {
                const double primary_for_total = phys.total_primary_dose_exclude_loss
                                               ? micro_primary_total_idd
                                               : micro_primary_idd;
                idd = micro_primary_idd;
                total_idd = primary_for_total + micro_secondary_idd;
            }
        }

        double t = (step + 1) * grid.dt;
        auto diagnostics_start = Clock::now();
        if (compute_idd) {
            idd_history.emplace_back(t, idd);
            total_idd_history.emplace_back(t, total_idd);
            proxy_history.emplace_back(t, 0.0);
            double primary_flux = 0.0;
            double secondary_flux = 0.0;
            double primary_boundary_flux = 0.0;
            double secondary_boundary_flux = 0.0;
            const bool need_flux = phys.flux_idd || phys.conservative_idd || phys.save_energy_flux;
            if (need_flux) {
                primary_flux = computeEnergyFluxStreaming(stream_F_path, stream_f_F_path);
                if (!phys.primary_only && !phys.energy_only) {
                    secondary_flux = computeEnergyFluxStreaming(stream_F1_path,
                                                                stream_f_F1_path);
                }
            }
            if (phys.conservative_idd) {
                primary_boundary_flux = computeLateralEnergyFluxStreaming(
                    stream_F_path, stream_f_F_path);
                if (!phys.primary_only && !phys.energy_only) {
                    secondary_boundary_flux = computeLateralEnergyFluxStreaming(
                        stream_F1_path, stream_f_F1_path);
                }
            }
            if (phys.flux_idd || phys.conservative_idd) {
                if (!have_previous_flux || !(t > previous_flux_depth)) {
                    throw std::runtime_error("Invalid depth interval for --flux-idd");
                }
                const double depth_delta = t - previous_flux_depth;
                const double flux_depth = 0.5 * (t + previous_flux_depth);
                double primary_value =
                    -(primary_flux - previous_primary_flux) / depth_delta;
                double total_value =
                    -((primary_flux + secondary_flux) -
                      (previous_primary_flux + previous_secondary_flux)) / depth_delta;
                if (phys.conservative_idd) {
                    primary_value -= 0.5 *
                        (primary_boundary_flux + previous_primary_boundary_flux);
                    total_value -= 0.5 *
                        (primary_boundary_flux + secondary_boundary_flux +
                         previous_primary_boundary_flux + previous_secondary_boundary_flux);
                }
                idd_history.back().second = primary_value;
                total_idd_history.back().second = total_value;
                // The finite difference represents the interval midpoint,
                // not the newly reached right face.
                idd_history.back().first = flux_depth;
                total_idd_history.back().first = flux_depth;
                previous_primary_flux = primary_flux;
                previous_secondary_flux = secondary_flux;
                if (phys.conservative_idd) {
                    previous_primary_boundary_flux = primary_boundary_flux;
                    previous_secondary_boundary_flux = secondary_boundary_flux;
                }
                previous_flux_depth = t;
            }
            if (phys.save_local_stopping_dose) {
                local_stopping_idd_history.emplace_back(
                    t, computeLocalStoppingDoseStreaming(stream_F_path, stream_f_F_path));
            }
            if (phys.save_energy_moments) {
                std::vector<double> primary =
                    computeEnergySummaryStreaming(stream_F_path, stream_f_F_path);
                std::vector<double> secondary{0.0, 0.0, 0.0};
                if (!phys.primary_only && !phys.energy_only) {
                    secondary = computeEnergySummaryStreaming(stream_F1_path,
                                                              stream_f_F1_path);
                }
                const double total_mass = primary[0] + secondary[0];
                double total_mean = 0.0;
                double total_var = 0.0;
                if (total_mass > Numerics::EPSILON) {
                    const double total_m1 = primary[0] * primary[1]
                                          + secondary[0] * secondary[1];
                    const double total_m2 = primary[0] * (primary[2]
                                                        + primary[1] * primary[1])
                                          + secondary[0] * (secondary[2]
                                                          + secondary[1] * secondary[1]);
                    total_mean = total_m1 / total_mass;
                    total_var = std::max(0.0, total_m2 / total_mass
                                            - total_mean * total_mean);
                }
                energy_summary_history.emplace_back(
                    t,
                    std::vector<double>{
                        primary[0], primary[1], primary[2],
                        secondary[0], secondary[1], secondary[2],
                        total_mass, total_mean, total_var
                    });
            }
            if (phys.save_energy_flux) {
                energy_flux_history.emplace_back(
                    t, std::vector<double>{primary_flux, secondary_flux,
                                             primary_flux + secondary_flux});
            }
            if (phys.save_energy_components) {
                const std::vector<double> primary =
                    computeStrictEnergyComponentsStreaming(stream_F_path, stream_f_F_path);
                std::vector<double> secondary{0.0, 0.0, 0.0, 0.0};
                double source_energy = 0.0;
                if (!phys.primary_only && !phys.energy_only) {
                    secondary = computeStrictEnergyComponentsStreaming(
                        stream_F1_path, stream_f_F1_path, true);
                    source_energy = computeSecondarySourceEnergyStreaming();
                }
                energy_component_history.emplace_back(
                    t, std::vector<double>{
                        primary[0], primary[1], primary[2],
                        secondary[0], secondary[1], secondary[2],
                        source_energy, primary[3] + secondary[3]
                    });
                if (phys.ledger_idd) {
                    const double primary_ledger = primary[0] + primary[1] + primary[2];
                    const double secondary_ledger = secondary[0] + secondary[1] + secondary[2];
                    const double total_ledger = primary_ledger + secondary_ledger - source_energy;
                    // This is the tracked-proton ledger approximation: untracked
                    // nuclear/photon/neutral deposition is intentionally zero.
                    idd_history.back().second = primary_ledger;
                    total_idd_history.back().second = total_ledger;
                }
            }
        }
        profile.diagnostics_seconds += secondsSince(diagnostics_start);
        profile.total_seconds += secondsSince(step_start);
        profile.steps++;

        for (size_t i = 0; i < phys.spot_depths.size(); ++i) {
            if (!spot_saved[i] && t + 0.5 * grid.dt >= phys.spot_depths[i]) {
                saveSpotPlaneStreaming(phys.spot_depths[i], t);
                spot_saved[i] = 1;
            }
        }

        if ((step + 1) % 100 == 0) {
            std::cout << "Step " << (step + 1) << ", t = " << t << "/" << tFinal;
            if (compute_idd) {
                std::cout << ", IDD = " << idd;
                if (!phys.primary_only && !phys.energy_only) {
                    std::cout << ", total IDD = " << total_idd;
                }
            }
            std::cout << std::endl;
        }
    }

    saveDepthResults(idd_history, "idd_output.txt");
    if (phys.primary_idd_rangeout_kernel) {
        savePrimaryRangeoutIdd(idd_history);
    }
    saveDepthResults(total_idd_history, "idd_total_output.txt");
    if (phys.save_substep_idd) {
        saveDepthResults(substep_idd_history, "idd_substeps_output.txt");
        saveDepthResults(substep_total_idd_history, "idd_total_substeps_output.txt");
    }
    saveDepthResults(proxy_history, "dose_output.txt");
    if (phys.save_local_stopping_dose) {
        saveDepthResults(local_stopping_idd_history, "local_stopping_idd_output.txt");
    }
    if (phys.save_energy_moments) {
        saveEnergySummary(energy_summary_history, "energy_summary.txt");
    }
    if (phys.save_energy_flux) {
        saveEnergyFlux(energy_flux_history, "energy_flux.txt");
    }
    if (phys.save_energy_components) {
        saveEnergyComponents(energy_component_history, "energy_components.txt");
    }
    const char* idd_kind = phys.ledger_idd ? "tracked-ledger"
                          : (phys.conservative_idd ? "conservative flux-derived"
                          : (phys.flux_idd ? "flux-derived" : "Eq.24"));
    std::cout << "Solver completed. Primary "
              << idd_kind
              << " IDD saved to idd_output.txt" << std::endl;
    std::cout << "Total " << idd_kind
              << " IDD saved to idd_total_output.txt" << std::endl;
    std::cout << "Diagnostic scalar proxy saved to dose_output.txt" << std::endl;
    if (phys.save_local_stopping_dose) {
        std::cout << "Local stopping IDD diagnostic saved to local_stopping_idd_output.txt"
                  << std::endl;
    }
    if (phys.profile_steps) {
        printStepProfile(profile);
    }
}

void BFPnSolver::strictEnergyStepFull(double* F, double* f_F, const double* source,
                                      bool is_secondary, double dt, cudaStream_t stream) {
    strictEnergyStepFullInto(F, f_F, d_full_strict_F_new.data(),
                             d_full_strict_f_new.data(), source, is_secondary, dt, stream);
    const size_t total = static_cast<size_t>(grid.Ng) *
                         (grid.Ny + 1) * (grid.Nz + 1) * grid.Nmu * grid.Nom;
    CUDA_CHECK(cudaMemcpyAsync(F, d_full_strict_F_new.data(), total * sizeof(double),
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(f_F, d_full_strict_f_new.data(), total * sizeof(double),
                               cudaMemcpyDeviceToDevice, stream));
}

void BFPnSolver::strictEnergyStepFullInto(const double* F, const double* f_F,
                                          double* F_new, double* f_F_new,
                                          const double* source, bool is_secondary,
                                          double dt, cudaStream_t stream) {
    const int n_angle = grid.Nmu * grid.Nom;
    const int lanes = (grid.Ny + 1) * (grid.Nz + 1) * grid.Nmu * grid.Nom;
    double* factors = is_secondary
        ? d_full_secondary_strict_factors.data()
        : d_full_primary_strict_factors.data();
    bool& factors_valid = is_secondary
        ? full_secondary_strict_factors_valid
        : full_primary_strict_factors_valid;
    const double* S_s = is_secondary ? d_S_s.data() : d_primary_S_s.data();
    const double* sigma_c = is_secondary
        ? d_sigma_c.data() : d_primary_sigma_c.data();
    const double* T_c = is_secondary ? d_T_c.data() : d_primary_T_c.data();
    const bool factors_match =
        factors_valid &&
        full_strict_factors_dt == dt &&
        full_strict_factors_dg == grid.dg &&
        full_strict_factors_density == phys.energy_density &&
        full_strict_factors_t_weighted_penalty == phys.t_weighted_sipg_penalty &&
        full_strict_factors_t_noflux_boundary == phys.strict_t_noflux_boundary;
    if (!phys.cache_strict_energy_factors || !factors_match) {
        factorCoalescedEnergyKernel<<<(n_angle+127)/128, 128, 0, stream>>>(
            factors, S_s, sigma_c, T_c,
            grid.Ng, dt, grid.dg, phys.energy_density, phys.t_weighted_sipg_penalty,
            phys.strict_t_noflux_boundary, grid.Nmu * grid.Nom);
        CUDA_CHECK(cudaGetLastError());
        if (phys.cache_strict_energy_factors) {
            factors_valid = true;
            full_strict_factors_dt = dt;
            full_strict_factors_dg = grid.dg;
            full_strict_factors_density = phys.energy_density;
            full_strict_factors_t_weighted_penalty = phys.t_weighted_sipg_penalty;
            full_strict_factors_t_noflux_boundary = phys.strict_t_noflux_boundary;
        }
    }
    constexpr int block_size = 256;
    const int blocks = (lanes + block_size - 1) / block_size;
    coalescedEnergyDgCnKernel<<<blocks, block_size, 0, stream>>>(
        F, f_F, F_new, f_F_new,
        source, nullptr, factors, grid.Ng, lanes, dt, is_secondary, grid.Nmu * grid.Nom);
    CUDA_CHECK(cudaGetLastError());
    if (is_secondary && phys.secondary_outflow_slope_reconstruction) {
        reconstructLowEnergyOutflowSlopeKernel<<<blocks, block_size, 0, stream>>>(
            F_new, f_F_new, grid.Ng, lanes);
        CUDA_CHECK(cudaGetLastError());
    }
    auto ledger_read=[&](const double* a,const double* b){
      return ledgerMoments(a,b,source,S_s,sigma_c,T_c,grid.Ng,grid.Ny,grid.Nz,n_angle,
       grid.energy_min,grid.dg,phys.energy_density,grid.du*grid.dv*grid.dy*grid.dz,
       phys.t_weighted_sipg_penalty,phys.strict_t_noflux_boundary,true,stream);
    };
    auto old_m=ledger_read(F,f_F),new_m=ledger_read(F_new,f_F_new);
    static std::ofstream ledger_file("cn_energy_ledger.csv");
    static int ledger_call=0;
    if(ledger_call==0)ledger_file<<"call,secondary,dt,energy_old,energy_new,removal_old,removal_new,stopping_old,stopping_new,loss_old,loss_new,cutoff_old,cutoff_new,source_energy,cn_residual\n";
    double residual=new_m[0]-old_m[0]+dt*.5*(old_m[1]+new_m[1])-dt*old_m[5];
    ledger_file<<std::setprecision(17)<<ledger_call++<<','<<is_secondary<<','<<dt<<','
     <<old_m[0]<<','<<new_m[0]<<','<<old_m[1]<<','<<new_m[1]<<','
     <<old_m[2]<<','<<new_m[2]<<','<<old_m[3]<<','<<new_m[3]<<','
     <<old_m[4]<<','<<new_m[4]<<','<<old_m[5]<<','<<residual<<'\n';

}

void BFPnSolver::stepCoupled(StepProfile* profile) {
    const double half_dt = 0.5 * grid.dt;
    const int nyz = (grid.Ny + 1) * (grid.Nz + 1);
    const int n_angle = grid.Nmu * grid.Nom;
    const size_t total = static_cast<size_t>(nyz) * grid.Ng * n_angle;
    const bool centered_q1_source =
        phys.eq15_straggling && !phys.legacy_energy &&
        (phys.paper_strict || phys.secondary_source_q1_only);

    auto primary_energy = [&] {
        auto phase_start = Clock::now();
        if (phys.eq15_straggling && !phys.legacy_energy) {
            strictEnergyStepFull(d_F.data(), d_f_F.data(), nullptr, false,
                                 half_dt, stream_primary[0]);
        } else {
            energy_solver->solve(d_F.data(), d_f_F.data(),
                                d_F.data(), d_f_F.data(),
                                d_primary_S_s.data(), d_primary_sigma_c.data(),
                                d_primary_T_c.data(),
                                half_dt, grid.dg, phys.energy_density, nyz, n_angle,
                                false, nullptr, nullptr, phys.legacy_energy,
                                phys.eq15_straggling, stream_primary[0],
                                profile ? &profile->energy_timing : nullptr);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_primary[0]));
        if (profile) {
            const double elapsed = secondsSince(phase_start);
            profile->energy_seconds += elapsed;
            profile->primary_energy_solve_seconds += elapsed;
        }
    };
    auto secondary_energy = [&] {
        auto phase_start = Clock::now();
        if (phys.eq15_straggling && !phys.legacy_energy) {
            constexpr int block_size = 256;
            constexpr int source_out_tile = 64;
            dim3 source_grid(
                static_cast<unsigned int>((total / grid.Ng + block_size - 1) / block_size),
                static_cast<unsigned int>((grid.Ng + source_out_tile - 1) / source_out_tile));
            const bool q1_only_source = phys.paper_strict || phys.secondary_source_q1_only;
            if (q1_only_source) {
                if (phys.projected_source_weak_form) {
                    const auto source_start=Clock::now();
                    const unsigned int source_blocks=(total+block_size-1)/block_size;
                    separatedSourceAngularKernel<<<source_blocks,block_size,0,stream_secondary>>>(
                        d_F.data(),d_primary_stage_F.data(),d_f_F.data(),d_primary_stage_f_F.data(),
                        d_full_strict_F_new.data(),d_full_strict_f_new.data(),
                        d_ker_v_col_ptr.data(),d_ker_v_in_idx.data(),d_ker_v_sparse_values.data(),
                        grid.Ng,static_cast<int>(total/grid.Ng),n_angle);
                    CUDA_CHECK(cudaGetLastError());
                    separatedSourceEnergyKernel<<<source_blocks,block_size,0,stream_secondary>>>(
                        d_full_strict_F_new.data(),d_full_strict_f_new.data(),d_full_secondary_source.data(),
                        d_ker_e1.data(),d_ker_e2.data(),d_ker_e_ptr.data(),d_ker_e_in_idx.data(),
                        grid.Ng,static_cast<int>(total/grid.Ng),grid.dg,phys.legacy_secondary_source_dg);
                    CUDA_CHECK(cudaGetLastError());
                    if(profile){
                        CUDA_CHECK(cudaStreamSynchronize(stream_secondary));
                        profile->energy_timing.secondary_source_seconds+=secondsSince(source_start);
                    }
                } else {
                streamingSecondarySourceTiledEnergyCenteredQ1Kernel<source_out_tile><<<
                    source_grid, block_size, 0, stream_secondary>>>(
                    d_F.data(), d_primary_stage_F.data(), d_full_secondary_source.data(),
                    d_ker_e1.data(), d_ker_v_col_ptr.data(), d_ker_v_in_idx.data(),
                    d_ker_v_sparse_values.data(), d_ker_e_tile_ptr.data(),
                    d_ker_e_tile_in_idx.data(), grid.Ng, grid.Ng,
                    static_cast<int>(total / grid.Ng), 0, static_cast<int>(n_angle), grid.dg,
                    phys.legacy_secondary_source_dg);
                }
            } else {
                auto build_legacy_source = [&](const double* primary_F, const double* primary_f,
                                               double* source) {
                    streamingSecondarySourceTiledEnergyKernel<source_out_tile, false><<<
                        source_grid, block_size, 0, stream_secondary>>>(
                        primary_F, primary_f, source, nullptr,
                        d_ker_e1.data(), d_ker_e2.data(), d_ker_v_col_ptr.data(),
                        d_ker_v_in_idx.data(), d_ker_v_sparse_values.data(),
                        d_ker_e_begin.data(), d_ker_e_end.data(), d_ker_e_ptr.data(),
                        d_ker_e_in_idx.data(), d_ker_e_tile_ptr.data(),
                        d_ker_e_tile_in_idx.data(), grid.Ng, grid.Ng,
                        static_cast<int>(total / grid.Ng), 0, static_cast<int>(n_angle), grid.dg,
                        false, phys.legacy_secondary_source_dg);
                };
                build_legacy_source(d_F.data(), d_f_F.data(), d_full_secondary_source.data());
                build_legacy_source(d_primary_stage_F.data(), d_primary_stage_f_F.data(),
                                    d_full_secondary_source_old.data());
                const int source_blocks = static_cast<int>((total + block_size - 1) /
                                                           block_size);
                averageFullSourceKernel<<<source_blocks, block_size, 0, stream_secondary>>>(
                    d_full_secondary_source.data(), d_full_secondary_source_old.data(), total);
            }
            CUDA_CHECK(cudaGetLastError());
            strictEnergyStepFull(d_F1.data(), d_f_F1.data(), d_full_secondary_source.data(),
                                 true, half_dt, stream_secondary);
        } else {
            // Use the same corrected angle-grid/CSR source assembly as the
            // strict and streaming paths.  The energy update itself remains
            // the existing legacy/non-straggling recurrence.
            constexpr int block_size = 256;
            constexpr int source_out_tile = 64;
            dim3 source_grid(
                static_cast<unsigned int>((total / grid.Ng + block_size - 1) /
                                          block_size),
                static_cast<unsigned int>((grid.Ng + source_out_tile - 1) /
                                          source_out_tile));
            auto source_start = Clock::now();
            streamingSecondarySourceTiledEnergyKernel<source_out_tile><<<
                source_grid, block_size, 0, stream_secondary>>>(
                    d_F.data(), d_f_F.data(), d_full_secondary_source.data(), nullptr,
                    d_ker_e1.data(), d_ker_e2.data(), d_ker_v_col_ptr.data(),
                    d_ker_v_in_idx.data(), d_ker_v_sparse_values.data(),
                    d_ker_e_begin.data(), d_ker_e_end.data(), d_ker_e_ptr.data(),
                    d_ker_e_in_idx.data(), d_ker_e_tile_ptr.data(), d_ker_e_tile_in_idx.data(),
                    grid.Ng, grid.Ng,
                    static_cast<int>(total / grid.Ng), 0, static_cast<int>(n_angle),
                    grid.dg, phys.paper_strict || phys.secondary_source_q1_only,
                    phys.legacy_secondary_source_dg);
            streamingSecondarySourceTiledEnergyKernel<source_out_tile><<<
                source_grid, block_size, 0, stream_secondary>>>(
                d_primary_stage_F.data(), d_primary_stage_f_F.data(),
                d_full_secondary_source_old.data(), nullptr,
                d_ker_e1.data(), d_ker_e2.data(), d_ker_v_col_ptr.data(),
                d_ker_v_in_idx.data(), d_ker_v_sparse_values.data(),
                d_ker_e_begin.data(), d_ker_e_end.data(), d_ker_e_ptr.data(),
                d_ker_e_in_idx.data(), d_ker_e_tile_ptr.data(), d_ker_e_tile_in_idx.data(),
                grid.Ng, grid.Ng, static_cast<int>(total / grid.Ng), 0,
                static_cast<int>(n_angle), grid.dg,
                phys.paper_strict || phys.secondary_source_q1_only,
                phys.legacy_secondary_source_dg);
            const int source_blocks = static_cast<int>((total + block_size - 1) / block_size);
            averageFullSourceKernel<<<source_blocks, block_size, 0, stream_secondary>>>(
                d_full_secondary_source.data(), d_full_secondary_source_old.data(), total);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(stream_secondary));
            if (profile) {
                profile->energy_timing.secondary_source_seconds +=
                    secondsSince(source_start);
            }

            EnergyTiming update_timing;
            energy_solver->solve(
                d_F1.data(), d_f_F1.data(), d_F1.data(), d_f_F1.data(),
                d_S_s.data(), d_sigma_c.data(), d_T_c.data(),
                half_dt, grid.dg, phys.energy_density, nyz, n_angle,
                true, d_full_secondary_source.data(), nullptr,
                phys.legacy_energy, phys.eq15_straggling, stream_secondary,
                profile ? &update_timing : nullptr);
            if (profile) {
                profile->energy_timing.secondary_update_seconds +=
                    update_timing.copy_in_seconds + update_timing.legacy_kernel_seconds +
                    update_timing.precompute_seconds + update_timing.recurrence_seconds +
                    update_timing.copy_out_seconds;
                profile->energy_timing.copy_in_seconds += update_timing.copy_in_seconds;
                profile->energy_timing.legacy_kernel_seconds +=
                    update_timing.legacy_kernel_seconds;
                profile->energy_timing.precompute_seconds += update_timing.precompute_seconds;
                profile->energy_timing.recurrence_seconds += update_timing.recurrence_seconds;
                profile->energy_timing.copy_out_seconds += update_timing.copy_out_seconds;
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_secondary));
        if (profile) profile->energy_seconds += secondsSince(phase_start);
    };
    auto transport_angle_transport = [&](double* F, double* f_F, cudaStream_t stream) {

        const bool ledger_secondary=F==d_F1.data();
        auto ledger_current=[&](){
          return ledgerMoments(F,f_F,nullptr,nullptr,nullptr,nullptr,
           grid.Ng,grid.Ny,grid.Nz,n_angle,grid.energy_min,grid.dg,phys.energy_density,
           grid.du*grid.dv*grid.dy*grid.dz,phys.t_weighted_sipg_penalty,
           phys.strict_t_noflux_boundary,false,stream)[0];
        };
        static std::ofstream stage_file("transport_angle_ledger.csv");
        static int stage_call=0;
        if(stage_call==0)stage_file<<"call,secondary,energy_before,energy_after_transport1,energy_after_angle,energy_after_transport2\n";
        double ledger_before=ledger_current();
        if (!phys.no_transport) {
            auto phase_start = Clock::now();
            transport_solver->solveEq18(F, d_Omend.data(), grid.Ng, n_angle, half_dt,
                                        stream, phys.no_spatial_clipping);
            transport_solver_slope->solveEq18(
                f_F, d_Omend.data(), grid.Ng, n_angle, half_dt,
                stream_primary[1], true);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamSynchronize(stream_primary[1]));
            if (profile) profile->transport_seconds += secondsSince(phase_start);
        }
        double ledger_t1=ledger_current();
        if (!phys.no_angle) {
            auto phase_start = Clock::now();
            angle_solver->solveEq19(F, d_sig_trg.data(), nyz, grid.Ng, grid.dt,
                                    phys.density, stream);
            angle_solver_slope->solveEq19(
                f_F, d_sig_trg.data(), nyz, grid.Ng, grid.dt,
                phys.density, stream_primary[1]);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamSynchronize(stream_primary[1]));
            if (profile) profile->angle_seconds += secondsSince(phase_start);
        }
        double ledger_angle=ledger_current();
        if (!phys.no_transport) {
            auto phase_start = Clock::now();
            transport_solver->solveEq18(F, d_Omend.data(), grid.Ng, n_angle, half_dt,
                                        stream, phys.no_spatial_clipping);
            transport_solver_slope->solveEq18(
                f_F, d_Omend.data(), grid.Ng, n_angle, half_dt,
                stream_primary[1], true);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamSynchronize(stream_primary[1]));
            if (profile) profile->transport_seconds += secondsSince(phase_start);
        }
        double ledger_t2=ledger_current();
        stage_file<<std::setprecision(17)<<stage_call++<<','<<ledger_secondary<<','<<ledger_before<<','<<ledger_t1<<','<<ledger_angle<<','<<ledger_t2<<'\n';
    };
    auto save_primary_endpoint = [&] {
        CUDA_CHECK(cudaMemcpyAsync(d_primary_stage_F.data(), d_F.data(),
                                   total * sizeof(double), cudaMemcpyDeviceToDevice,
                                   stream_primary[0]));
        if (!centered_q1_source || phys.projected_source_weak_form) {
            CUDA_CHECK(cudaMemcpyAsync(d_primary_stage_f_F.data(), d_f_F.data(),
                                       total * sizeof(double), cudaMemcpyDeviceToDevice,
                                       stream_primary[0]));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_primary[0]));
    };

    save_primary_endpoint();
    primary_energy();
    secondary_energy();
    // T and A are block diagonal in the primary/secondary index, so their
    // species-wise execution order is equivalent to advancing both together.
    transport_angle_transport(d_F1.data(), d_f_F1.data(), stream_secondary);
    transport_angle_transport(d_F.data(), d_f_F.data(), stream_primary[0]);
    save_primary_endpoint();
    primary_energy();
    secondary_energy();
}

void BFPnSolver::stepPrimary(int ping, double t, StepProfile* profile) {
    const double half_dt = 0.5 * grid.dt;
    const bool strict_straggling = phys.eq15_straggling && !phys.legacy_energy;
    double* F_state = d_F.data();
    double* f_F_state = d_f_F.data();

    auto primary_energy = [&] {
        if (strict_straggling) {
            // The two Strang half-steps alternate d_F and the strict output
            // buffers, so their results become the next input without a
            // full-state device-to-device copy.
            double* next_F = F_state == d_F.data()
                           ? d_full_strict_F_new.data() : d_F.data();
            double* next_f_F = f_F_state == d_f_F.data()
                             ? d_full_strict_f_new.data() : d_f_F.data();
            strictEnergyStepFullInto(F_state, f_F_state, next_F, next_f_F,
                                     nullptr, false, half_dt, stream_primary[0]);
            F_state = next_F;
            f_F_state = next_f_F;
        } else {
            energy_solver->solve(d_F.data(), d_f_F.data(),
                                d_F.data(), d_f_F.data(),
                                d_primary_S_s.data(), d_primary_sigma_c.data(),
                                d_primary_T_c.data(),
                                half_dt, grid.dg, phys.energy_density,
                                (grid.Ny+1)*(grid.Nz+1), grid.Nmu*grid.Nom,
                                false, nullptr, nullptr,
                                phys.legacy_energy, phys.eq15_straggling, stream_primary[0],
                                profile ? &profile->energy_timing : nullptr);
        }
    };

    auto phase_start = Clock::now();
    primary_energy();
    CUDA_CHECK(cudaStreamSynchronize(stream_primary[0]));
    if (profile) {
        double elapsed = secondsSince(phase_start);
        profile->energy_seconds += elapsed;
        profile->primary_energy_solve_seconds += elapsed;
    }

    if (!phys.no_transport) {
        phase_start = Clock::now();
        transport_solver->solveEq18(F_state, d_Omend.data(),
                                    grid.Ng, grid.Nmu*grid.Nom, half_dt,
                                    stream_primary[0], phys.no_spatial_clipping);
        transport_solver_slope->solveEq18(f_F_state, d_Omend.data(),
                                          grid.Ng, grid.Nmu*grid.Nom, half_dt,
                                          stream_primary[1], true);
        CUDA_CHECK(cudaStreamSynchronize(stream_primary[0]));
        CUDA_CHECK(cudaStreamSynchronize(stream_primary[1]));
        if (profile) profile->transport_seconds += secondsSince(phase_start);
    }

    if(std::getenv("BFPN_FULL_MODEL_CAPTURE"))angleAuditCapture(F_state,f_F_state,grid.Ng,grid.Nmu*grid.Nom,grid.Ny,grid.Nz,grid.du,grid.dv,grid.dy,grid.dz,"before");
    if (!phys.no_angle) {
        phase_start = Clock::now();
        angle_solver->solveEq19(F_state, d_sig_trg.data(),
                                (grid.Ny+1)*(grid.Nz+1), grid.Ng, grid.dt,
                                phys.density, stream_primary[0]);
        angle_solver_slope->solveEq19(f_F_state, d_sig_trg.data(),
                                      (grid.Ny+1)*(grid.Nz+1), grid.Ng, grid.dt,
                                      phys.density, stream_primary[1]);
        CUDA_CHECK(cudaStreamSynchronize(stream_primary[0]));
        CUDA_CHECK(cudaStreamSynchronize(stream_primary[1]));
        if (profile) profile->angle_seconds += secondsSince(phase_start);
    }

    if (!phys.no_transport) {
        phase_start = Clock::now();
        transport_solver->solveEq18(F_state, d_Omend.data(),
                                    grid.Ng, grid.Nmu*grid.Nom, half_dt,
                                    stream_primary[0], phys.no_spatial_clipping);
        transport_solver_slope->solveEq18(f_F_state, d_Omend.data(),
                                          grid.Ng, grid.Nmu*grid.Nom, half_dt,
                                          stream_primary[1], true);
        CUDA_CHECK(cudaStreamSynchronize(stream_primary[0]));
        CUDA_CHECK(cudaStreamSynchronize(stream_primary[1]));
        if (profile) profile->transport_seconds += secondsSince(phase_start);
    }

    if(std::getenv("BFPN_FULL_MODEL_CAPTURE"))angleAuditCapture(F_state,f_F_state,grid.Ng,grid.Nmu*grid.Nom,grid.Ny,grid.Nz,grid.du,grid.dv,grid.dy,grid.dz,"after");
    phase_start = Clock::now();
    primary_energy();
    CUDA_CHECK(cudaStreamSynchronize(stream_primary[0]));
    if (profile) {
        double elapsed = secondsSince(phase_start);
        profile->energy_seconds += elapsed;
        profile->primary_energy_solve_seconds += elapsed;
    }
    if(std::getenv("BFPN_FULL_MODEL_CAPTURE"))angleAuditCapture(F_state,f_F_state,grid.Ng,grid.Nmu*grid.Nom,grid.Ny,grid.Nz,grid.du,grid.dv,grid.dy,grid.dz,"end");

}

void BFPnSolver::stepPrimaryEnergyOnly(StepProfile* profile) {
    const double half_dt = 0.5 * grid.dt;
    for (int pass = 0; pass < 2; ++pass) {
        auto phase_start = Clock::now();
        if (phys.eq15_straggling && !phys.legacy_energy) {
            strictEnergyStepFull(d_F.data(), d_f_F.data(), nullptr, false,
                                 half_dt, stream_primary[0]);
        } else {
            energy_solver->solve(d_F.data(), d_f_F.data(),
                                d_F.data(), d_f_F.data(),
                                d_primary_S_s.data(), d_primary_sigma_c.data(),
                                d_primary_T_c.data(),
                                half_dt, grid.dg, phys.energy_density,
                                (grid.Ny+1)*(grid.Nz+1), grid.Nmu*grid.Nom,
                                false, nullptr, nullptr,
                                phys.legacy_energy, phys.eq15_straggling,
                                stream_primary[0],
                                profile ? &profile->energy_timing : nullptr);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_primary[0]));
        if (profile) {
            double elapsed = secondsSince(phase_start);
            profile->energy_seconds += elapsed;
            profile->primary_energy_solve_seconds += elapsed;
        }
    }
}

void BFPnSolver::stepLitePrimary() {
    const int nyz = (grid.Ny + 1) * (grid.Nz + 1);
    const int n_angle = grid.Nmu * grid.Nom;
    const long long n_per_E = static_cast<long long>(nyz) * n_angle;

    constexpr int block_size = 256;
    int grid_size = static_cast<int>((n_per_E + block_size - 1) / block_size);

    litePrimaryEnergyStepKernel<<<grid_size, block_size>>>(
        d_F.data(),
        d_primary_S_s.data(),
        d_primary_sigma_c.data(),
        grid.Ng,
        nyz,
        n_angle,
        grid.dt,
        grid.dg
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

double BFPnSolver::computeScalarDoseProxy() {
    // 简化的剂量计算
    // 实际应该实现完整的积分，这里先基于 f_F 做一个能量沉积分近似
    size_t nyz = (grid.Ny + 1) * (grid.Nz + 1);
    size_t n_angle = grid.Nmu * grid.Nom;
    size_t total = nyz * grid.Ng * n_angle;

    // 这里使用一个非常简化的剂量近似：把当前时间步在所有网格和角度上损失的“通量”累加，
    // 视为与沉积能量成正比，再乘以能群宽度 dg 作为积分权重。
    constexpr int block_size = 256;
    size_t num_blocks = (total + block_size * 2 - 1) / (block_size * 2);
    if (num_blocks > d_reduction_sums.getSize()) {
        throw std::runtime_error("Dose reduction buffer is too small");
    }

    reduceSumKernel<<<static_cast<int>(num_blocks),
                      block_size,
                      block_size * sizeof(double)>>>(
        d_f_F.data(), d_reduction_sums.data(), total
    );
    CUDA_CHECK(cudaGetLastError());

    double dose_step = reducePartialsToHost(num_blocks);
    dose_step *= grid.dg;

    return dose_step;
}

double BFPnSolver::computeEnergyFlux(const double* F, const double* f_F) {
    size_t nyz = (grid.Ny + 1) * (grid.Nz + 1);
    size_t n_angle = grid.Nmu * grid.Nom;
    size_t total = nyz * grid.Ng * n_angle;

    constexpr int block_size = 256;
    size_t num_blocks = (total + block_size * 2 - 1) / (block_size * 2);
    if (num_blocks > d_reduction_sums.getSize()) {
        throw std::runtime_error("Energy flux reduction buffer is too small");
    }

    energyFluxKernel<<<static_cast<int>(num_blocks),
                       block_size,
                       block_size * sizeof(double)>>>(
        F,
        f_F,
        d_en.data(),
        d_reduction_sums.data(),
        grid.Ng, static_cast<int>(nyz), static_cast<int>(n_angle), grid.Ny, grid.Nz,
        grid.dg, grid.du, grid.dv, grid.dy, grid.dz,
        phys.trapezoidal_yz,
        total
    );
    CUDA_CHECK(cudaGetLastError());

    return reducePartialsToHost(num_blocks);
}

double BFPnSolver::computeIntegratedDepthDose(bool include_secondary) {
    size_t nyz = (grid.Ny + 1) * (grid.Nz + 1);
    size_t n_angle = grid.Nmu * grid.Nom;
    size_t total = nyz * grid.Ng * n_angle;

    constexpr int block_size = 256;
    size_t num_blocks = (total + block_size * 2 - 1) / (block_size * 2);
    if (num_blocks > d_reduction_sums.getSize()) {
        throw std::runtime_error("IDD reduction buffer is too small");
    }

    if (phys.eq15_straggling && !phys.legacy_energy) {
        // Keep the in-memory diagnostic identical to the strict streaming
        // path: Eq. (24) is evaluated from the same discrete Eq. (15)
        // operator, rather than by the legacy local-deposition proxy.
        const bool include_primary_loss =
            phys.dose_catastrophic_loss &&
            (include_secondary
                ? !phys.total_primary_dose_exclude_loss
                : !phys.primary_dose_exclude_loss);
        auto strict_idd = [&](const double* F, const double* f_F,
                              const double* S_s, const double* sigma_c,
                              const double* T_c, bool include_loss,
                              bool slope_only, const double* source_term,
                              bool add_source_energy,
                              const double* primary_loss_F = nullptr,
                              const double* primary_loss_f = nullptr,
                              const double* primary_loss_sigma = nullptr) {
            strictEnergyDepositionLaneKernel<<<static_cast<int>(num_blocks),
                                               block_size,
                                               block_size * sizeof(double)>>>(
                F, f_F, source_term, primary_loss_F, primary_loss_f,
                primary_loss_sigma,
                S_s, sigma_c, T_c, d_en.data(),
                d_reduction_sums.data(),
                grid.Ng, static_cast<int>(nyz * n_angle), 0,
                static_cast<int>(nyz), static_cast<int>(n_angle), grid.Ny, grid.Nz,
                grid.dg, phys.density,
                grid.du * grid.dv * grid.dy * grid.dz,
                phys.trapezoidal_yz,
                false,
                add_source_energy,
                phys.secondary_eq13_formula,
                slope_only,
                phys.t_weighted_sipg_penalty,
                !phys.strict_dose_omit_t,
                include_loss,
                phys.strict_t_noflux_boundary,
                d_loss_dose_fraction.data(),
                phys.catastrophic_loss_local_deposit_energy
                    ? d_loss_deposit_energy.data() : nullptr,
                total);
            CUDA_CHECK(cudaGetLastError());
            return reducePartialsToHost(num_blocks);
        };
        double value = strict_idd(d_F.data(), d_f_F.data(),
                                  d_primary_S_s.data(), d_primary_sigma_c.data(),
                                  d_primary_T_c.data(), include_primary_loss, false,
                                  nullptr, false);
        if (phys.primary_only && !include_secondary) {
            static int primary_audit_step=0;
            static std::ofstream primary_audit("dose_components_audit.csv");
            if(primary_audit_step==0)primary_audit<<"depth_cm,primary_material,primary_continuous,primary_stopping,secondary_material,source_energy,last_primary,last_total\n";
            const double pc=strict_idd(d_F.data(),d_f_F.data(),d_primary_S_s.data(),d_primary_sigma_c.data(),d_primary_T_c.data(),false,false,nullptr,false);
            const bool saved_omit=phys.strict_dose_omit_t;
            phys.strict_dose_omit_t=true;
            const double ps=strict_idd(d_F.data(),d_f_F.data(),d_primary_S_s.data(),d_primary_sigma_c.data(),d_primary_T_c.data(),false,false,nullptr,false);
            phys.strict_dose_omit_t=saved_omit;
            primary_audit<<std::setprecision(17)<<(++primary_audit_step)*grid.dt<<','<<value<<','<<pc<<','<<ps<<",0,0,"<<value<<','<<value<<'\n';
        }
        if (include_secondary && !phys.primary_only && !phys.energy_only) {
            const double secondary_no_loss = strict_idd(
                d_F1.data(), d_f_F1.data(), d_S_s.data(), d_sigma_c.data(),
                d_T_c.data(), false, phys.secondary_dose_slope_only,
                phys.secondary_eq24_formula ? d_full_secondary_source.data() : nullptr,
                phys.secondary_eq24_formula && !phys.secondary_source_energy_exclude,
                phys.secondary_eq24_formula ? d_F.data() : nullptr,
                phys.secondary_eq24_formula ? d_f_F.data() : nullptr,
                phys.secondary_eq24_formula ? d_primary_sigma_c.data() : nullptr);
            double secondary = secondary_no_loss;
            if ((include_primary_loss || phys.secondary_eq24_formula) &&
                !phys.secondary_dose_exclude_loss) {
                // Keep the source-energy contribution in the functional. The
                // loss correction must compare two operators with the same
                // source convention; otherwise the source term cancels from
                // (with_loss - no_loss) and changing its sign has no effect.
                double secondary_no_loss_for_delta = secondary_no_loss;
                if (phys.secondary_eq24_formula) {
                    secondary_no_loss_for_delta = strict_idd(
                        d_F1.data(), d_f_F1.data(), d_S_s.data(), d_sigma_c.data(),
                        d_T_c.data(), false, phys.secondary_dose_slope_only,
                        nullptr, false,
                        d_F.data(), d_f_F.data(), d_primary_sigma_c.data());
                }
                const double secondary_with_loss = strict_idd(
                    d_F1.data(), d_f_F1.data(), d_S_s.data(), d_sigma_c.data(),
                    d_T_c.data(), true, phys.secondary_dose_slope_only,
                    nullptr, false,
                    phys.secondary_eq24_formula ? d_F.data() : nullptr,
                    phys.secondary_eq24_formula ? d_f_F.data() : nullptr,
                    phys.secondary_eq24_formula ? d_primary_sigma_c.data() : nullptr);
                secondary += phys.secondary_loss_dose_scale *
                             (secondary_with_loss - secondary_no_loss_for_delta);
            }
            value += phys.secondary_dose_scale * secondary;
        }
        if (include_secondary) {
            static int audit_step = 0;
            static std::ofstream audit("dose_components_audit.csv");
            if (audit_step == 0) audit << "depth_cm,primary_material,primary_continuous,primary_stopping,secondary_material,source_energy,last_primary,last_total\n";
            if (audit_step % 1 == 0) {
                const double pm = strict_idd(d_F.data(), d_f_F.data(), d_primary_S_s.data(), d_primary_sigma_c.data(), d_primary_T_c.data(), true, false, nullptr, false);
                const double pc = strict_idd(d_F.data(), d_f_F.data(), d_primary_S_s.data(), d_primary_sigma_c.data(), d_primary_T_c.data(), false, false, nullptr, false);
                const bool saved_omit = phys.strict_dose_omit_t;
                phys.strict_dose_omit_t = true;
                const double ps = strict_idd(d_F.data(), d_f_F.data(), d_primary_S_s.data(), d_primary_sigma_c.data(), d_primary_T_c.data(), false, false, nullptr, false);
                phys.strict_dose_omit_t = saved_omit;
                const double sm = strict_idd(d_F1.data(), d_f_F1.data(), d_S_s.data(), d_sigma_c.data(), d_T_c.data(), true, false, nullptr, false);
                const double sms = strict_idd(d_F1.data(), d_f_F1.data(), d_S_s.data(), d_sigma_c.data(), d_T_c.data(), true, false, d_full_secondary_source.data(), true);
                const double pp = strict_idd(d_F.data(), d_f_F.data(), d_primary_S_s.data(), d_primary_sigma_c.data(), d_primary_T_c.data(), !phys.primary_dose_exclude_loss, false, nullptr, false);
                audit << std::setprecision(17) << (audit_step+1)*grid.dt << ',' << pm << ',' << pc << ',' << ps << ',' << sm << ',' << sm-sms << ',' << pp << ',' << value << '\n';
            }
            ++audit_step;
        }
        return value;
    } else {
        integratedDepthDoseKernel<<<static_cast<int>(num_blocks),
                                    block_size,
                                    block_size * sizeof(double)>>>(
            d_F.data(), d_f_F.data(),
            d_F1.data(), d_f_F1.data(),
            d_S_s.data(), d_sigma_c.data(), d_en.data(),
            d_reduction_sums.data(),
            grid.Ng, static_cast<int>(nyz), static_cast<int>(n_angle),
            grid.Ny, grid.Nz,
            grid.dg, grid.du, grid.dv, grid.dy, grid.dz,
            phys.density,
            phys.trapezoidal_yz,
            phys.dose_catastrophic_loss,
            phys.secondary_dose_scale,
            phys.secondary_loss_dose_scale,
            d_loss_dose_fraction.data(),
            phys.catastrophic_loss_local_deposit_energy
                ? d_loss_deposit_energy.data() : nullptr,
            total
        );
    }
    CUDA_CHECK(cudaGetLastError());

    return reducePartialsToHost(num_blocks);
}

std::vector<double> BFPnSolver::computeEnergyMoments() {
    int nyz = (grid.Ny + 1) * (grid.Nz + 1);
    int n_angle = grid.Nmu * grid.Nom;
    if (d_energy_moments.getSize() < static_cast<size_t>(grid.Ng) * 2) {
        d_energy_moments.allocate(static_cast<size_t>(grid.Ng) * 2);
    }

    constexpr int block_size = 256;
    energyMomentKernel<<<grid.Ng,
                         block_size,
                         2 * block_size * sizeof(double)>>>(
        d_F.data(), d_f_F.data(),
        d_F1.data(), d_f_F1.data(),
        d_energy_moments.data(),
        grid.Ng, nyz, n_angle, grid.Ny, grid.Nz, phys.trapezoidal_yz,
        grid.du, grid.dv, grid.dy, grid.dz
    );
    CUDA_CHECK(cudaGetLastError());

    std::vector<double> moments(static_cast<size_t>(grid.Ng) * 2);
    d_energy_moments.copyToHost(moments.data(), moments.size());
    return moments;
}

double BFPnSolver::computeIntegratedDepthDoseLite() {
    size_t nyz = (grid.Ny + 1) * (grid.Nz + 1);
    size_t n_angle = grid.Nmu * grid.Nom;
    size_t total = nyz * grid.Ng * n_angle;

    constexpr int block_size = 256;
    size_t num_blocks = (total + block_size * 2 - 1) / (block_size * 2);
    if (num_blocks > d_reduction_sums.getSize()) {
        throw std::runtime_error("IDD reduction buffer is too small");
    }

    integratedDepthDoseLiteKernel<<<static_cast<int>(num_blocks),
                                    block_size,
                                    block_size * sizeof(double)>>>(
        d_F.data(),
        d_primary_S_s.data(),
        d_primary_sigma_c.data(),
        d_en.data(),
        d_reduction_sums.data(),
        grid.Ng, static_cast<int>(nyz), static_cast<int>(n_angle),
        grid.Ny, grid.Nz,
        grid.dg, grid.du, grid.dv, grid.dy, grid.dz,
        phys.density,
        phys.trapezoidal_yz,
        phys.dose_catastrophic_loss,
        d_loss_dose_fraction.data(),
        phys.catastrophic_loss_local_deposit_energy
            ? d_loss_deposit_energy.data() : nullptr,
        total
    );
    CUDA_CHECK(cudaGetLastError());

    return reducePartialsToHost(num_blocks);
}

std::vector<double> BFPnSolver::computeSpotDosePlane() {
    int nyz = (grid.Ny + 1) * (grid.Nz + 1);
    int n_angle = grid.Nmu * grid.Nom;
    if (d_spot_plane.getSize() < static_cast<size_t>(nyz)) {
        d_spot_plane.allocate(nyz);
    }

    constexpr int block_size = 256;
    int grid_size = (nyz + block_size - 1) / block_size;
    spotDosePlaneKernel<<<grid_size, block_size>>>(
        d_F.data(), d_f_F.data(),
        d_F1.data(), d_f_F1.data(),
        d_primary_S_s.data(),
        d_primary_sigma_c.data(),
        d_S_s.data(),
        d_sigma_c.data(),
        d_en.data(),
        d_spot_plane.data(),
        grid.Ng, nyz, n_angle, grid.Ny, grid.Nz,
        grid.dg, grid.du, grid.dv,
        phys.density,
        phys.dose_catastrophic_loss,
        d_loss_dose_fraction.data(),
        phys.catastrophic_loss_local_deposit_energy
            ? d_loss_deposit_energy.data() : nullptr
    );
    CUDA_CHECK(cudaGetLastError());

    std::vector<double> h_plane(nyz);
    d_spot_plane.copyToHost(h_plane.data(), h_plane.size());
    return h_plane;
}

void BFPnSolver::saveUvDosePlane(double requested_depth, double actual_depth,
                                 double primary_idd, double total_idd) {
    const int n_angle=grid.Nmu*grid.Nom;
    if (d_uv_dose_plane.getSize() < static_cast<size_t>(3*n_angle))
        d_uv_dose_plane.allocate(3*n_angle);
    uvDosePlaneKernel<<<(n_angle + 127) / 128,128>>>(
        d_F.data(),d_f_F.data(),d_F1.data(),d_f_F1.data(),
        d_primary_S_s.data(),d_primary_sigma_c.data(),d_primary_T_c.data(),
        d_S_s.data(),d_sigma_c.data(),d_T_c.data(),d_en.data(),
        d_loss_dose_fraction.data(),
        phys.catastrophic_loss_local_deposit_energy ? d_loss_deposit_energy.data() : nullptr,
        d_uv_dose_plane.data(),grid.Ng,grid.Ny,grid.Nz,n_angle,grid.dg,
        grid.dy,grid.dz,phys.density,phys.trapezoidal_yz,
        phys.t_weighted_sipg_penalty,phys.strict_t_noflux_boundary);
    CUDA_CHECK(cudaGetLastError());
    std::vector<double> h(static_cast<size_t>(3*n_angle));
    d_uv_dose_plane.copyToHost(h.data(),h.size());
    double p=0.0,s=0.0;
    for(int a=0;a<n_angle;++a) {p+=h[a];s+=h[n_angle+a];}
    p*=grid.du*grid.dv;s*=grid.du*grid.dv;
    const double tolerance=1e-8*std::max(1.0,std::abs(total_idd));
    if (!std::isfinite(p) || !std::isfinite(s) ||
        std::abs(p-primary_idd)>tolerance ||
        std::abs(p+s-total_idd)>tolerance)
        throw std::runtime_error("UV plane integral does not match Eq.112+113 IDD");
    std::ostringstream name;
    name << "uv_dose_req" << std::fixed << std::setprecision(2) << requested_depth
         << "_x" << actual_depth << ".csv";
    std::ofstream out(name.str());
    if (!out) throw std::runtime_error("Cannot open UV dose output " + name.str());
    out << "u,v,primary_eq112,secondary_eq113,total_eq112_113\n";
    out << std::setprecision(17);
    for(int j=0;j<grid.Nmu;++j) for(int i=0;i<grid.Nom;++i) {
        const int a=j*grid.Nom+i;
        const double u=angleMeshNode(i+1,grid.Nom,grid.du);
        const double v=angleMeshNode(j+1,grid.Nmu,grid.dv);
        out << u << ',' << v << ',' << h[a] << ',' << h[n_angle+a]
            << ',' << h[2*n_angle+a] << '\n';
    }
    std::cout << "UV dose plane saved to " << name.str()
              << "; integrated primary=" << p << ", total=" << p+s << std::endl;
}

void BFPnSolver::saveSpotPlane(double requested_depth, double actual_depth) {
    if (phys.spot_prefix.empty()) return;

    std::vector<double> plane = computeSpotDosePlane();
    std::ostringstream name;
    name << phys.spot_prefix
         << "_req" << std::fixed << std::setprecision(2) << requested_depth
         << "_x" << std::fixed << std::setprecision(2) << actual_depth
         << ".txt";

    std::ofstream out(name.str());
    out << "# requested_x_cm " << requested_depth << "\n";
    out << "# actual_x_cm " << actual_depth << "\n";
    out << "# y_cm z_cm dose\n";
    int Ny1 = grid.Ny + 1;
    int Nz1 = grid.Nz + 1;
    for (int j = 0; j < Nz1; ++j) {
        double z = -0.5 * grid.Lz + j * grid.dz;
        for (int i = 0; i < Ny1; ++i) {
            double y = -0.5 * grid.Ly + i * grid.dy;
            out << y << " " << z << " " << plane[j * Ny1 + i] << "\n";
        }
        out << "\n";
    }
    std::cout << "Spot dose plane saved to " << name.str() << std::endl;
}

void BFPnSolver::saveSpotPlaneStreaming(double requested_depth, double actual_depth) {
    if (phys.spot_prefix.empty()) return;

    const size_t nyz = static_cast<size_t>(grid.Ny + 1) * (grid.Nz + 1);
    const size_t n_angle = static_cast<size_t>(grid.Nmu) * grid.Nom;
    const size_t per_energy = nyz * n_angle;
    const int energy_chunk = std::max(1, phys.streaming_energy_chunk);
    constexpr int block_size = 256;
    std::vector<double> h_total_plane(nyz, 0.0);
    std::vector<double> h_chunk;
    std::vector<double> h_plane(nyz);

    if (d_spot_plane.getSize() < nyz) {
        d_spot_plane.allocate(nyz);
    }

    for (int e0 = 0; e0 < grid.Ng; e0 += energy_chunk) {
        int ecount = std::min(energy_chunk, grid.Ng - e0);
        size_t chunk_size = static_cast<size_t>(ecount) * per_energy;
        size_t offset = static_cast<size_t>(e0) * per_energy;
        h_chunk.resize(chunk_size);

        readStore(stream_F_path, offset, h_chunk.data(), chunk_size);
        CUDA_CHECK(cudaMemcpy(d_stream_F.data(), h_chunk.data(),
                              chunk_size * sizeof(double), cudaMemcpyHostToDevice));
        readStore(stream_f_F_path, offset, h_chunk.data(), chunk_size);
        CUDA_CHECK(cudaMemcpy(d_stream_f_F.data(), h_chunk.data(),
                              chunk_size * sizeof(double), cudaMemcpyHostToDevice));

        if (phys.primary_only) {
            CUDA_CHECK(cudaMemset(d_stream_F1.data(), 0, chunk_size * sizeof(double)));
            CUDA_CHECK(cudaMemset(d_stream_f_F1.data(), 0, chunk_size * sizeof(double)));
        } else {
            readStore(stream_F1_path, offset, h_chunk.data(), chunk_size);
            CUDA_CHECK(cudaMemcpy(d_stream_F1.data(), h_chunk.data(),
                                  chunk_size * sizeof(double), cudaMemcpyHostToDevice));
            readStore(stream_f_F1_path, offset, h_chunk.data(), chunk_size);
            CUDA_CHECK(cudaMemcpy(d_stream_f_F1.data(), h_chunk.data(),
                                  chunk_size * sizeof(double), cudaMemcpyHostToDevice));
        }

        CUDA_CHECK(cudaMemset(d_spot_plane.data(), 0, nyz * sizeof(double)));
        int grid_size = static_cast<int>((nyz + block_size - 1) / block_size);
        spotDosePlaneKernel<<<grid_size, block_size>>>(
            d_stream_F.data(), d_stream_f_F.data(),
            d_stream_F1.data(), d_stream_f_F1.data(),
            d_primary_S_s.data() + e0,
            d_primary_sigma_c.data() + e0,
            d_S_s.data() + e0,
            d_sigma_c.data() + e0,
            d_en.data() + e0,
            d_spot_plane.data(),
            ecount, static_cast<int>(nyz), static_cast<int>(n_angle), grid.Ny, grid.Nz,
            grid.dg, grid.du, grid.dv,
            phys.density,
            phys.dose_catastrophic_loss,
            d_loss_dose_fraction.data() + e0,
            phys.catastrophic_loss_local_deposit_energy
                ? d_loss_deposit_energy.data() + e0 : nullptr
        );
        CUDA_CHECK(cudaGetLastError());
        d_spot_plane.copyToHost(h_plane.data(), h_plane.size());
        for (size_t i = 0; i < nyz; ++i) {
            h_total_plane[i] += h_plane[i];
        }
    }

    std::ostringstream name;
    name << phys.spot_prefix
         << "_req" << std::fixed << std::setprecision(2) << requested_depth
         << "_x" << std::fixed << std::setprecision(2) << actual_depth
         << ".txt";
    std::ofstream out(name.str());
    out << "# requested_x_cm " << requested_depth << "\n";
    out << "# actual_x_cm " << actual_depth << "\n";
    out << "# y_cm z_cm dose\n";
    int Ny1 = grid.Ny + 1;
    int Nz1 = grid.Nz + 1;
    for (int j = 0; j < Nz1; ++j) {
        double z = -0.5 * grid.Lz + j * grid.dz;
        for (int i = 0; i < Ny1; ++i) {
            double y = -0.5 * grid.Ly + i * grid.dy;
            out << y << " " << z << " " << h_total_plane[static_cast<size_t>(j) * Ny1 + i] << "\n";
        }
        out << "\n";
    }
    std::cout << "Spot dose plane saved to " << name.str() << std::endl;
}

double BFPnSolver::computeEnergyFluxStreaming(const std::string& F_path,
                                              const std::string& f_F_path) {
    const size_t nyz = static_cast<size_t>(grid.Ny + 1) * (grid.Nz + 1);
    const size_t n_angle = static_cast<size_t>(grid.Nmu) * grid.Nom;
    const size_t per_energy = nyz * n_angle;
    const int energy_chunk = std::max(1, phys.streaming_energy_chunk);
    constexpr int block_size = 256;

    double flux = 0.0;
    for (int e0 = 0; e0 < grid.Ng; e0 += energy_chunk) {
        int ecount = std::min(energy_chunk, grid.Ng - e0);
        size_t chunk_size = static_cast<size_t>(ecount) * per_energy;
        size_t offset = static_cast<size_t>(e0) * per_energy;
        std::vector<double> h_chunk(chunk_size);

        readStore(F_path, offset, h_chunk.data(), chunk_size);
        CUDA_CHECK(cudaMemcpy(d_stream_F.data(), h_chunk.data(),
                              chunk_size * sizeof(double), cudaMemcpyHostToDevice));
        readStore(f_F_path, offset, h_chunk.data(), chunk_size);
        CUDA_CHECK(cudaMemcpy(d_stream_f_F.data(), h_chunk.data(),
                              chunk_size * sizeof(double), cudaMemcpyHostToDevice));

        size_t num_blocks = (chunk_size + block_size * 2 - 1) / (block_size * 2);
        if (num_blocks > d_reduction_sums.getSize()) {
            throw std::runtime_error("Streaming energy flux reduction buffer is too small");
        }
        energyFluxKernel<<<static_cast<int>(num_blocks),
                           block_size,
                           block_size * sizeof(double)>>>(
            d_stream_F.data(), d_stream_f_F.data(),
            d_en.data() + e0,
            d_reduction_sums.data(),
            ecount, static_cast<int>(nyz), static_cast<int>(n_angle), grid.Ny, grid.Nz,
            grid.dg, grid.du, grid.dv, grid.dy, grid.dz,
            phys.trapezoidal_yz,
            chunk_size
        );
        CUDA_CHECK(cudaGetLastError());

        flux += reducePartialsToHost(num_blocks);
    }
    return flux;
}

double BFPnSolver::computeLateralEnergyFluxStreaming(
    const std::string& F_path, const std::string& f_F_path) {
    const size_t nyz = static_cast<size_t>(grid.Ny + 1) * (grid.Nz + 1);
    const size_t n_angle = static_cast<size_t>(grid.Nmu) * grid.Nom;
    const size_t per_energy = nyz * n_angle;
    const int energy_chunk = std::max(1, phys.streaming_energy_chunk);
    constexpr int block_size = 256;
    double boundary_flux = 0.0;
    for (int e0 = 0; e0 < grid.Ng; e0 += energy_chunk) {
        const int ecount = std::min(energy_chunk, grid.Ng - e0);
        const size_t chunk_size = static_cast<size_t>(ecount) * per_energy;
        const size_t offset = static_cast<size_t>(e0) * per_energy;
        std::vector<double> h_chunk(chunk_size);
        readStore(F_path, offset, h_chunk.data(), chunk_size);
        CUDA_CHECK(cudaMemcpy(d_stream_F.data(), h_chunk.data(),
                              chunk_size * sizeof(double), cudaMemcpyHostToDevice));
        readStore(f_F_path, offset, h_chunk.data(), chunk_size);
        CUDA_CHECK(cudaMemcpy(d_stream_f_F.data(), h_chunk.data(),
                              chunk_size * sizeof(double), cudaMemcpyHostToDevice));
        const size_t num_blocks = (chunk_size + block_size * 2 - 1) /
                                  (block_size * 2);
        if (num_blocks > d_reduction_sums.getSize()) {
            throw std::runtime_error("Lateral energy-flux reduction buffer is too small");
        }
        lateralEnergyFluxKernel<<<static_cast<int>(num_blocks), block_size,
                                  block_size * sizeof(double)>>>(
            d_stream_F.data(), d_stream_f_F.data(), d_en.data() + e0,
            d_reduction_sums.data(), ecount, static_cast<int>(nyz),
            static_cast<int>(n_angle), grid.Nmu, grid.Nom, grid.Ny, grid.Nz,
            grid.dg, grid.du, grid.dv, grid.dy, grid.dz, grid.Lu, grid.Lv,
            phys.trapezoidal_yz, chunk_size);
        CUDA_CHECK(cudaGetLastError());
        boundary_flux += reducePartialsToHost(num_blocks);
    }
    return boundary_flux;
}

double BFPnSolver::computeStrictEnergyComponentStreaming(
    const std::string& F_path, const std::string& f_F_path, int mode,
    bool is_secondary) {
    const size_t nyz = static_cast<size_t>(grid.Ny + 1) * (grid.Nz + 1);
    const size_t n_angle = static_cast<size_t>(grid.Nmu) * grid.Nom;
    const size_t n_per_E = nyz * n_angle;
    const size_t lane_chunk = alignedLaneChunk(
        static_cast<size_t>(std::max(1, phys.streaming_lane_chunk)), n_angle);
    const size_t max_lanes = std::min(lane_chunk, n_per_E);
    h_stream_lane.resize(static_cast<size_t>(grid.Ng) * max_lanes);
    h_stream_f_lane.resize(static_cast<size_t>(grid.Ng) * max_lanes);
    const int F_fd = getStoreFd(F_path);
    const int f_F_fd = getStoreFd(f_F_path);
    const double* energy_S_s = is_secondary ? d_S_s.data() : d_primary_S_s.data();
    const double* energy_sigma_c = is_secondary
        ? d_sigma_c.data() : d_primary_sigma_c.data();
    const double* energy_T_c = is_secondary ? d_T_c.data() : d_primary_T_c.data();
    constexpr int block_size = 256;
    double component = 0.0;
    for (size_t lane0 = 0; lane0 < n_per_E; lane0 += lane_chunk) {
        const int lanes = static_cast<int>(std::min(lane_chunk, n_per_E - lane0));
        const size_t chunk_size = static_cast<size_t>(grid.Ng) * lanes;
        for (int g = 0; g < grid.Ng; ++g) {
            const size_t src = static_cast<size_t>(g) * n_per_E + lane0;
            const size_t dst = static_cast<size_t>(g) * lanes;
            readStoreFd(F_fd, F_path, src, h_stream_lane.data() + dst, lanes);
            readStoreFd(f_F_fd, f_F_path, src, h_stream_f_lane.data() + dst, lanes);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_stream_F.data(), h_stream_lane.data(),
                                   chunk_size * sizeof(double), cudaMemcpyHostToDevice,
                                   stream_primary[0]));
        CUDA_CHECK(cudaMemcpyAsync(d_stream_f_F.data(), h_stream_f_lane.data(),
                                   chunk_size * sizeof(double), cudaMemcpyHostToDevice,
                                   stream_primary[0]));
        const size_t num_blocks = (chunk_size + block_size * 2 - 1) /
                                  (block_size * 2);
        strictEnergyComponentLaneKernel<<<static_cast<int>(num_blocks), block_size,
                                          block_size * sizeof(double), stream_primary[0]>>>(
            d_stream_F.data(), d_stream_f_F.data(), energy_S_s, energy_sigma_c,
            energy_T_c, d_en.data(), d_reduction_sums.data(), grid.Ng, lanes,
            static_cast<int>(lane0), static_cast<int>(nyz), static_cast<int>(n_angle),
            grid.Ny, grid.Nz, grid.dg, phys.density,
            grid.du * grid.dv * grid.dy * grid.dz, phys.trapezoidal_yz,
            phys.t_weighted_sipg_penalty, phys.strict_t_noflux_boundary, mode,
            d_loss_dose_fraction.data(),
            chunk_size);
        CUDA_CHECK(cudaGetLastError());
        component += reducePartialsToHost(num_blocks, stream_primary[0]);
    }
    return component;
}

std::vector<double> BFPnSolver::computeStrictEnergyComponentsStreaming(
    const std::string& F_path, const std::string& f_F_path, bool is_secondary) {
    const double full = computeStrictEnergyComponentStreaming(
        F_path, f_F_path, 0, is_secondary);
    const double no_t = computeStrictEnergyComponentStreaming(
        F_path, f_F_path, 1, is_secondary);
    const double loss = computeStrictEnergyComponentStreaming(
        F_path, f_F_path, 2, is_secondary);
    return {no_t - loss, full - no_t, loss, full};
}

double BFPnSolver::computeSecondarySourceEnergyStreaming() {
    const size_t nyz = static_cast<size_t>(grid.Ny + 1) * (grid.Nz + 1);
    const size_t n_angle = static_cast<size_t>(grid.Nmu) * grid.Nom;
    const size_t n_per_E = nyz * n_angle;
    const size_t lane_chunk = alignedLaneChunk(
        static_cast<size_t>(std::max(1, phys.streaming_lane_chunk)), n_angle);
    const size_t max_lanes = std::min(lane_chunk, n_per_E);
    const size_t max_chunk = static_cast<size_t>(grid.Ng) * max_lanes;
    h_stream_primary_lane.resize(max_chunk);
    h_stream_primary_f_lane.resize(max_chunk);
    const int F_fd = getStoreFd(stream_F_path);
    const int f_F_fd = getStoreFd(stream_f_F_path);
    constexpr int block_size = 256;
    constexpr int source_out_tile = 64;
    double source_energy = 0.0;
    for (size_t lane0 = 0; lane0 < n_per_E; lane0 += lane_chunk) {
        const int lanes = static_cast<int>(std::min(lane_chunk, n_per_E - lane0));
        const size_t chunk_size = static_cast<size_t>(grid.Ng) * lanes;
        for (int g = 0; g < grid.Ng; ++g) {
            const size_t src = static_cast<size_t>(g) * n_per_E + lane0;
            const size_t dst = static_cast<size_t>(g) * lanes;
            readStoreFd(F_fd, stream_F_path, src, h_stream_primary_lane.data() + dst, lanes);
            readStoreFd(f_F_fd, stream_f_F_path, src,
                        h_stream_primary_f_lane.data() + dst, lanes);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_stream_F1.data(), h_stream_primary_lane.data(),
                                   chunk_size * sizeof(double), cudaMemcpyHostToDevice,
                                   stream_primary[0]));
        CUDA_CHECK(cudaMemcpyAsync(d_stream_primary_f_F.data(),
                                   h_stream_primary_f_lane.data(),
                                   chunk_size * sizeof(double), cudaMemcpyHostToDevice,
                                   stream_primary[0]));
        CUDA_CHECK(cudaMemsetAsync(d_stream_primary_F.data(), 0,
                                   chunk_size * sizeof(double), stream_primary[0]));
        dim3 source_grid(
            static_cast<unsigned int>((lanes + block_size - 1) / block_size),
            static_cast<unsigned int>((grid.Ng + source_out_tile - 1) / source_out_tile));
        streamingSecondarySourceTiledEnergyKernel<source_out_tile><<<
            source_grid, block_size, 0, stream_primary[0]>>>(
                d_stream_F1.data(), d_stream_primary_f_F.data(), d_stream_primary_F.data(),
                nullptr, d_ker_e1.data(), d_ker_e2.data(), d_ker_v_col_ptr.data(),
                d_ker_v_in_idx.data(), d_ker_v_sparse_values.data(), d_ker_e_begin.data(),
                d_ker_e_end.data(), d_ker_e_ptr.data(), d_ker_e_in_idx.data(), d_ker_e_tile_ptr.data(), d_ker_e_tile_in_idx.data(), grid.Ng, grid.Ng, lanes, lane0,
                static_cast<int>(n_angle), grid.dg,
                phys.paper_strict || phys.secondary_source_q1_only,
                phys.legacy_secondary_source_dg);
        CUDA_CHECK(cudaGetLastError());
        const size_t num_blocks = (chunk_size + block_size * 2 - 1) /
                                  (block_size * 2);
        energyFluxKernel<<<static_cast<int>(num_blocks), block_size,
                           block_size * sizeof(double), stream_primary[0]>>>(
            d_stream_primary_F.data(), nullptr, d_en.data(), d_reduction_sums.data(),
            grid.Ng, static_cast<int>(nyz), static_cast<int>(n_angle), grid.Ny, grid.Nz,
            grid.dg, grid.du, grid.dv, grid.dy, grid.dz, phys.trapezoidal_yz,
            chunk_size);
        CUDA_CHECK(cudaGetLastError());
        source_energy += reducePartialsToHost(num_blocks, stream_primary[0]) / phys.density;
    }
    return source_energy;
}

double BFPnSolver::computeIntegratedDepthDoseStreaming() {
    const size_t nyz = static_cast<size_t>(grid.Ny + 1) * (grid.Nz + 1);
    const size_t n_angle = static_cast<size_t>(grid.Nmu) * grid.Nom;
    const size_t per_energy = nyz * n_angle;
    const int energy_chunk = std::max(1, phys.streaming_energy_chunk);
    constexpr int block_size = 256;

    double idd = 0.0;
    for (int e0 = 0; e0 < grid.Ng; e0 += energy_chunk) {
        int ecount = std::min(energy_chunk, grid.Ng - e0);
        size_t chunk_size = static_cast<size_t>(ecount) * per_energy;
        size_t offset = static_cast<size_t>(e0) * per_energy;
        std::vector<double> h_chunk(chunk_size);

        readStore(stream_F_path, offset, h_chunk.data(), chunk_size);
        CUDA_CHECK(cudaMemcpy(d_stream_F.data(),
                              h_chunk.data(),
                              chunk_size * sizeof(double),
                              cudaMemcpyHostToDevice));
        readStore(stream_f_F_path, offset, h_chunk.data(), chunk_size);
        CUDA_CHECK(cudaMemcpy(d_stream_f_F.data(),
                              h_chunk.data(),
                              chunk_size * sizeof(double),
                              cudaMemcpyHostToDevice));
        if (phys.primary_only) {
            CUDA_CHECK(cudaMemset(d_stream_F1.data(), 0, chunk_size * sizeof(double)));
            CUDA_CHECK(cudaMemset(d_stream_f_F1.data(), 0, chunk_size * sizeof(double)));
        } else {
            readStore(stream_F1_path, offset, h_chunk.data(), chunk_size);
            CUDA_CHECK(cudaMemcpy(d_stream_F1.data(),
                                  h_chunk.data(),
                                  chunk_size * sizeof(double),
                                  cudaMemcpyHostToDevice));
            readStore(stream_f_F1_path, offset, h_chunk.data(), chunk_size);
            CUDA_CHECK(cudaMemcpy(d_stream_f_F1.data(),
                                  h_chunk.data(),
                                  chunk_size * sizeof(double),
                                  cudaMemcpyHostToDevice));
        }

        size_t num_blocks = (chunk_size + block_size * 2 - 1) / (block_size * 2);
        if (num_blocks > d_reduction_sums.getSize()) {
            throw std::runtime_error("Streaming IDD reduction buffer is too small");
        }

        integratedDepthDoseKernel<<<static_cast<int>(num_blocks),
                                    block_size,
                                    block_size * sizeof(double)>>>(
            d_stream_F.data(), d_stream_f_F.data(),
            d_stream_F1.data(), d_stream_f_F1.data(),
            d_S_s.data() + e0, d_sigma_c.data() + e0, d_en.data() + e0,
            d_reduction_sums.data(),
            ecount, static_cast<int>(nyz), static_cast<int>(n_angle),
            grid.Ny, grid.Nz,
            grid.dg, grid.du, grid.dv, grid.dy, grid.dz,
            phys.density,
            phys.trapezoidal_yz,
            phys.dose_catastrophic_loss,
            phys.secondary_dose_scale,
            phys.secondary_loss_dose_scale,
            d_loss_dose_fraction.data() + e0,
            phys.catastrophic_loss_local_deposit_energy
                ? d_loss_deposit_energy.data() + e0 : nullptr,
            chunk_size
        );
        CUDA_CHECK(cudaGetLastError());

        idd += reducePartialsToHost(num_blocks);
    }

    return idd;
}

double BFPnSolver::computeLocalStoppingDoseStreaming(
    const std::string& F_path, const std::string& f_F_path) {
    // Independent of Eq. (24): this is the local continuous-loss score
    // int S(E) psi(E) dE dOmega dy dz, with the same DG state and S faces.
    const size_t nyz = static_cast<size_t>(grid.Ny + 1) * (grid.Nz + 1);
    const size_t n_angle = static_cast<size_t>(grid.Nmu) * grid.Nom;
    const size_t per_energy = nyz * n_angle;
    const int energy_chunk = std::max(1, phys.streaming_energy_chunk);
    constexpr int block_size = 256;

    double dose = 0.0;
    std::vector<double> h_chunk;
    for (int e0 = 0; e0 < grid.Ng; e0 += energy_chunk) {
        const int ecount = std::min(energy_chunk, grid.Ng - e0);
        const size_t chunk_size = static_cast<size_t>(ecount) * per_energy;
        const size_t offset = static_cast<size_t>(e0) * per_energy;
        h_chunk.resize(chunk_size);
        readStore(F_path, offset, h_chunk.data(), chunk_size);
        CUDA_CHECK(cudaMemcpy(d_stream_F.data(), h_chunk.data(),
                              chunk_size * sizeof(double), cudaMemcpyHostToDevice));
        readStore(f_F_path, offset, h_chunk.data(), chunk_size);
        CUDA_CHECK(cudaMemcpy(d_stream_f_F.data(), h_chunk.data(),
                              chunk_size * sizeof(double), cudaMemcpyHostToDevice));
        const size_t num_blocks = (chunk_size + block_size * 2 - 1) /
                                  (block_size * 2);
        if (num_blocks > d_reduction_sums.getSize()) {
            throw std::runtime_error("Local stopping IDD reduction buffer is too small");
        }
        pairDepthDoseLaneKernel<<<static_cast<int>(num_blocks), block_size,
                                   block_size * sizeof(double)>>>(
            d_stream_F.data(), d_stream_f_F.data(),
            d_primary_S_s.data() + e0, d_primary_sigma_c.data() + e0,
            d_en.data() + e0,
            d_reduction_sums.data(),
            ecount, static_cast<int>(per_energy), 0,
            static_cast<int>(nyz), static_cast<int>(n_angle), grid.Ny, grid.Nz,
            grid.dg, phys.density, grid.du * grid.dv * grid.dy * grid.dz,
            phys.trapezoidal_yz, false,
            d_loss_dose_fraction.data() + e0, nullptr, chunk_size);
        CUDA_CHECK(cudaGetLastError());
        dose += reducePartialsToHost(num_blocks);
    }
    return dose;
}

std::vector<double> BFPnSolver::computeEnergySummaryStreaming(
    const std::string& F_path,
    const std::string& f_F_path) {
    const size_t nyz = static_cast<size_t>(grid.Ny + 1) * (grid.Nz + 1);
    const size_t n_angle = static_cast<size_t>(grid.Nmu) * grid.Nom;
    const size_t n_per_E = nyz * n_angle;
    const int energy_chunk = std::max(1, phys.streaming_energy_chunk);
    const size_t max_chunk_size = static_cast<size_t>(std::min(energy_chunk, grid.Ng)) * n_per_E;
    h_stream_chunk.resize(max_chunk_size);
    h_stream_f_lane.resize(max_chunk_size);

    double m0 = 0.0;
    double m1 = 0.0;
    double m2 = 0.0;
    const double h = grid.dg;
    const double h2 = h * h;
    const double h3 = h2 * h;
    const double quadrature = grid.du * grid.dv * grid.dy * grid.dz;
    for (int e0 = 0; e0 < grid.Ng; e0 += energy_chunk) {
        int ecount = std::min(energy_chunk, grid.Ng - e0);
        size_t chunk_size = static_cast<size_t>(ecount) * n_per_E;
        size_t offset = static_cast<size_t>(e0) * n_per_E;
        readStore(F_path, offset, h_stream_chunk.data(), chunk_size);
        readStore(f_F_path, offset, h_stream_f_lane.data(), chunk_size);
        const double* F_chunk = h_stream_chunk.data();
        const double* f_chunk = h_stream_f_lane.data();

        for (int eg = 0; eg < ecount; ++eg) {
            const int g = e0 + eg;
            const double E_mid = (g + 0.5) * h + grid.energy_min;
            const double F_m0 = h;
            const double F_m1 = E_mid * h;
            const double F_m2 = E_mid * E_mid * h + h3 / 12.0;
            const double f_m1 = h2 / 6.0;
            const double f_m2 = E_mid * h2 / 3.0;
            const size_t group_base = static_cast<size_t>(eg) * n_per_E;
            for (size_t lane = 0; lane < n_per_E; ++lane) {
                const size_t spatial = (lane / n_angle) % nyz;
                const int iy = static_cast<int>(spatial % (grid.Ny + 1));
                const int iz = static_cast<int>(spatial / (grid.Ny + 1));
                double yz_weight = 1.0;
                if (phys.trapezoidal_yz) {
                    if (iy == 0 || iy == grid.Ny) yz_weight *= 0.5;
                    if (iz == 0 || iz == grid.Nz) yz_weight *= 0.5;
                }
                const double weight = yz_weight * quadrature;
                const double F = F_chunk[group_base + lane];
                const double f = f_chunk[group_base + lane];
                m0 += weight * F * F_m0;
                m1 += weight * (F * F_m1 + f * f_m1);
                m2 += weight * (F * F_m2 + f * f_m2);
            }
        }
    }

    double mean = 0.0;
    double var = 0.0;
    if (m0 > Numerics::EPSILON) {
        mean = m1 / m0;
        var = std::max(0.0, m2 / m0 - mean * mean);
    }
    return {m0, mean, var};
}

std::vector<double> BFPnSolver::computePsiHistoryIntegralStreaming(
    const std::string& F_path, const std::string& f_F_path) const {
    const size_t nyz = static_cast<size_t>(grid.Ny + 1) * (grid.Nz + 1);
    const size_t n_angle = static_cast<size_t>(grid.Nmu) * grid.Nom;
    const size_t n_per_energy = nyz * n_angle;
    const int energy_chunk = std::max(1, phys.streaming_energy_chunk);
    const size_t max_count = static_cast<size_t>(std::min(energy_chunk, grid.Ng)) * n_per_energy;
    std::vector<double> F_chunk(max_count);
    std::vector<double> f_chunk(max_count);
    std::vector<double> result(static_cast<size_t>(2) * grid.Ng, 0.0);
    const double quadrature = grid.du * grid.dv * grid.dy * grid.dz;

    for (int e0 = 0; e0 < grid.Ng; e0 += energy_chunk) {
        const int count = std::min(energy_chunk, grid.Ng - e0);
        const size_t values = static_cast<size_t>(count) * n_per_energy;
        const size_t offset = static_cast<size_t>(e0) * n_per_energy;
        readStore(F_path, offset, F_chunk.data(), values);
        readStore(f_F_path, offset, f_chunk.data(), values);
        for (int local_g = 0; local_g < count; ++local_g) {
            const size_t base = static_cast<size_t>(local_g) * n_per_energy;
            double psi1 = 0.0;
            double psi2 = 0.0;
            for (size_t lane = 0; lane < n_per_energy; ++lane) {
                const size_t spatial = (lane / n_angle) % nyz;
                const int iy = static_cast<int>(spatial % (grid.Ny + 1));
                const int iz = static_cast<int>(spatial / (grid.Ny + 1));
                double yz_weight = 1.0;
                if (phys.trapezoidal_yz) {
                    if (iy == 0 || iy == grid.Ny) yz_weight *= 0.5;
                    if (iz == 0 || iz == grid.Nz) yz_weight *= 0.5;
                }
                const double weight = yz_weight * quadrature;
                psi1 += weight * F_chunk[base + lane];
                psi2 += weight * f_chunk[base + lane];
            }
            const int g = e0 + local_g;
            result[g] = psi1;
            result[grid.Ng + g] = psi2;
        }
    }
    return result;
}

std::vector<double> BFPnSolver::computeEq10aTermIntegralStreaming(
    const std::string& F_path, const std::string& f_F_path) {
    if (!phys.streaming_full) {
        throw std::runtime_error("Eq. (10a) term history currently requires --streaming-full");
    }
    const size_t nyz = static_cast<size_t>(grid.Ny + 1) * (grid.Nz + 1);
    const size_t n_angle = static_cast<size_t>(grid.Nmu) * grid.Nom;
    const size_t lanes = nyz * n_angle;
    const int energy_chunk = std::max(1, phys.streaming_energy_chunk);
    constexpr int block_size = 256;
    const int lane_blocks = static_cast<int>((lanes + block_size - 1) / block_size);
    const double quadrature = grid.du * grid.dv * grid.dy * grid.dz;
    std::vector<double> result(static_cast<size_t>(8) * grid.Ng, 0.0);
    std::vector<double> host_F;
    std::vector<double> host_f;
    std::vector<double> partials;

    for (int e0 = 0; e0 < grid.Ng; e0 += energy_chunk) {
        const int count = std::min(energy_chunk, grid.Ng - e0);
        const size_t halo_values = static_cast<size_t>(count + 2) * lanes;
        host_F.assign(halo_values, 0.0);
        host_f.assign(halo_values, 0.0);
        const size_t data_values = static_cast<size_t>(count) * lanes;
        readStore(F_path, static_cast<size_t>(e0) * lanes, host_F.data() + lanes, data_values);
        readStore(f_F_path, static_cast<size_t>(e0) * lanes, host_f.data() + lanes, data_values);
        if (e0 > 0) {
            readStore(F_path, static_cast<size_t>(e0 - 1) * lanes, host_F.data(), lanes);
            readStore(f_F_path, static_cast<size_t>(e0 - 1) * lanes, host_f.data(), lanes);
        }
        if (e0 + count < grid.Ng) {
            readStore(F_path, static_cast<size_t>(e0 + count) * lanes,
                      host_F.data() + static_cast<size_t>(count + 1) * lanes, lanes);
            readStore(f_F_path, static_cast<size_t>(e0 + count) * lanes,
                      host_f.data() + static_cast<size_t>(count + 1) * lanes, lanes);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_eq10a_state_F.data(), host_F.data(),
                                   halo_values * sizeof(double), cudaMemcpyHostToDevice,
                                   stream_primary[0]));
        CUDA_CHECK(cudaMemcpyAsync(d_eq10a_state_f.data(), host_f.data(),
                                   halo_values * sizeof(double), cudaMemcpyHostToDevice,
                                   stream_primary[0]));
        eq10aTermPartialKernel<<<dim3(lane_blocks, count), block_size,
                                  static_cast<size_t>(8 * block_size) * sizeof(double),
                                  stream_primary[0]>>>(
            d_eq10a_state_F.data(), d_eq10a_state_f.data(),
            d_primary_S_s.data(), d_primary_sigma_c.data(), d_primary_T_c.data(),
            d_sig_trg.data(),
            d_eq10a_term_partials.data(), e0, count, grid.Ng,
            static_cast<int>(lanes), lane_blocks, static_cast<int>(nyz),
            static_cast<int>(n_angle), grid.Ny, grid.Nz, grid.Nom, grid.Nmu,
            grid.dg, grid.du, grid.dv, phys.density, quadrature,
            phys.trapezoidal_yz, phys.t_weighted_sipg_penalty,
            phys.strict_t_noflux_boundary);
        CUDA_CHECK(cudaGetLastError());
        partials.resize(static_cast<size_t>(count) * lane_blocks * 8);
        CUDA_CHECK(cudaMemcpyAsync(partials.data(), d_eq10a_term_partials.data(),
                                   partials.size() * sizeof(double), cudaMemcpyDeviceToHost,
                                   stream_primary[0]));
        CUDA_CHECK(cudaStreamSynchronize(stream_primary[0]));
        for (int local_g = 0; local_g < count; ++local_g) {
            const int global_g = e0 + local_g;
            for (int lane_block = 0; lane_block < lane_blocks; ++lane_block) {
                const size_t base = (static_cast<size_t>(local_g) * lane_blocks + lane_block) * 8;
                for (int value = 0; value < 8; ++value) {
                    const int term = value % 4;
                    const int component = value / 4;
                    result[(2 * term + component) * grid.Ng + global_g] +=
                        partials[base + value];
                }
            }
        }
    }
    return result;
}

void BFPnSolver::saveResults(const std::vector<double>& values, const std::string& filename) {
    std::ofstream out(filename);
    out << std::setprecision(17);
    out << "# x_cm value\n";
    for (size_t i = 0; i < values.size(); i++) {
        out << (i + 1) * grid.dt << " " << values[i] << "\n";
    }
}

void BFPnSolver::savePrimaryRangeoutIdd(const std::vector<double>& values) {
    std::vector<std::pair<double, double>> depth_values;
    depth_values.reserve(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        depth_values.emplace_back((i + 1) * grid.dt, values[i]);
    }
    savePrimaryRangeoutIdd(depth_values);
}

void BFPnSolver::savePrimaryRangeoutIdd(
    const std::vector<std::pair<double, double>>& values) {
    if (values.empty()) return;
    if (!(phys.primary_idd_rangeout_width > 0.0) ||
        !(phys.primary_idd_rangeout_beta >= 0.0) ||
        !std::isfinite(phys.primary_idd_rangeout_theta) ||
        !std::isfinite(phys.primary_idd_rangeout_width) ||
        !std::isfinite(phys.primary_idd_rangeout_beta) ||
        !std::isfinite(phys.primary_idd_rangeout_width_exponent)) {
        throw std::runtime_error("Invalid primary IDD range-out kernel parameters");
    }

    const double energy0 = std::max(phys.beam_energy, grid.energy_min + grid.dg);
    const int samples = std::max(4096, std::min(200000,
        static_cast<int>(std::ceil((energy0 - 0.1) * 800.0))));
    std::vector<double> energy(static_cast<size_t>(samples));
    std::vector<double> range(static_cast<size_t>(samples), 0.0);
    std::vector<double> variance(static_cast<size_t>(samples), 0.0);
    const double emin = 0.1;
    const double de = (energy0 - emin) / static_cast<double>(samples - 1);
    const double rho = std::max(phys.energy_density, Numerics::EPSILON);
    for (int i = 0; i < samples; ++i) {
        energy[static_cast<size_t>(i)] = emin + de * i;
    }
    auto inv_rho_s = [&](double E) {
        return 1.0 / (rho * stoppingMassAtEnergy(E, phys, grid));
    };
    auto var_integrand = [&](double E) {
        const double s = stoppingMassAtEnergy(E, phys, grid);
        const double t = stragglingMassAtEnergy(E, phys, grid);
        return t / (rho * rho * s * s * s);
    };
    double prev_inv = inv_rho_s(energy.front());
    double prev_var = var_integrand(energy.front());
    for (int i = 1; i < samples; ++i) {
        const double cur_inv = inv_rho_s(energy[static_cast<size_t>(i)]);
        const double cur_var = var_integrand(energy[static_cast<size_t>(i)]);
        range[static_cast<size_t>(i)] =
            range[static_cast<size_t>(i - 1)] + 0.5 * (prev_inv + cur_inv) * de;
        variance[static_cast<size_t>(i)] =
            variance[static_cast<size_t>(i - 1)] + 0.5 * (prev_var + cur_var) * de;
        prev_inv = cur_inv;
        prev_var = cur_var;
    }
    const double range0 = range.back();
    const double variance0 = std::max(variance.back(), 0.0);

    auto interp = [](const std::vector<double>& xs,
                     const std::vector<double>& ys,
                     double x) {
        if (x <= xs.front()) return ys.front();
        if (x >= xs.back()) return ys.back();
        auto hi = std::lower_bound(xs.begin(), xs.end(), x);
        const size_t idx = static_cast<size_t>(hi - xs.begin());
        const double x0 = xs[idx - 1];
        const double x1 = xs[idx];
        const double t = (x - x0) / std::max(x1 - x0, Numerics::EPSILON);
        return (1.0 - t) * ys[idx - 1] + t * ys[idx];
    };

    double dx = grid.dt;
    if (values.size() > 1) {
        dx = std::max(values[1].first - values[0].first, Numerics::EPSILON);
    }
    std::vector<double> corrected(values.size(), 0.0);
    const double theta = phys.primary_idd_rangeout_theta;
    const double width = phys.primary_idd_rangeout_width;
    const double beta = phys.primary_idd_rangeout_beta;
    const double exponent = std::max(0.0, std::min(
        1.0, phys.primary_idd_rangeout_width_exponent));

    for (size_t i = 0; i < values.size(); ++i) {
        const double value = std::max(values[i].second, 0.0);
        if (value == 0.0) continue;
        const double x = values[i].first;
        const double remaining_range = std::max(range0 - x, 0.0);
        const double remaining_energy = interp(range, energy, remaining_range);
        const double terminal_variance = std::max(
            interp(energy, variance, remaining_energy), 0.0);
        const double sigma_terminal = std::sqrt(terminal_variance);
        const double sigma_upstream = std::sqrt(
            std::max(variance0 - terminal_variance, 0.0));
        const double ratio = sigma_terminal > 0.0
                           ? remaining_range / sigma_terminal
                           : std::numeric_limits<double>::infinity();
        const double raw_z = (ratio - theta) / width;
        const double z = std::max(-80.0, std::min(80.0, raw_z));
        const double activation = 1.0 / (1.0 + std::exp(z));
        const double sigma = beta
                           * std::pow(std::max(sigma_upstream, 0.0), exponent)
                           * std::pow(std::max(sigma_terminal, 0.0),
                                      1.0 - exponent);
        if (activation <= 1.0e-10 || sigma < 0.25 * dx) {
            corrected[i] += value;
            continue;
        }
        const int radius = std::max(1, static_cast<int>(std::ceil(6.0 * sigma / dx)));
        std::vector<double> kernel(static_cast<size_t>(radius) + 1);
        double norm = 0.0;
        for (int j = 0; j <= radius; ++j) {
            const double offset = j * dx;
            const double weight = std::exp(-0.5 * (offset / sigma) * (offset / sigma));
            kernel[static_cast<size_t>(j)] = weight;
            norm += weight;
        }
        for (double& weight : kernel) weight /= norm;
        corrected[i] += (1.0 - activation) * value;
        const size_t end = std::min(values.size(), i + static_cast<size_t>(radius) + 1);
        for (size_t j = i; j < end; ++j) {
            corrected[j] += activation * value * kernel[j - i];
        }
    }

    std::ofstream out("idd_rangeout_output.txt");
    out << std::setprecision(17);
    out << "# x_cm value\n";
    out << "# experimental_primary_idd_rangeout_kernel theta=" << theta
        << " width=" << width
        << " beta=" << beta
        << " width_exponent=" << exponent
        << " range_cm=" << range0
        << " sigma_total_cm=" << std::sqrt(variance0)
        << "\n";
    for (size_t i = 0; i < values.size(); ++i) {
        out << values[i].first << " " << corrected[i] << "\n";
    }
}

void BFPnSolver::saveEnergyMoments(const std::vector<double>& values,
                                   const std::string& filename) {
    std::ofstream out(filename);
    out << std::setprecision(17);
    out << "# step x_cm g psi1_integral psi2_integral\n";
    const size_t per_step = static_cast<size_t>(grid.Ng) * 2;
    if (per_step == 0) return;
    const size_t steps = values.size() / per_step;
    for (size_t step = 0; step < steps; ++step) {
        double x = (step + 1) * grid.dt;
        size_t base = step * per_step;
        for (int g = 0; g < grid.Ng; ++g) {
            out << (step + 1) << " "
                << x << " "
                << g << " "
                << values[base + static_cast<size_t>(2 * g)] << " "
                << values[base + static_cast<size_t>(2 * g + 1)] << "\n";
        }
    }
}

void BFPnSolver::saveEnergySummary(
    const std::vector<std::pair<double, std::vector<double>>>& values,
    const std::string& filename) {
    std::ofstream out(filename);
    out << std::setprecision(17);
    out << "# x_cm "
        << "primary_mass primary_mean_E primary_var_E "
        << "secondary_mass secondary_mean_E secondary_var_E "
        << "total_mass total_mean_E total_var_E\n";
    for (const auto& item : values) {
        const auto& v = item.second;
        if (v.size() < 9) continue;
        out << item.first;
        for (double x : v) out << " " << x;
        out << "\n";
    }
}

void BFPnSolver::saveEnergyFlux(
    const std::vector<std::pair<double, std::vector<double>>>& values,
    const std::string& filename) {
    std::ofstream out(filename);
    out << std::setprecision(17);
    out << "# x_cm primary_energy_flux secondary_energy_flux total_energy_flux\n";
    for (const auto& item : values) {
        const auto& v = item.second;
        if (v.size() != 3) continue;
        out << item.first << " " << v[0] << " " << v[1] << " " << v[2] << "\n";
    }
}

void BFPnSolver::saveEnergyComponents(
    const std::vector<std::pair<double, std::vector<double>>>& values,
    const std::string& filename) {
    std::ofstream out(filename);
    out << std::setprecision(17);
    out << "# x_cm primary_stopping primary_straggling primary_loss "
        << "secondary_stopping secondary_straggling secondary_loss "
        << "secondary_source_energy total_eq24_operator\n";
    for (const auto& item : values) {
        const auto& v = item.second;
        if (v.size() != 8) continue;
        out << item.first;
        for (double value : v) out << " " << value;
        out << "\n";
    }
}

void BFPnSolver::saveDepthResults(const std::vector<std::pair<double, double>>& values,
                                  const std::string& filename) {
    std::ofstream out(filename);
    out << std::setprecision(17);
    out << "# x_cm value\n";
    for (const auto& item : values) {
        out << item.first << " " << item.second << "\n";
    }
}
