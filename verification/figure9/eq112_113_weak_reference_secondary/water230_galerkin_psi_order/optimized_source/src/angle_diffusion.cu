#include "angle_diffusion.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

struct SineGalerkinGpuData {
    double* matrix = nullptr;
    double* delta = nullptr;
    int dims[4] = {};
    size_t offsets[4] = {};
    int ng = 0;
    int n = 0;
    ~SineGalerkinGpuData() {
        if (matrix) cudaFree(matrix);
        if (delta) cudaFree(delta);
    }
};

namespace {

void cudaCheck(cudaError_t error, const char* expression, const char* file, int line) {
    if (error == cudaSuccess) return;
    throw std::runtime_error(
        std::string("CUDA error at ") + file + ":" + std::to_string(line) +
        " for " + expression + ": " + cudaGetErrorString(error));
}

#define FM_CUDA_CHECK(call) cudaCheck((call), #call, __FILE__, __LINE__)

constexpr int kStencilWidth = 3;
constexpr int kStencilEntries = 9;
constexpr double kBreakdownTolerance = 1.0e-30;
std::unordered_map<std::string, std::weak_ptr<SineGalerkinGpuData>> sine_cache;

std::shared_ptr<SineGalerkinGpuData> loadSineGalerkinData(int n) {
    const char* path = std::getenv("BFPN_FULL_METRIC_SINE_ANGLE_FILE");
    if (!path || !*path) {
        throw std::runtime_error("BFPN_FULL_METRIC_SINE_ANGLE_FILE is required");
    }
    const std::string key(path);
    if (auto existing = sine_cache[key].lock()) {
        if (existing->n != n) throw std::runtime_error("sine Galerkin grid mismatch");
        return existing;
    }
    std::ifstream input(key, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open sine Galerkin operator: " + key);
    int32_t header[2] = {};
    input.read(reinterpret_cast<char*>(header), sizeof(header));
    if (!input || header[0] != n || header[1] <= 0) {
        throw std::runtime_error("invalid sine Galerkin operator header");
    }
    auto data = std::make_shared<SineGalerkinGpuData>();
    data->n=n; data->ng=header[1];
    input.read(reinterpret_cast<char*>(data->dims), sizeof(data->dims));
    size_t count=0;
    for(int k=0;k<4;++k) {
        const size_t d=data->dims[k]; data->offsets[k]=count;
        count += 2*d*d+data->ng*d;
    }
    std::vector<double> host(count);
    input.read(reinterpret_cast<char*>(host.data()), count*sizeof(double));
    if (!input) throw std::runtime_error("truncated parity Galerkin operator");
    FM_CUDA_CHECK(cudaMalloc(&data->matrix,count*sizeof(double)));
    FM_CUDA_CHECK(cudaMemcpy(data->matrix,host.data(),count*sizeof(double),cudaMemcpyHostToDevice));
    sine_cache[key] = data;
    std::fprintf(stderr, "FULL_METRIC_SINE_GALERKIN loaded grid=%dx%d spectral_bytes=%zu\n", n, n, count*sizeof(double));
    return data;
}

int nextPowerOfTwo(int value) {
    int result = 32;
    while (result < value) result <<= 1;
    return result;
}

std::array<double, 4> q1GradientU(double eta, double du) {
    return {
        -(1.0 - eta) / (2.0 * du),
        +(1.0 - eta) / (2.0 * du),
        -(1.0 + eta) / (2.0 * du),
        +(1.0 + eta) / (2.0 * du),
    };
}

std::array<double, 4> q1GradientV(double xi, double dv) {
    return {
        -(1.0 - xi) / (2.0 * dv),
        -(1.0 + xi) / (2.0 * dv),
        +(1.0 - xi) / (2.0 * dv),
        +(1.0 + xi) / (2.0 * dv),
    };
}

__device__ double warpSum(double value) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ double blockSum(double value, double* warp_sums) {
    const int lane = threadIdx.x & (warpSize - 1);
    const int warp = threadIdx.x / warpSize;
    value = warpSum(value);
    if (lane == 0) warp_sums[warp] = value;
    __syncthreads();

    double total = 0.0;
    if (warp == 0) {
        const int warp_count = (blockDim.x + warpSize - 1) / warpSize;
        total = lane < warp_count ? warp_sums[lane] : 0.0;
        total = warpSum(total);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    return warp_sums[0];
}

__device__ double applyDg(
    const double* values,
    const double* stencil,
    int angle,
    int nom,
    int nmu) {
    const int i = angle % nom;
    const int j = angle / nom;
    double result = 0.0;
    for (int dj = -1; dj <= 1; ++dj) {
        const int other_j = j + dj;
        if (other_j < 0 || other_j >= nmu) continue;
        for (int di = -1; di <= 1; ++di) {
            const int other_i = i + di;
            if (other_i < 0 || other_i >= nom) continue;
            const int slot = (dj + 1) * kStencilWidth + (di + 1);
            result += stencil[angle * kStencilEntries + slot] *
                      values[other_j * nom + other_i];
        }
    }
    return result;
}

// Orthonormal reflection basis: each canonical node represents a pair,
// except the symmetric central node. All four parity sectors are retained.
__global__ void parityFoldKernel(const double* full, double* folded, int n, int nyz, int batch) {
    size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    const int m=n*n,h=n/2;
    if(i>=static_cast<size_t>(batch)*nyz*m) return;
    const int plane=i/m, local=i%m;
    int k=0, offset=0, d=0, nu=0,nv=0;
    for(;k<4;++k) {
        nu=h+(k/2==0); nv=h+(k%2==0); d=nu*nv;
        if(local<offset+d) break;
        offset+=d;
    }
    const int j=local-offset,u=j/nv,v=j%nv;
    const double su=k/2==0?1.:-1., sv=k%2==0?1.:-1.;
    double value=full[static_cast<size_t>(plane)*m+u*n+v];
    if(u!=h) value+=su*full[static_cast<size_t>(plane)*m+(n-1-u)*n+v];
    if(v!=h) {
        value+=sv*full[static_cast<size_t>(plane)*m+u*n+n-1-v];
        if(u!=h) value+=su*sv*full[static_cast<size_t>(plane)*m+(n-1-u)*n+n-1-v];
    }
    const double weight=(u==h?1.:0.7071067811865475244)*(v==h?1.:0.7071067811865475244);
    const int energy=plane/nyz,yz=plane%nyz;
    folded[static_cast<size_t>(offset)*batch*nyz+(energy*nyz+yz)*d+j]=weight*value;
}

__global__ void parityUnfoldKernel(const double* folded,double* full,int n,int nyz,int batch) {
    size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    const int m=n*n,h=n/2;
    if(i>=static_cast<size_t>(batch)*nyz*m) return;
    const int plane=i/m,node=i%m,u=node/n,v=node%n;
    const int cu=min(u,n-1-u),cv=min(v,n-1-v);
    double value=0.;int offset=0;
    for(int k=0;k<4;++k) {
        const int nu=h+(k/2==0),nv=h+(k%2==0),d=nu*nv;
        if(cu<nu && cv<nv) {
            double sign=(u>h && k/2==1?-1.:1.)*(v>h && k%2==1?-1.:1.);
            value+=sign*folded[static_cast<size_t>(offset)*batch*nyz+plane*d+cu*nv+cv];
        }
        offset+=d;
    }
    full[i]=value*(u==h?1.:0.7071067811865475244)*(v==h?1.:0.7071067811865475244);
}

__global__ void spectralDecayKernel(double* x, const double* decay, int m, int nyz, size_t count) {
    size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count) x[i] *= decay[(i/(m*nyz))*m+i%m];
}

__global__ void sineGalerkinAngularStepKernel(
    double* state,
    const double* matrix,
    const double* delta,
    const double* sqrt_q,
    int nangle,
    int nyz,
    double h2) {
    const int plane = blockIdx.x;
    const int row = threadIdx.x;
    const int energy = plane / nyz;
    const long long base = static_cast<long long>(plane) * nangle;
    extern __shared__ double input[];
    if (row < nangle) {
        input[row] = state[base + row];
    } else {
        input[row] = 0.0;
    }
    __syncthreads();
    if (row < nangle) {
        double result = 0.0;
        const double* plane_matrix =
            matrix + static_cast<long long>(energy) * nangle * nangle;
        for (int col = 0; col < nangle; ++col) {
            result += plane_matrix[col * nangle + row] * input[col];
        }
        state[base + row] = result;
    }
}

__global__ void fullMetricCnPcgKernel(
    double* state,
    const double* sigma_tr,
    const double* dg_stencil,
    const double* sqrt_q,
    const double* weight,
    int nom,
    int nmu,
    int nyz,
    int plane_count,
    double dt,
    double density,
    int max_iterations,
    double relative_tolerance,
    int* failure_flag) {
    const int plane = blockIdx.x;
    if (plane >= plane_count) return;

    const int angle = threadIdx.x;
    const int n_angle = nom * nmu;
    const int energy = plane / nyz;
    const long long base = static_cast<long long>(plane) * n_angle;
    const double kappa = 0.25 * dt * density * sigma_tr[energy];

    extern __shared__ double storage[];
    double* x = storage;
    double* residual = x + blockDim.x;
    double* preconditioned = residual + blockDim.x;
    double* direction = preconditioned + blockDim.x;
    double* matrix_direction = direction + blockDim.x;
    __shared__ double warp_sums[32];
    __shared__ double rho;
    __shared__ double rhs_norm2;
    __shared__ double alpha;
    __shared__ double beta;
    __shared__ int done;

    if (angle < n_angle) {
        x[angle] = sqrt_q[angle] * state[base + angle];
    } else {
        x[angle] = 0.0;
    }
    residual[angle] = 0.0;
    preconditioned[angle] = 0.0;
    direction[angle] = 0.0;
    matrix_direction[angle] = 0.0;
    __syncthreads();

    double rhs = 0.0;
    if (angle < n_angle) {
        const double dg_x = applyDg(x, dg_stencil, angle, nom, nmu);
        rhs = weight[angle] * x[angle] + kappa * dg_x;
        residual[angle] = 2.0 * kappa * dg_x;
        const double diagonal = weight[angle] -
                                kappa * dg_stencil[angle * kStencilEntries + 4];
        preconditioned[angle] = residual[angle] / diagonal;
        direction[angle] = preconditioned[angle];
    }

    const double initial_rho = blockSum(
        angle < n_angle ? residual[angle] * preconditioned[angle] : 0.0,
        warp_sums);
    const double initial_residual_norm2 = blockSum(
        angle < n_angle ? residual[angle] * residual[angle] : 0.0,
        warp_sums);
    const double initial_rhs_norm2 = blockSum(
        angle < n_angle ? rhs * rhs : 0.0,
        warp_sums);
    if (threadIdx.x == 0) {
        rho = initial_rho;
        rhs_norm2 = initial_rhs_norm2;
        done = sqrt(fmax(initial_residual_norm2, 0.0)) <=
               relative_tolerance * fmax(sqrt(initial_rhs_norm2), 1.0e-30);
    }
    __syncthreads();

    for (int iteration = 0; iteration < max_iterations && !done; ++iteration) {
        if (angle < n_angle) {
            const double dg_p = applyDg(direction, dg_stencil, angle, nom, nmu);
            matrix_direction[angle] = weight[angle] * direction[angle] - kappa * dg_p;
        }
        __syncthreads();

        const double denominator = blockSum(
            angle < n_angle ? direction[angle] * matrix_direction[angle] : 0.0,
            warp_sums);
        if (threadIdx.x == 0) {
            if (!(denominator > kBreakdownTolerance) || !isfinite(denominator)) {
                atomicExch(failure_flag, 1);
                done = 1;
                alpha = 0.0;
            } else {
                alpha = rho / denominator;
            }
        }
        __syncthreads();
        if (done) break;

        if (angle < n_angle) {
            x[angle] += alpha * direction[angle];
            residual[angle] -= alpha * matrix_direction[angle];
        }
        const double residual_norm2 = blockSum(
            angle < n_angle ? residual[angle] * residual[angle] : 0.0,
            warp_sums);
        if (threadIdx.x == 0) {
            done = sqrt(fmax(residual_norm2, 0.0)) <=
                   relative_tolerance * fmax(sqrt(rhs_norm2), 1.0e-30);
        }
        __syncthreads();
        if (done) break;

        if (angle < n_angle) {
            const double diagonal = weight[angle] -
                                    kappa * dg_stencil[angle * kStencilEntries + 4];
            preconditioned[angle] = residual[angle] / diagonal;
        }
        const double new_rho = blockSum(
            angle < n_angle ? residual[angle] * preconditioned[angle] : 0.0,
            warp_sums);
        if (threadIdx.x == 0) {
            beta = new_rho / rho;
            rho = new_rho;
        }
        __syncthreads();
        if (angle < n_angle) {
            direction[angle] = preconditioned[angle] + beta * direction[angle];
        }
        __syncthreads();

        if (iteration + 1 == max_iterations && threadIdx.x == 0) {
            atomicExch(failure_flag, 2);
        }
    }

    if (angle < n_angle) {
        state[base + angle] = x[angle] / sqrt_q[angle];
    }
}

__global__ void integratedAngularEnergyMomentKernel(
    const double* F,
    const double* f_F,
    const double* sigma_tr,
    const double* energy_faces,
    const double* dg_stencil,
    const double* sqrt_q,
    double* result,
    int nom,
    int nmu,
    int nyz,
    int Ny,
    int Nz,
    double dg,
    double du,
    double dv,
    double dy,
    double dz,
    double density,
    bool trapezoidal_yz) {
    const int plane = blockIdx.x;
    const int angle = threadIdx.x;
    const int n_angle = nom * nmu;
    const int energy = plane / nyz;
    const int spatial = plane % nyz;
    const long long base = static_cast<long long>(plane) * n_angle;

    extern __shared__ double storage[];
    double* chi1 = storage;
    double* chi2 = chi1 + n_angle;
    __shared__ double warp_sums[32];

    for (int j=angle;j<n_angle;j+=blockDim.x) {
        chi1[j] = sqrt_q[j]*F[base+j];
        chi2[j] = sqrt_q[j]*f_F[base+j];
    }
    __syncthreads();

    double angular_rate = 0.0;
    for (int j=angle;j<n_angle;j+=blockDim.x) {
        const double diffusion1 = applyDg(chi1, dg_stencil, j, nom, nmu);
        const double diffusion2 = applyDg(chi2, dg_stencil, j, nom, nmu);
        const double coefficient = 0.5 * density * sigma_tr[energy];
        const double energy_mid = 0.5 * (energy_faces[energy] + energy_faces[energy + 1]);
        angular_rate += coefficient *
            (energy_mid * dg * diffusion1 + dg * dg * diffusion2 / 6.0);
    }
    const double plane_rate = blockSum(angular_rate, warp_sums);
    if (threadIdx.x == 0) {
        const int iy = spatial % (Ny + 1);
        const int iz = spatial / (Ny + 1);
        double yz_weight = 1.0;
        if (trapezoidal_yz) {
            if (iy == 0 || iy == Ny) yz_weight *= 0.5;
            if (iz == 0 || iz == Nz) yz_weight *= 0.5;
        }
        const double quadrature = du * dv * dy * dz;
        atomicAdd(result, -yz_weight * quadrature * plane_rate / density);
    }
}

}  // namespace

__constant__ ProjectedAngularDeviceGeometry
    projected_angular_geometry;

__device__ double projectedQDevice(int angle) {
    return projectedQ(
        angle,
        projected_angular_geometry.nom,
        projected_angular_geometry.nmu,
        projected_angular_geometry.du,
        projected_angular_geometry.dv);
}

void uploadProjectedAngularGeometry(int nom, int nmu, double du, double dv) {
    if (nom <= 0 || nmu <= 0 || du <= 0.0 || dv <= 0.0) {
        throw std::invalid_argument("invalid projected angular geometry");
    }
    const ProjectedAngularDeviceGeometry geometry{nom, nmu, du, dv};
    FM_CUDA_CHECK(cudaMemcpyToSymbol(
        projected_angular_geometry, &geometry, sizeof(geometry)));
}

FullMetricAngularGeometry assembleFullMetricAngularGeometry(
    int nmu, int nom, double du, double dv) {
    if (nmu <= 0 || nom <= 0 || du <= 0.0 || dv <= 0.0) {
        throw std::invalid_argument("invalid angular grid");
    }
    const int n_angle = nmu * nom;


    FullMetricAngularGeometry geometry;
    geometry.nmu = nmu;
    geometry.nom = nom;
    geometry.du = du;
    geometry.dv = dv;
    geometry.dg_stencil.assign(static_cast<size_t>(n_angle) * kStencilEntries, 0.0);
    geometry.sqrt_q.resize(n_angle);
    geometry.weight.resize(n_angle);

    const double u_min = -0.5 * (nom + 1) * du;
    const double v_min = -0.5 * (nmu + 1) * dv;
    const double gauss[2] = {-1.0 / std::sqrt(3.0), 1.0 / std::sqrt(3.0)};
    const int local_i[4] = {0, 1, 0, 1};
    const int local_j[4] = {0, 0, 1, 1};

    for (int j = 0; j < nmu; ++j) {
        const double v = v_min + (j + 1) * dv;
        for (int i = 0; i < nom; ++i) {
            const double u = u_min + (i + 1) * du;
            const double q = 1.0 + u * u + v * v;
            geometry.sqrt_q[j * nom + i] = std::sqrt(q);
            geometry.weight[j * nom + i] = 1.0 / (q * q);
        }
    }

    for (int cell_j = 0; cell_j <= nmu; ++cell_j) {
        for (int cell_i = 0; cell_i <= nom; ++cell_i) {
            double element[4][4] = {};
            for (double xi : gauss) {
                const auto grad_v = q1GradientV(xi, dv);
                for (double eta : gauss) {
                    const auto grad_u = q1GradientU(eta, du);
                    const double u = u_min + (cell_i + 0.5 * (xi + 1.0)) * du;
                    const double v = v_min + (cell_j + 0.5 * (eta + 1.0)) * dv;
                    const double q = 1.0 + u * u + v * v;
                    const double inv_sqrt_q = 1.0 / std::sqrt(q);
                    const double g11 = (1.0 + u * u) * inv_sqrt_q;
                    const double g12 = u * v * inv_sqrt_q;
                    const double g22 = (1.0 + v * v) * inv_sqrt_q;
                    const double det_jacobian = 0.25 * du * dv;
                    for (int a = 0; a < 4; ++a) {
                        for (int b = 0; b < 4; ++b) {
                            element[a][b] += det_jacobian * (
                                grad_u[a] * g11 * grad_u[b] +
                                grad_u[a] * g12 * grad_v[b] +
                                grad_v[a] * g12 * grad_u[b] +
                                grad_v[a] * g22 * grad_v[b]);
                        }
                    }
                }
            }

            for (int a = 0; a < 4; ++a) {
                const int node_i = cell_i + local_i[a];
                const int node_j = cell_j + local_j[a];
                if (node_i < 1 || node_i > nom || node_j < 1 || node_j > nmu) continue;
                const int row_i = node_i - 1;
                const int row_j = node_j - 1;
                const int row = row_j * nom + row_i;
                for (int b = 0; b < 4; ++b) {
                    const int other_i = cell_i + local_i[b];
                    const int other_j = cell_j + local_j[b];
                    if (other_i < 1 || other_i > nom ||
                        other_j < 1 || other_j > nmu) continue;
                    const int di = (other_i - 1) - row_i;
                    const int dj = (other_j - 1) - row_j;
                    const int slot = (dj + 1) * kStencilWidth + (di + 1);
                    geometry.dg_stencil[row * kStencilEntries + slot] +=
                        -element[a][b] / (du * dv);
                }
            }
        }
    }
    return geometry;
}

AngleDiffusionSolver::AngleDiffusionSolver(int nmu, int nom, cublasHandle_t handle)
    : Nmu(nmu),
      Nom(nom),
      n_angle(nmu * nom),
      threads_per_plane(std::min(1024, nextPowerOfTwo(n_angle))),
      max_iterations(200),
      relative_tolerance(1.0e-10),
      cached_du(0.0),
      cached_dv(0.0),
      cached_density(1.0),
      geometry_ready(false),
      d_dg_stencil(nullptr),
      d_sqrt_q(nullptr),
      d_weight(nullptr),
      d_failure(nullptr),
      d_energy_moment(nullptr) {
    spectral_handle = handle;
}

AngleDiffusionSolver::~AngleDiffusionSolver() {
    release();
}

void AngleDiffusionSolver::release() {
    if (spectral_scratch) cudaFree(spectral_scratch);
    spectral_scratch=nullptr;
    spectral_capacity=0;
    sine_galerkin_data.reset();
    if (d_dg_stencil) cudaFree(d_dg_stencil);
    if (d_sqrt_q) cudaFree(d_sqrt_q);
    if (d_weight) cudaFree(d_weight);
    if (d_failure) cudaFree(d_failure);
    if (d_energy_moment) cudaFree(d_energy_moment);
    d_dg_stencil = nullptr;
    d_sqrt_q = nullptr;
    d_weight = nullptr;
    d_failure = nullptr;
    d_energy_moment = nullptr;
    geometry_ready = false;
}

void AngleDiffusionSolver::setPcgParameters(
    int requested_max_iterations, double requested_relative_tolerance) {
    if (requested_max_iterations <= 0 || requested_relative_tolerance <= 0.0) {
        throw std::invalid_argument("invalid PCG parameters");
    }
    max_iterations = requested_max_iterations;
    relative_tolerance = requested_relative_tolerance;
}

int AngleDiffusionSolver::convergenceStatus(cudaStream_t stream) const {
    if (!d_failure) return 1;
    int status = 0;
    FM_CUDA_CHECK(cudaStreamSynchronize(stream));
    FM_CUDA_CHECK(cudaMemcpy(&status, d_failure, sizeof(int), cudaMemcpyDeviceToHost));
    return status;
}

void AngleDiffusionSolver::initializeDiffusionFactor(
    const double*, double du, double dv, double, double density) {
    release();
    uploadProjectedAngularGeometry(Nom, Nmu, du, dv);
    const auto geometry = assembleFullMetricAngularGeometry(Nmu, Nom, du, dv);
    cached_du = du;
    cached_dv = dv;
    cached_density = density;
    if (Nmu != Nom) {
        throw std::runtime_error("full-metric sine Galerkin requires square angular grid");
    }
    sine_galerkin_data = loadSineGalerkinData(Nmu);

    FM_CUDA_CHECK(cudaMalloc(&d_dg_stencil,
                             geometry.dg_stencil.size() * sizeof(double)));
    FM_CUDA_CHECK(cudaMalloc(&d_sqrt_q, geometry.sqrt_q.size() * sizeof(double)));
    FM_CUDA_CHECK(cudaMalloc(&d_weight, geometry.weight.size() * sizeof(double)));
    FM_CUDA_CHECK(cudaMalloc(&d_failure, sizeof(int)));
    FM_CUDA_CHECK(cudaMalloc(&d_energy_moment, sizeof(double)));
    FM_CUDA_CHECK(cudaMemcpy(d_dg_stencil, geometry.dg_stencil.data(),
                             geometry.dg_stencil.size() * sizeof(double),
                             cudaMemcpyHostToDevice));
    FM_CUDA_CHECK(cudaMemcpy(d_sqrt_q, geometry.sqrt_q.data(),
                             geometry.sqrt_q.size() * sizeof(double),
                             cudaMemcpyHostToDevice));
    FM_CUDA_CHECK(cudaMemcpy(d_weight, geometry.weight.data(),
                             geometry.weight.size() * sizeof(double),
                             cudaMemcpyHostToDevice));
    geometry_ready = true;
}

double AngleDiffusionSolver::computeIntegratedAngularEnergyMoment(
    const double* F,
    const double* f_F,
    const double* sigma_tr,
    const double* energy_faces,
    int nyz,
    int Ng,
    int Ny,
    int Nz,
    double dg,
    double dy,
    double dz,
    double density,
    bool trapezoidal_yz,
    cudaStream_t stream) {
    if (!geometry_ready) {
        throw std::runtime_error("initializeDiffusionFactor must be called first");
    }
    if (!F || !f_F || !sigma_tr || !energy_faces || !d_energy_moment ||
        nyz <= 0 || Ng <= 0 || Ny < 0 || Nz < 0 || dg <= 0.0 ||
        dy <= 0.0 || dz <= 0.0 || density <= 0.0) {
        throw std::invalid_argument("invalid angular energy-moment arguments");
    }
    FM_CUDA_CHECK(cudaMemsetAsync(d_energy_moment, 0, sizeof(double), stream));
    const int plane_count = Ng * nyz;
    const size_t shared_bytes =
        static_cast<size_t>(2) * n_angle * sizeof(double);
    integratedAngularEnergyMomentKernel<<<
        plane_count, threads_per_plane, shared_bytes, stream>>>(
        F, f_F, sigma_tr, energy_faces, d_dg_stencil, d_sqrt_q,
        d_energy_moment, Nom, Nmu, nyz, Ny, Nz, dg, cached_du, cached_dv,
        dy, dz, density, trapezoidal_yz);
    FM_CUDA_CHECK(cudaGetLastError());
    double value = 0.0;
    FM_CUDA_CHECK(cudaMemcpyAsync(
        &value, d_energy_moment, sizeof(double), cudaMemcpyDeviceToHost, stream));
    FM_CUDA_CHECK(cudaStreamSynchronize(stream));
    return value;
}

void AngleDiffusionSolver::solve(
    double* F, const double* sig_trg, int nyz, int Ng,
    double dt, double density, cudaStream_t stream) {
    solveEq19(F, sig_trg, nyz, Ng, dt, density, stream);
}

void AngleDiffusionSolver::solveEq19(
    double* F, const double* sig_trg, int nyz, int Ng,
    double dt, double density, cudaStream_t stream) {
    if (!geometry_ready) {
        throw std::runtime_error("initializeDiffusionFactor must be called first");
    }
    if (!F || !sig_trg || nyz <= 0 || Ng <= 0 || dt <= 0.0 || density <= 0.0) {
        throw std::invalid_argument("invalid full-metric angle solve arguments");
    }
    const int plane_count = Ng * nyz;
    const char* expected_dt = std::getenv("BFPN_FULL_METRIC_SINE_DT");
    const char* expected_density = std::getenv("BFPN_FULL_METRIC_SINE_DENSITY");
    if (!expected_dt || !expected_density)
        throw std::runtime_error("Full-metric sine operator dt and density must be configured");
    const double operator_dt = std::stod(expected_dt);
    const double operator_density = std::stod(expected_density);
    if (!sine_galerkin_data || sine_galerkin_data->ng != Ng ||
        !std::isfinite(operator_dt) || operator_dt <= 0.0 ||
        !std::isfinite(operator_density) || operator_density <= 0.0 ||
        std::abs(dt - operator_dt) > 1.0e-12 ||
        std::abs(density - operator_density) > 1.0e-12) {
        throw std::runtime_error("Full-metric sine Galerkin operator dt/density mismatch");
    }
    const int chunk = 16;
    const size_t plane = static_cast<size_t>(n_angle)*nyz;
    if (spectral_capacity < 2*chunk*plane) {
        if (spectral_scratch) FM_CUDA_CHECK(cudaFree(spectral_scratch));
        spectral_capacity = 2*chunk*plane;
        FM_CUDA_CHECK(cudaMalloc(&spectral_scratch, spectral_capacity*sizeof(double)));
    }
    const double one=1., zero=0.;
    auto blasCheck=[](cublasStatus_t status) {
        if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("spectral DGEMM failed");
    };
    blasCheck(cublasSetStream(spectral_handle, stream));
    for (int g=0;g<Ng;g+=chunk) {
        const int batch=std::min(chunk,Ng-g);
        const size_t count=batch*plane;
        double* tmp=spectral_scratch+chunk*plane;
        parityFoldKernel<<<(count+255)/256,256,0,stream>>>(F+g*plane,spectral_scratch,Nmu,nyz,batch);
        FM_CUDA_CHECK(cudaGetLastError());
        size_t offset=0;
        for(int k=0;k<4;++k) {
            const int d=sine_galerkin_data->dims[k];
            const long long dd=static_cast<long long>(d)*d, stride=static_cast<long long>(d)*nyz;
            const double* op=sine_galerkin_data->matrix+sine_galerkin_data->offsets[k];
            double* folded=spectral_scratch+offset*batch*nyz;
            blasCheck(cublasDgemmStridedBatched(spectral_handle,CUBLAS_OP_N,CUBLAS_OP_N,
                d,nyz,d,&one,op+dd,d,0,folded,d,stride,&zero,tmp,d,stride,batch));
            spectralDecayKernel<<<(batch*stride+255)/256,256,0,stream>>>(tmp,op+2*dd+g*d,d,nyz,batch*stride);
            FM_CUDA_CHECK(cudaGetLastError());
            blasCheck(cublasDgemmStridedBatched(spectral_handle,CUBLAS_OP_N,CUBLAS_OP_N,
                d,nyz,d,&one,op,d,0,tmp,d,stride,&zero,folded,d,stride,batch));
            offset+=d;
        }
        parityUnfoldKernel<<<(count+255)/256,256,0,stream>>>(spectral_scratch,F+g*plane,Nmu,nyz,batch);
        FM_CUDA_CHECK(cudaGetLastError());
    }
}

void AngleDiffusionSolver::solveBatch(
    double* F, const double* sig_trg, int nyz, int Ng,
    double dt, int, cudaStream_t stream) {
    solveEq19(F, sig_trg, nyz, Ng, dt, cached_density, stream);
}
